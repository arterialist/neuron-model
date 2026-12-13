"""Phase 4A (`I4A`): Full Multi-Width Refractory Firewall Scaling Law (N in {128, 256, 384} x 3 seeds).

Extends Phase 3B's N=128 causal dissection across all three widths N in {128, 256, 384} x 3 seeds [11, 23, 44]
(18 unified dual-domain SHD -> N-MNIST models: 9 PAULA_Unified_CL + 9 BP_Joint_Sparse):
  - Full absolute refractory dose-response sweep: c in {0, 1, 2, 4, 6} (both PAULA and BP!)
  - Orthogonal biophysical controls at every width: Shunting toggle & Cosine Readout toggle
  - Norm-matched random current injection control at every (model, c)
  - Exact metrics: Multi-domain Acc, SHD/N-MNIST Acc, Base Spikes, 6-sigma Within-Domain Flip,
    Cross-Domain Hijack, Steering Precision, Extra Spikes, and Post-Pulse Final-Quarter Cosine Recovery.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

INTERP_DIR = Path(__file__).resolve().parents[1]
if str(INTERP_DIR) not in sys.path:
    sys.path.insert(0, str(INTERP_DIR))

import numpy as np
import torch

from src.i2a_engine import (
    UnifiedMultiDomainEvaluator,
    _per_task_acc,
    build_crossdomain_shd_nmnist,
    train_bp_joint_sparse_crossdomain,
    train_paula_unified_crossdomain,
)
from src.i3a_crystallization import _extract_static_weights
from src.models import set_thread_caps

WIDTHS = [128, 256, 384]
SEEDS = [11, 23, 44]
FAMILIES = ["PAULA_Unified_CL", "BP_Joint_Sparse"]
C_SWEEP = [0, 1, 2, 4, 6]

PER_DIR = INTERP_DIR / "results" / "per_model_i4a"
OUT_PATH = INTERP_DIR / "results" / "exp_i4a_refractory_scaling.json"


@torch.no_grad()
def eval_biophysical_firewall_point(
    ev: UnifiedMultiDomainEvaluator,
    s_cls_mid: np.ndarray,
    *,
    c_ref: int,
    use_shunt: bool,
    use_cosine_ro: bool,
    gain: float = 6.0,
    seed: int = 11,
) -> Dict[str, float]:
    """Evaluate clean accuracy & 6-sigma mid-stream steering + recovery under exact biophysical toggles."""
    N = ev.N
    m_st = max(1, int(round(0.15 * N)))
    Ta, Tv = ev.I_aud.shape[1], ev.I_vis.shape[1]
    wa0, wa1 = Ta // 4, (3 * Ta) // 4
    wv0, wv1 = Tv // 4, (3 * Tv) // 4
    da = float(gain) * max(1e-4, float(ev.I_aud.std().item()))
    dv = float(gain) * max(1e-4, float(ev.I_vis.std().item()))
    rng = np.random.default_rng(seed + 4100 + c_ref)

    def _roll(domain: str, I_delta: Optional[torch.Tensor] = None) -> Tuple[np.ndarray, np.ndarray]:
        I_base = ev.I_aud if domain == "audio" else ev.I_vis
        if I_delta is not None:
            I_base = I_base + I_delta
        B, T, H = I_base.shape
        if ev.is_paula:
            cfg = ev.cfg
            hl = ev.hl
            S = torch.zeros((B, H), dtype=torch.float32)
            O_prev = torch.zeros((B, H), dtype=torch.float32)
            t_last = torch.full((B, H), -1e9, dtype=torch.float32)
            I_inh = torch.zeros((B,), dtype=torch.float32)
            inv_lam = hl.inv_lambda_vec.unsqueeze(0)
            w_rec = hl.W_rec
            O_seq = torch.zeros((B, T, H), dtype=torch.float32)
            for t in range(T):
                I_t = I_base[:, t, :] + (O_prev @ w_rec if w_rec is not None else 0.0)
                if use_shunt:
                    I_inh = float(cfg.beta_inh) * I_inh + (1.0 - float(cfg.beta_inh)) * O_prev.mean(dim=1)
                    leak = (1.0 + float(cfg.g_shunt) * I_inh).unsqueeze(1)
                    inh_sub = float(cfg.w_lat_inh) * I_inh.unsqueeze(1)
                    S = torch.clamp(S + inv_lam * (-leak * S + I_t) - inh_sub, -1000.0, 1000.0)
                else:
                    S = torch.clamp(S + inv_lam * (-S + I_t), -1000.0, 1000.0)
                dt_f = float(t) - t_last
                thresh = torch.where(dt_f <= float(c_ref), ev.b_eff, ev.r_eff)
                thresh = torch.where(torch.abs(S) < 0.005, ev.r_eff, thresh)
                fired = (S >= thresh) & (dt_f >= float(c_ref))
                O_cur = fired.to(torch.float32)
                S = torch.where(fired, torch.zeros_like(S), S)
                t_last = torch.where(fired, torch.full_like(t_last, float(t)), t_last)
                O_seq[:, t, :] = O_cur
                O_prev = O_cur
            chunks = torch.chunk(O_seq, ev.model.n_ro_windows, dim=1)
            ro_feat = torch.cat([ch.mean(dim=1) for ch in chunks], dim=1)
            if use_cosine_ro:
                ro_feat = ro_feat - ro_feat.mean(dim=1, keepdim=True)
                ro_feat = ro_feat / torch.clamp(ro_feat.norm(dim=1, keepdim=True), min=1e-6)
                V = ro_feat @ ev.w_ro_unit
            else:
                V = ro_feat @ ev.w_ro
            return V.numpy(), O_seq.numpy()
        else:
            mem = torch.zeros((B, H), dtype=torch.float32)
            spk = torch.zeros((B, H), dtype=torch.float32)
            t_last = torch.full((B, H), -1e9, dtype=torch.float32)
            I_inh = torch.zeros((B,), dtype=torch.float32)
            O_seq = torch.zeros((B, T, H), dtype=torch.float32)
            for t in range(T):
                cur_t = I_base[:, t, :] + spk @ ev.w_rec
                if use_shunt:
                    I_inh = 0.55 * I_inh + 0.45 * spk.mean(dim=1)
                    leak = (1.0 + 1.6 * I_inh).unsqueeze(1)
                    mem = (ev.beta / leak) * mem + (1.0 - ev.beta) * cur_t - 0.15 * I_inh.unsqueeze(1)
                else:
                    mem = ev.beta * mem + (1.0 - ev.beta) * cur_t
                dt_f = float(t) - t_last
                fired = (mem >= 1.0) & (dt_f >= float(c_ref))
                spk = fired.to(torch.float32)
                mem = mem * (1.0 - spk)
                t_last = torch.where(fired, torch.full_like(t_last, float(t)), t_last)
                O_seq[:, t, :] = spk
            chunks = torch.chunk(O_seq, ev.model.n_ro_windows, dim=1)
            feat = torch.cat([ch.mean(dim=1) for ch in chunks], dim=1)
            if use_cosine_ro:
                fc = feat - feat.mean(dim=1, keepdim=True)
                fc = fc / torch.clamp(fc.norm(dim=1, keepdim=True), min=1e-6)
                w = ev.model.ro.weight.detach().T
                wu = w / torch.clamp(w.norm(dim=0, keepdim=True), min=1e-6)
                V = fc @ wu
            else:
                V = ev.model.ro(feat)
            return V.numpy(), O_seq.numpy()

    def _cos_rec(p0: np.ndarray, p1: np.ndarray) -> float:
        num = np.sum(p0 * p1, axis=1)
        den = (np.linalg.norm(p0, axis=1) * np.linalg.norm(p1, axis=1)) + 1e-8
        return float(np.mean(num / den))

    sa0, Oa0 = _roll("audio")
    sv0, Ov0 = _roll("visual")
    pa0, pv0 = sa0.argmax(axis=1), sv0.argmax(axis=1)
    base_tk = _per_task_acc(pa0, ev.y_aud, pv0, ev.y_vis)
    sp0 = 0.5 * (float(Oa0.sum(axis=1).mean()) + float(Ov0.sum(axis=1).mean()))
    post_a0 = Oa0[:, wa1:, :].mean(axis=1)
    post_v0 = Ov0[:, wv1:, :].mean(axis=1)

    w_fl, cr_fl, ov_fl, precs, ext_sp, post_cos = [], [], [], [], [], []
    for c in range(20):
        top_idx = np.argsort(s_cls_mid[:, c])[-m_st:]
        Ia_d = torch.zeros_like(ev.I_aud); Ia_d[:, wa0:wa1, top_idx] = da
        Iv_d = torch.zeros_like(ev.I_vis); Iv_d[:, wv0:wv1, top_idx] = dv
        sa_s, Oa_s = _roll("audio", Ia_d)
        sv_s, Ov_s = _roll("visual", Iv_d)
        psa, psv = sa_s.argmax(axis=1), sv_s.argmax(axis=1)
        sp_s = 0.5 * (float(Oa_s.sum(axis=1).mean()) + float(Ov_s.sum(axis=1).mean()))
        ext_sp.append(sp_s - sp0)
        post_cos.append(0.5 * (_cos_rec(post_a0, Oa_s[:, wa1:, :].mean(axis=1)) + _cos_rec(post_v0, Ov_s[:, wv1:, :].mean(axis=1))))
        ea = (ev.y_aud != c) & (pa0 != c)
        evm = (ev.y_vis != c) & (pv0 != c)
        fa_t = 100.0 * float((psa[ea] == c).mean()) if np.any(ea) else 0.0
        fv_t = 100.0 * float((psv[evm] == c).mean()) if np.any(evm) else 0.0
        fa_a = 100.0 * float((psa[ea] != pa0[ea]).mean()) if np.any(ea) else 0.0
        fv_a = 100.0 * float((psv[evm] != pv0[evm]).mean()) if np.any(evm) else 0.0
        w_fl.append(fa_t if c < 10 else fv_t)
        cr_fl.append(fv_t if c < 10 else fa_t)
        ov_t = 0.5 * (fa_t + fv_t)
        ov_a = 0.5 * (fa_a + fv_a)
        ov_fl.append(ov_t)
        precs.append(100.0 * ov_t / max(1e-3, ov_a) if ov_a > 1e-3 else 0.0)

    # Norm-matched random control (2 draws)
    rnd_ov = []
    for _ in range(2):
        r_idx = rng.choice(N, size=m_st, replace=False)
        Ia_d = torch.zeros_like(ev.I_aud); Ia_d[:, wa0:wa1, r_idx] = da
        Iv_d = torch.zeros_like(ev.I_vis); Iv_d[:, wv0:wv1, r_idx] = dv
        sa_r, _ = _roll("audio", Ia_d)
        sv_r, _ = _roll("visual", Iv_d)
        pra, prv = sa_r.argmax(axis=1), sv_r.argmax(axis=1)
        for c in range(20):
            ea = (ev.y_aud != c) & (pa0 != c)
            evm = (ev.y_vis != c) & (pv0 != c)
            fa_t = 100.0 * float((pra[ea] == c).mean()) if np.any(ea) else 0.0
            fv_t = 100.0 * float((prv[evm] == c).mean()) if np.any(evm) else 0.0
            rnd_ov.append(0.5 * (fa_t + fv_t))

    return {
        "c_ref": int(c_ref),
        "cl_acc": float(np.mean(base_tk)),
        "shd_acc": float(np.mean(base_tk[:5])),
        "nmnist_acc": float(np.mean(base_tk[5:])),
        "base_spikes": sp0,
        "within_flip": float(np.mean(w_fl)),
        "cross_hijack": float(np.mean(cr_fl)),
        "overall_flip": float(np.mean(ov_fl)),
        "steering_precision": float(np.mean(precs)),
        "extra_spikes": float(np.mean(ext_sp)),
        "post_pulse_cosine": float(np.mean(post_cos)),
        "random_flip": float(np.mean(rnd_ov)),
    }


def _worker(args: Tuple[str, int, int]) -> Dict[str, Any]:
    family, width, seed = args
    os.environ["OMP_NUM_THREADS"] = "2"
    set_thread_caps()
    PER_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PER_DIR / f"{family}_N{width}_S{seed}.json"
    if out_file.exists():
        print(f"  [CACHE HIT] {family} N={width} S={seed}", flush=True)
        return json.loads(out_file.read_text())

    t0 = time.perf_counter()
    data = build_crossdomain_shd_nmnist(seed=seed, epochs_per_task=4)
    if family == "PAULA_Unified_CL":
        model, meta = train_paula_unified_crossdomain(data, width=width, seed=seed, batch_size=64, unsup_epochs=3, max_delay=12)
        base_shunt, base_cos = True, True
    else:
        model, meta = train_bp_joint_sparse_crossdomain(data, width=width, seed=seed, epochs=18, batch_size=128)
        base_shunt, base_cos = False, False

    ev = UnifiedMultiDomainEvaluator(model, data["X_te_aud"], data["y_te_aud"], data["X_te_vis"], data["y_te_vis"])
    sw = _extract_static_weights(model, d_audio=data["d_audio"])

    c_sweep: Dict[str, Any] = {}
    for c_val in C_SWEEP:
        c_sweep[str(c_val)] = eval_biophysical_firewall_point(
            ev, sw["s_cls_mid"], c_ref=c_val, use_shunt=base_shunt, use_cosine_ro=base_cos, seed=seed
        )

    # Orthogonal controls (flip shunting or flip cosine readout while keeping native c)
    native_c = 4 if family == "PAULA_Unified_CL" else 0
    controls = {
        "toggle_shunting": eval_biophysical_firewall_point(
            ev, sw["s_cls_mid"], c_ref=native_c, use_shunt=(not base_shunt), use_cosine_ro=base_cos, seed=seed
        ),
        "toggle_cosine_ro": eval_biophysical_firewall_point(
            ev, sw["s_cls_mid"], c_ref=native_c, use_shunt=base_shunt, use_cosine_ro=(not base_cos), seed=seed
        ),
    }

    rec = {
        "family": family,
        "width": int(width),
        "seed": int(seed),
        "train_meta": meta,
        "c_sweep": c_sweep,
        "controls": controls,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_file.write_text(json.dumps(rec, indent=2))
    p0, p4 = c_sweep["0"], c_sweep["4"]
    print(
        f"  DONE [{family:16s} N={width:3d} S={seed}] "
        f"c=0: acc={p0['cl_acc']:.1f}% hijack={p0['cross_hijack']:.1f}% extSp={p0['extra_spikes']:.2f} | "
        f"c=4: acc={p4['cl_acc']:.1f}% hijack={p4['cross_hijack']:.1f}% extSp={p4['extra_spikes']:.2f} | "
        f"t={rec['elapsed_s']}s",
        flush=True,
    )
    return rec


def _ms(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(v) for v in vals]
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    t0 = time.perf_counter()
    jobs = [(f, w, s) for f in FAMILIES for w in sorted(WIDTHS, reverse=True) for s in SEEDS]
    print(f"=== [Phase 4A (I4A): {len(jobs)} models x c in {C_SWEEP} | workers={args.workers}] ===", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        records = list(ex.map(_worker, jobs))

    by_k = {(r["family"], r["width"], r["seed"]): r for r in records}
    summary: Dict[str, Any] = {}
    for fam in FAMILIES:
        summary[fam] = {}
        for w in WIDTHS:
            rs = [by_k[(fam, w, s)] for s in SEEDS]
            c_sum = {}
            for ck in [str(c) for c in C_SWEEP]:
                c_sum[ck] = {mk: _ms([r["c_sweep"][ck][mk] for r in rs]) for mk in rs[0]["c_sweep"][ck].keys()}
            ctrl_sum = {
                cn: {mk: _ms([r["controls"][cn][mk] for r in rs]) for mk in rs[0]["controls"][cn].keys()}
                for cn in rs[0]["controls"].keys()
            }
            summary[fam][str(w)] = {"c_sweep": c_sum, "controls": ctrl_sum}

    out = {"widths": WIDTHS, "seeds": SEEDS, "families": FAMILIES, "c_sweep": C_SWEEP, "summary": summary, "records": records, "wall_s": round(time.perf_counter() - t0, 1)}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Phase 4A Refractory Scaling -> {OUT_PATH} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
