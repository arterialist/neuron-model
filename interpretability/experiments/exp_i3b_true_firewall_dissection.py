"""Phase 3B Causal Follow-Up: Isolating the TRUE Biophysical Hijack Firewall After Falsifying k-WTA.

Because `exp_i3b_sae_and_firewall.py --part firewall` falsified the `k-WTA` firewall hypothesis
(removing k-WTA in PAULA left hijack unchanged, while adding 20% k-WTA to BP *amplified* hijacking!),
this script causally dissects the three remaining inference-time biophysical mechanisms across 3 seeds
(N=128, SHD -> N-MNIST):
  1. In PAULA_Unified_CL: ablate (a) Refractory period c=4 -> c=0, (b) E/I shunting -> off,
     (c) cil_mode L2-cosine readout -> raw dot-product, and (d) all three combined!
  2. In BP_Joint_Sparse: inject post-hoc (a) Refractory period c=4, (b) L2-cosine readout,
     and (c) Refractory c=4 + E/I shunting + cosine readout!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

OUT_PATH = INTERP_DIR / "results" / "exp_i3b_true_firewall_dissection.json"


@torch.no_grad()
def _eval_firewall_variant(
    model: Any,
    ev: UnifiedMultiDomainEvaluator,
    s_cls_mid: np.ndarray,
    *,
    c_ref: int,
    use_shunt: bool,
    use_cosine_ro: bool,
    gain: float = 6.0,
) -> Dict[str, float]:
    """Run controlled inference & 6-sigma mid-stream steering under explicit biophysical toggles."""
    N = ev.N
    m_st = max(1, int(round(0.15 * N)))
    Ta, Tv = ev.I_aud.shape[1], ev.I_vis.shape[1]
    wa0, wa1 = Ta // 4, (3 * Ta) // 4
    wv0, wv1 = Tv // 4, (3 * Tv) // 4
    da = float(gain) * max(1e-4, float(ev.I_aud.std().item()))
    dv = float(gain) * max(1e-4, float(ev.I_vis.std().item()))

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

    sa0, Oa0 = _roll("audio")
    sv0, Ov0 = _roll("visual")
    pa0, pv0 = sa0.argmax(axis=1), sv0.argmax(axis=1)
    base_tk = _per_task_acc(pa0, ev.y_aud, pv0, ev.y_vis)
    sp0 = 0.5 * (float(Oa0.sum(axis=1).mean()) + float(Ov0.sum(axis=1).mean()))

    w_fl, cr_fl, ov_fl, ext_sp = [], [], [], []
    for c in range(20):
        top_idx = np.argsort(s_cls_mid[:, c])[-m_st:]
        Ia_d = torch.zeros_like(ev.I_aud); Ia_d[:, wa0:wa1, top_idx] = da
        Iv_d = torch.zeros_like(ev.I_vis); Iv_d[:, wv0:wv1, top_idx] = dv
        sa_s, Oa_s = _roll("audio", Ia_d)
        sv_s, Ov_s = _roll("visual", Iv_d)
        psa, psv = sa_s.argmax(axis=1), sv_s.argmax(axis=1)
        sp_s = 0.5 * (float(Oa_s.sum(axis=1).mean()) + float(Ov_s.sum(axis=1).mean()))
        ext_sp.append(sp_s - sp0)
        ea = (ev.y_aud != c) & (pa0 != c)
        evm = (ev.y_vis != c) & (pv0 != c)
        fa_t = 100.0 * float((psa[ea] == c).mean()) if np.any(ea) else 0.0
        fv_t = 100.0 * float((psv[evm] == c).mean()) if np.any(evm) else 0.0
        w_fl.append(fa_t if c < 10 else fv_t)
        cr_fl.append(fv_t if c < 10 else fa_t)
        ov_fl.append(0.5 * (fa_t + fv_t))

    return {
        "acc": float(np.mean(base_tk)),
        "base_spikes": sp0,
        "within_flip": float(np.mean(w_fl)),
        "cross_hijack": float(np.mean(cr_fl)),
        "overall_flip": float(np.mean(ov_fl)),
        "extra_spikes": float(np.mean(ext_sp)),
    }


def main() -> None:
    set_thread_caps()
    t0 = time.perf_counter()
    seeds = [11, 23, 44]
    width = 128
    paula_variants = [
        ("Intact (c=4, Shunt, Cos)", 4, True, True),
        ("No_Refractory (c=0)", 0, True, True),
        ("No_Shunting", 4, False, True),
        ("No_Cosine_RO (Linear)", 4, True, False),
        ("No_Ref_No_Shunt_Linear", 0, False, False),
    ]
    bp_variants = [
        ("Native BP (c=0, NoShunt, Lin)", 0, False, False),
        ("Add_Refractory (c=4)", 4, False, False),
        ("Add_Shunting", 0, True, False),
        ("Add_Cosine_RO", 0, False, True),
        ("Add_Ref4_Shunt_Cos", 4, True, True),
    ]

    res: Dict[str, Any] = {"width": width, "seeds": seeds, "PAULA_Unified_CL": {}, "BP_Joint_Sparse": {}}
    for s in seeds:
        data = build_crossdomain_shd_nmnist(seed=s, epochs_per_task=4)
        p_net, _ = train_paula_unified_crossdomain(data, width=width, seed=s, batch_size=64, unsup_epochs=3, max_delay=12)
        ev_p = UnifiedMultiDomainEvaluator(p_net, data["X_te_aud"], data["y_te_aud"], data["X_te_vis"], data["y_te_vis"])
        sw_p = _extract_static_weights(p_net, d_audio=data["d_audio"])
        for vname, cr, sh, co in paula_variants:
            out = _eval_firewall_variant(p_net, ev_p, sw_p["s_cls_mid"], c_ref=cr, use_shunt=sh, use_cosine_ro=co)
            res["PAULA_Unified_CL"].setdefault(vname, []).append(out)

        b_net, _ = train_bp_joint_sparse_crossdomain(data, width=width, seed=s, epochs=18, batch_size=128)
        ev_b = UnifiedMultiDomainEvaluator(b_net, data["X_te_aud"], data["y_te_aud"], data["X_te_vis"], data["y_te_vis"])
        sw_b = _extract_static_weights(b_net, d_audio=data["d_audio"])
        for vname, cr, sh, co in bp_variants:
            out = _eval_firewall_variant(b_net, ev_b, sw_b["s_cls_mid"], c_ref=cr, use_shunt=sh, use_cosine_ro=co)
            res["BP_Joint_Sparse"].setdefault(vname, []).append(out)
        print(f"Finished firewall dissection seed {s}", flush=True)

    # Summarize
    summary: Dict[str, Any] = {}
    for fam in ("PAULA_Unified_CL", "BP_Joint_Sparse"):
        summary[fam] = {}
        print(f"\n=== {fam} (N=128, 3 seeds) ===")
        for vname, rows in res[fam].items():
            summary[fam][vname] = {
                k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))}
                for k in rows[0].keys()
            }
            sm = summary[fam][vname]
            print(
                f"  {vname:30s} | acc={sm['acc']['mean']:5.1f}% sp={sm['base_spikes']['mean']:.2f} | "
                f"within={sm['within_flip']['mean']:5.1f}% hijack={sm['cross_hijack']['mean']:5.1f}% extSp={sm['extra_spikes']['mean']:.2f}"
            )

    res["summary"] = summary
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print("\nSaved true firewall dissection ->", OUT_PATH)


if __name__ == "__main__":
    main()
