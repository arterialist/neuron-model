"""Phase 2A (`I2A`) Engine: Unified Multi-Domain PAULAConnectome Memory Decoding, Surgical Amnesia, & Live Mid-Stream Steering.

Strictly enforces zero test leakage:
  - All engram rankings & memory inventories are extracted purely from static connectome
    parameters (`u_i_info`, `u_i_plast`, `u_neuron_plast`, `H_sub`, `H_tag`, `W_ro`, `W_rec`)
    using ZERO test inputs and ZERO forward passes.
  - All surgeries act strictly on SHARED hidden neurons or hidden-layer synapses (NEVER trivial
    readout-column zeroing and NEVER trivial disjoint-channel zeroing for domain surgery).
  - Every causal intervention is benchmarked against size-matched / norm-matched random controls
    AND rate-matched joint-trained Backprop RSNN (`BP_Joint_Sparse`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

NEURON_MODEL_ROOT = Path(__file__).resolve().parents[2]
if str(NEURON_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(NEURON_MODEL_ROOT))

from frontier_lab.data_loaders import load_nmnist, load_shd  # noqa: E402
from frontier_lab.exp20b_ssc35_and_unified_cl import _make_cl_net  # noqa: E402
from frontier_lab.paula_spiking_network import PAULAConnectome, PAULASpikingConfig, PAULASpikingNetwork  # noqa: E402
from src.models import BackpropRecurrentSNN, set_thread_caps  # noqa: E402


def pool_nmnist_to_128(X: np.ndarray) -> np.ndarray:
    """2x2 spatial pool of cached 17x17x2 (578-ch) N-MNIST -> 8x8x2 (128-ch), channel-balanced with SHD (140-ch)."""
    B, T, D = X.shape
    assert D == 578, f"Expected 578-ch N-MNIST, got {D}"
    arr = X.reshape(B, T, 2, 17, 17)[:, :, :, :16, :16]
    pooled = arr.reshape(B, T, 2, 8, 2, 8, 2).sum(axis=(4, 6))
    return (pooled > 0.0).astype(np.float32).reshape(B, T, 128)


def build_crossdomain_shd_nmnist(
    seed: int = 11,
    epochs_per_task: int = 6,
) -> Dict[str, Any]:
    """Build channel-balanced Cross-Domain SHD (audio 0..9, ch 0:140) -> N-MNIST (visual 10..19, ch 140:268)."""
    d_shd = load_shd(n_bins=40, n_channels=140, max_time=1.0, use_cache=True)
    d_nm = load_nmnist(n_bins=30, pool=2, max_per_class=400, seed=seed)
    Xnm_tr = pool_nmnist_to_128(d_nm["X_train"])
    Xnm_te = pool_nmnist_to_128(d_nm["X_test"])

    d_audio = 140
    d_visual = 128
    d_total = d_audio + d_visual  # 268

    tasks_tr: List[Tuple[np.ndarray, np.ndarray, List[int], int]] = []
    tasks_te: List[Tuple[np.ndarray, np.ndarray]] = []

    # Tasks 0..4: SHD spoken digits 0..9 (2 classes/task)
    for t in range(5):
        cl = [2 * t, 2 * t + 1]
        mtr = np.isin(d_shd["y_train"], cl)
        mte = np.isin(d_shd["y_test"], cl)
        xtr = np.zeros((int(mtr.sum()), 40, d_total), dtype=np.float32)
        xtr[:, :, :d_audio] = d_shd["X_train"][mtr]
        xte = np.zeros((int(mte.sum()), 40, d_total), dtype=np.float32)
        xte[:, :, :d_audio] = d_shd["X_test"][mte]
        tasks_tr.append((xtr, d_shd["y_train"][mtr].astype(np.int64), cl, int(epochs_per_task)))
        tasks_te.append((xte, d_shd["y_test"][mte].astype(np.int64)))

    # Tasks 5..9: N-MNIST visual digits 10..19 (2 classes/task)
    for t in range(5):
        cl = [2 * t, 2 * t + 1]
        mtr = np.isin(d_nm["y_train"], cl)
        mte = np.isin(d_nm["y_test"], cl)
        xtr = np.zeros((int(mtr.sum()), 30, d_total), dtype=np.float32)
        xtr[:, :, d_audio:] = Xnm_tr[mtr]
        xte = np.zeros((int(mte.sum()), 30, d_total), dtype=np.float32)
        xte[:, :, d_audio:] = Xnm_te[mte]
        tasks_tr.append((xtr, (d_nm["y_train"][mtr] + 10).astype(np.int64), [c + 10 for c in cl], int(epochs_per_task)))
        tasks_te.append((xte, (d_nm["y_test"][mte] + 10).astype(np.int64)))

    X_te_aud = np.concatenate([x for x, _ in tasks_te[:5]], axis=0)
    y_te_aud = np.concatenate([y for _, y in tasks_te[:5]], axis=0)
    X_te_vis = np.concatenate([x for x, _ in tasks_te[5:]], axis=0)
    y_te_vis = np.concatenate([y for _, y in tasks_te[5:]], axis=0)

    return {
        "d_audio": d_audio,
        "d_visual": d_visual,
        "d_total": d_total,
        "num_classes": 20,
        "n_tasks": 10,
        "tasks_tr": tasks_tr,
        "tasks_te": tasks_te,
        "X_te_aud": X_te_aud,
        "y_te_aud": y_te_aud,
        "X_te_vis": X_te_vis,
        "y_te_vis": y_te_vis,
    }


def train_paula_unified_crossdomain(
    data: Dict[str, Any],
    *,
    width: int,
    seed: int,
    batch_size: int = 64,
    unsup_epochs: int = 3,
    max_delay: int = 12,
) -> Tuple[PAULASpikingNetwork, Dict[str, Any]]:
    """Train ONE unified single-clock PAULAConnectome continually on SHD -> N-MNIST (0% replay, 0% task IDs)."""
    set_thread_caps()
    base = _make_cl_net(data["d_total"], 20, max_delay, "Unified_LCNE_STC", seed)
    cfg = PAULASpikingConfig(**vars(base.cfg))
    net = PAULASpikingNetwork(
        in_dim=data["d_total"],
        hidden_dims=[int(width)],
        num_classes=20,
        cfg=cfg,
        learn_hidden=True,
        hid_init_scale=4.2,
        seed=seed,
    )
    assert isinstance(net.connectome, PAULAConnectome)

    rng = np.random.default_rng(seed + 909)
    if unsup_epochs > 0:
        net.pretrain_predictive_unsupervised(data["tasks_tr"][0][0], epochs=unsup_epochs, batch_size=batch_size, seed=seed)

    R = np.zeros((10, 10), dtype=np.float64)
    for tid, (xt, yt, _cl, n_ep) in enumerate(data["tasks_tr"]):
        for _ in range(n_ep):
            perm = rng.permutation(len(xt))
            for s0 in range(0, len(xt), batch_size):
                idx = perm[s0 : s0 + batch_size]
                net.train_step_online(torch.from_numpy(xt[idx]), torch.from_numpy(yt[idx]))
        for ev_t in range(tid + 1):
            xev, yev = data["tasks_te"][ev_t]
            preds = net.predict_scores(xev, batch_size=128).argmax(axis=1)
            R[tid, ev_t] = float((preds == yev).mean() * 100.0)

    final_tasks = R[9, :].tolist()
    forgetting = float(np.mean([np.max(R[:9, t]) - R[9, t] for t in range(9)]))
    h0 = net.hidden_layers[0]
    meta = {
        "family": "PAULA_Unified_CL",
        "width": int(width),
        "seed": int(seed),
        "cl_acc": float(np.mean(final_tasks)),
        "shd_acc": float(np.mean(final_tasks[:5])),
        "nmnist_acc": float(np.mean(final_tasks[5:])),
        "cl_forgetting": forgetting,
        "per_task_final": [round(float(x), 2) for x in final_tasks],
        "n_lcne_triggers": int(len(net.auto_trigger_steps)),
        "hlop_used_dims": int(h0._hlop_used),
        "hlop_tagged_dims": int((h0.H_tag > 0.10).sum().item()) if h0.H_tag is not None else 0,
    }
    return net, meta


def train_bp_joint_sparse_crossdomain(
    data: Dict[str, Any],
    *,
    width: int,
    seed: int,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 3.5e-3,
    l1_spike_weight: float = 0.28,
    target_mean_spikes: float = 4.2,
) -> Tuple[BackpropRecurrentSNN, Dict[str, Any]]:
    """Train rate-matched oracle-joint Backprop RSNN simultaneously on SHD + N-MNIST."""
    set_thread_caps()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = BackpropRecurrentSNN(
        in_dim=data["d_total"],
        hidden_dim=int(width),
        num_classes=20,
        n_ro_windows=4,
        seed=seed,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.08)

    X_aud_tr = torch.from_numpy(np.concatenate([x for x, _, _, _ in data["tasks_tr"][:5]], axis=0))
    y_aud_tr = torch.from_numpy(np.concatenate([y for _, y, _, _ in data["tasks_tr"][:5]], axis=0))
    X_vis_tr = torch.from_numpy(np.concatenate([x for x, _, _, _ in data["tasks_tr"][5:]], axis=0))
    y_vis_tr = torch.from_numpy(np.concatenate([y for _, y, _, _ in data["tasks_tr"][5:]], axis=0))

    model.train()
    for _ in range(epochs):
        p_a = rng.permutation(len(X_aud_tr))
        p_v = rng.permutation(len(X_vis_tr))
        n_steps = max(len(X_aud_tr), len(X_vis_tr)) // batch_size + 1
        for st in range(n_steps):
            ia = p_a[(st * batch_size) % len(X_aud_tr) : ((st + 1) * batch_size) % len(X_aud_tr)]
            if len(ia) < 8:
                ia = rng.choice(len(X_aud_tr), size=min(batch_size, len(X_aud_tr)), replace=False)
            iv = p_v[(st * batch_size) % len(X_vis_tr) : ((st + 1) * batch_size) % len(X_vis_tr)]
            if len(iv) < 8:
                iv = rng.choice(len(X_vis_tr), size=min(batch_size, len(X_vis_tr)), replace=False)

            opt.zero_grad()
            log_a, spk_a = model.forward_with_spikes(X_aud_tr[ia])
            log_v, spk_v = model.forward_with_spikes(X_vis_tr[iv])
            loss_ce = 0.5 * (F.cross_entropy(log_a, y_aud_tr[ia]) + F.cross_entropy(log_v, y_vis_tr[iv]))
            r_a = spk_a.mean()
            r_v = spk_v.mean()
            ta = float(target_mean_spikes) / float(X_aud_tr.shape[1])
            tv = float(target_mean_spikes) / float(X_vis_tr.shape[1])
            loss_sp = 0.5 * l1_spike_weight * ((r_a + 4.0 * F.relu(r_a - ta)) + (r_v + 4.0 * F.relu(r_v - tv)))
            loss = loss_ce + loss_sp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    final_tasks = []
    with torch.no_grad():
        for xev, yev in data["tasks_te"]:
            preds = model(torch.from_numpy(xev)).argmax(dim=1).numpy()
            final_tasks.append(float((preds == yev).mean() * 100.0))

    meta = {
        "family": "BP_Joint_Sparse",
        "width": int(width),
        "seed": int(seed),
        "cl_acc": float(np.mean(final_tasks)),
        "shd_acc": float(np.mean(final_tasks[:5])),
        "nmnist_acc": float(np.mean(final_tasks[5:])),
        "cl_forgetting": 0.0,  # Oracle joint training (upper bound)
        "per_task_final": [round(float(x), 2) for x in final_tasks],
    }
    return model, meta


class UnifiedMultiDomainEvaluator:
    """Exact causal evaluator for both PAULA (with cil_mode + kwta_k!) and Backprop RSNN across dual domains."""

    def __init__(self, model: Any, X_aud: np.ndarray, y_aud: np.ndarray, X_vis: np.ndarray, y_vis: np.ndarray) -> None:
        self.model = model
        self.is_paula = isinstance(model, PAULASpikingNetwork)
        self.y_aud = np.asarray(y_aud, dtype=np.int64)
        self.y_vis = np.asarray(y_vis, dtype=np.int64)
        self.num_classes = 20

        if self.is_paula:
            self.hl = model.hidden_layers[0]
            self.cfg = self.hl.cfg
            self.N = int(self.hl.out_dim)
            self.kwta_k = int(self.hl.kwta_k)
            with torch.no_grad():
                if self.hl._dirty_bins or self.hl._w_bin is None:
                    self.hl._rebuild_delay_bins()
                use_rust = bool(self.cfg.use_rust_kernel and self.hl.device.type == "cpu")
                self.I_aud = self._paula_ff(X_aud, use_rust)
                self.I_vis = self._paula_ff(X_vis, use_rust)
                r_vec = (
                    float(self.cfg.r_base) + float(self.cfg.k_homeo) * (self.hl.F_avg - float(self.cfg.f_target))
                    if self.cfg.homeostatic_r
                    else torch.full((self.N,), float(self.cfg.r_base), dtype=torch.float32)
                )
                r_vec = torch.clamp(r_vec, min=0.02, max=5.0)
                b_vec = r_vec + max(0.1, float(self.cfg.b_base - self.cfg.r_base))
                self.r_eff = r_vec.unsqueeze(0)
                self.b_eff = b_vec.unsqueeze(0)
                ro = model.readout_layer
                w_ro = ro.u_i_info if ro.cfg.metaplastic_consolidation else (ro.u_i_info + ro.u_i_plast)
                self.w_ro = w_ro.detach().clone()
                self.w_ro_unit = self.w_ro / torch.clamp(self.w_ro.norm(dim=0, keepdim=True), min=1e-6)
        else:
            self.model.eval()
            self.N = int(model.hidden_dim)
            with torch.no_grad():
                self.I_aud = model.fc_in(torch.from_numpy(np.asarray(X_aud, dtype=np.float32)))
                self.I_vis = model.fc_in(torch.from_numpy(np.asarray(X_vis, dtype=np.float32)))
                self.beta = torch.sigmoid(model.beta_logit).unsqueeze(0)
                self.w_rec = (model.W_rec * model.rec_diag_mask).detach()

    @torch.no_grad()
    def _paula_ff(self, X: np.ndarray, use_rust: bool) -> torch.Tensor:
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        chunks = []
        for s0 in range(0, len(X_t), 256):
            I_b, _, _ = self.hl._compute_feedforward_current(X_t[s0 : s0 + 256], use_rust=use_rust, record_traces=False)
            chunks.append(I_b)
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def rollout_domain(
        self,
        domain: str,
        *,
        ablate_mask: Optional[torch.Tensor] = None,
        I_delta: Optional[torch.Tensor] = None,
        W_rec_override: Optional[torch.Tensor] = None,
        return_spikes: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        I_base = self.I_aud if domain == "audio" else self.I_vis
        if I_delta is not None:
            I_base = I_base + I_delta

        B, T, N = I_base.shape
        keep_mask = (~ablate_mask.to(dtype=torch.bool)).to(torch.float32).unsqueeze(0) if ablate_mask is not None else None

        if self.is_paula:
            cfg = self.cfg
            hl = self.hl
            S = torch.zeros((B, N), dtype=torch.float32)
            O_prev = torch.zeros((B, N), dtype=torch.float32)
            t_last_fire = torch.full((B, N), -1e9, dtype=torch.float32)
            a_sfa = torch.zeros((B, N), dtype=torch.float32)
            w_res = torch.zeros((B, N), dtype=torch.float32) if cfg.sfa_resonant else None
            res_a = hl.sfa_res_a_vec.unsqueeze(0) if (cfg.sfa_resonant and hl.sfa_res_a_vec is not None) else None
            res_dec = hl.sfa_decay_vec.unsqueeze(0) if (cfg.sfa_resonant and hl.sfa_decay_vec is not None) else None
            I_inh = torch.zeros((B,), dtype=torch.float32)
            inv_lam = hl.inv_lambda_vec.unsqueeze(0)
            w_rec = hl.W_rec if W_rec_override is None else W_rec_override
            O_seq = torch.zeros((B, T, N), dtype=torch.float32)

            for t in range(T):
                I_t = I_base[:, t, :]
                if w_rec is not None:
                    I_t = I_t + (O_prev @ w_rec)
                if keep_mask is not None:
                    I_t = I_t * keep_mask

                if cfg.sfa_enabled and not cfg.sfa_resonant:
                    a_sfa = float(cfg.sfa_decay) * a_sfa + float(cfg.sfa_inc) * O_prev

                if cfg.sfa_resonant and w_res is not None:
                    if cfg.ei_shunting:
                        I_inh = float(cfg.beta_inh) * I_inh + (1.0 - float(cfg.beta_inh)) * O_prev.mean(dim=1)
                        leak = (1.0 + float(cfg.g_shunt) * I_inh).unsqueeze(1)
                        inh_sub = float(cfg.w_lat_inh) * I_inh.unsqueeze(1)
                        S = torch.clamp(S + inv_lam * (-leak * S + I_t - w_res) - inh_sub, -1000.0, 1000.0)
                    else:
                        S = torch.clamp(S + inv_lam * (-S + I_t - w_res), -1000.0, 1000.0)
                elif cfg.ei_shunting:
                    I_inh = float(cfg.beta_inh) * I_inh + (1.0 - float(cfg.beta_inh)) * O_prev.mean(dim=1)
                    leak = (1.0 + float(cfg.g_shunt) * I_inh).unsqueeze(1)
                    inh_sub = float(cfg.w_lat_inh) * I_inh.unsqueeze(1)
                    S = torch.clamp(S + inv_lam * (-leak * S + I_t) - inh_sub, -1000.0, 1000.0)
                else:
                    S = torch.clamp(S + inv_lam * (-S + I_t), -1000.0, 1000.0)

                if keep_mask is not None:
                    S = S * keep_mask

                dt_fire = float(t) - t_last_fire
                r_tick = (self.r_eff + a_sfa) if (cfg.sfa_enabled and not cfg.sfa_resonant) else self.r_eff
                b_tick = (self.b_eff + a_sfa) if (cfg.sfa_enabled and not cfg.sfa_resonant) else self.b_eff
                thresh = torch.where(dt_fire <= float(cfg.c), b_tick, r_tick)
                thresh = torch.where(torch.abs(S) < 0.005, r_tick, thresh)
                fired = (S >= thresh) & (dt_fire >= float(cfg.c))
                if keep_mask is not None:
                    fired = fired & (keep_mask > 0.5)

                if self.kwta_k > 0:
                    # Bit-exact vectorized top-k somatic k-WTA matching PAULASpikingLayer (~10x faster than Python loop)
                    counts = fired.sum(dim=1)
                    if bool((counts > self.kwta_k).any().item()):
                        margins = torch.where(fired, S - thresh, torch.full_like(S, -1e9))
                        topk_idx = torch.topk(margins, k=self.kwta_k, dim=1, largest=True).indices
                        keep_kwta = torch.zeros_like(fired).scatter_(1, topk_idx, True)
                        fired = torch.where((counts > self.kwta_k).unsqueeze(1), fired & keep_kwta, fired)

                O_cur = torch.where(fired, torch.full_like(S, float(cfg.p)), torch.zeros_like(S))
                S = torch.where(fired, torch.zeros_like(S), S)
                t_last_fire = torch.where(fired, torch.full_like(t_last_fire, float(t)), t_last_fire)
                if cfg.sfa_resonant and w_res is not None and res_a is not None and res_dec is not None:
                    w_res = torch.clamp(
                        res_dec * w_res + (1.0 - res_dec) * (res_a * S) + float(cfg.sfa_inc) * O_cur, -5.0, 5.0
                    )
                    if keep_mask is not None:
                        w_res = w_res * keep_mask
                O_seq[:, t, :] = O_cur
                O_prev = O_cur

            chunks = torch.chunk(O_seq, self.model.n_ro_windows, dim=1)
            ro_feat = torch.cat([ch.mean(dim=1) for ch in chunks], dim=1)
            if self.model.cfg.cil_mode:
                ro_feat = ro_feat - ro_feat.mean(dim=1, keepdim=True)
                ro_feat = ro_feat / torch.clamp(ro_feat.norm(dim=1, keepdim=True), min=1e-6)
                V_ro = ro_feat @ self.w_ro_unit
            elif self.model.cfg.ro_cosine_homeo:
                ro_feat = ro_feat - ro_feat.mean(dim=1, keepdim=True)
                ro_feat = ro_feat / torch.clamp(ro_feat.norm(dim=1, keepdim=True), min=1e-6)
                V_ro = float(self.model.cfg.ro_cosine_gain) * (ro_feat @ self.w_ro_unit)
            else:
                if self.model.cfg.ro_scale_norm:
                    ro_feat = ro_feat * float(np.sqrt(1536.0 / float(max(1, ro_feat.shape[1]))))
                V_ro = ro_feat @ self.w_ro
            return V_ro.numpy(), (O_seq.numpy() if return_spikes else None)

        # Backprop RSNN rollout
        mem = torch.zeros((B, N), dtype=torch.float32)
        spk = torch.zeros((B, N), dtype=torch.float32)
        w_rec = self.w_rec if W_rec_override is None else W_rec_override
        spk_list = []
        for t in range(T):
            cur_t = I_base[:, t, :] + spk @ w_rec
            mem = self.beta * mem + (1.0 - self.beta) * cur_t
            if keep_mask is not None:
                mem = mem * keep_mask
            spk = (mem >= 1.0).to(torch.float32)
            if keep_mask is not None:
                spk = spk * keep_mask
            mem = mem * (1.0 - spk)
            spk_list.append(spk)
        O_seq = torch.stack(spk_list, dim=1)
        chunks = torch.chunk(O_seq, self.model.n_ro_windows, dim=1)
        feat = torch.cat([c.mean(dim=1) for c in chunks], dim=1)
        logits = self.model.ro(feat).numpy()
        return logits, (O_seq.numpy() if return_spikes else None)

    def verify_equivalence(self, X_aud: np.ndarray, X_vis: np.ndarray) -> float:
        """Verify rollout_domain matches model's native forward pass within < 1e-4."""
        sc_a, _ = self.rollout_domain("audio")
        sc_v, _ = self.rollout_domain("visual")
        if self.is_paula:
            ref_a = self.model.predict_scores(X_aud, batch_size=128)
            ref_v = self.model.predict_scores(X_vis, batch_size=128)
        else:
            with torch.no_grad():
                ref_a = self.model(torch.from_numpy(X_aud)).numpy()
                ref_v = self.model(torch.from_numpy(X_vis)).numpy()
        return float(max(np.max(np.abs(sc_a - ref_a)), np.max(np.abs(sc_v - ref_v))))


def _per_task_acc(preds_aud: np.ndarray, y_aud: np.ndarray, preds_vis: np.ndarray, y_vis: np.ndarray) -> np.ndarray:
    """Return 10-element array of task accuracies (tasks 0..4 audio, 5..9 visual)."""
    accs = np.zeros(10, dtype=np.float64)
    for t in range(5):
        m = np.isin(y_aud, [2 * t, 2 * t + 1])
        accs[t] = float((preds_aud[m] == y_aud[m]).mean() * 100.0)
    for t in range(5):
        m = np.isin(y_vis, [10 + 2 * t, 10 + 2 * t + 1])
        accs[5 + t] = float((preds_vis[m] == y_vis[m]).mean() * 100.0)
    return accs


def decode_static_memory_inventory(
    model: Any,
    ev: UnifiedMultiDomainEvaluator,
    *,
    d_audio: int = 140,
    seed: int = 11,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Decode stored domains, classes, and HLOP/STC consolidation inventory purely from static weights (ZERO test data!)."""
    is_paula = isinstance(model, PAULASpikingNetwork)
    N = ev.N

    # 1. Static readout weights [4, N, 20]
    if is_paula:
        ro = model.readout_layer
        w_ro = (ro.u_i_info if ro.cfg.metaplastic_consolidation else (ro.u_i_info + ro.u_i_plast)).detach().cpu().numpy()
        W_ro_win = w_ro.reshape(4, N, 20)
        W_ro_sum = W_ro_win.sum(axis=0)  # [N, 20]
    else:
        w_ro = model.ro.weight.detach().cpu().numpy().T
        W_ro_win = w_ro.reshape(4, N, 20)
        W_ro_sum = W_ro_win.sum(axis=0)  # [N, 20]

    # Signed static class & task engram scores (ZERO data!)
    sum_all_cls = W_ro_sum.sum(axis=1, keepdims=True)
    s_static_cls = W_ro_sum - (sum_all_cls - W_ro_sum) / 19.0  # [N, 20]

    # Mid-stream static class engram score (windows 1 & 2 = [T/4, 3T/4), ZERO data!)
    W_ro_mid = W_ro_win[1:3].sum(axis=0)  # [N, 20]
    s_static_cls_mid = W_ro_mid - (W_ro_mid.sum(axis=1, keepdims=True) - W_ro_mid) / 19.0

    W_task = np.stack([W_ro_sum[:, 2 * t : 2 * t + 2].mean(axis=1) for t in range(10)], axis=1)  # [N, 10]
    sum_all_task = W_task.sum(axis=1, keepdims=True)
    s_static_task = W_task - (sum_all_task - W_task) / 9.0  # [N, 10]

    # Static readout domain preference score (>0 = audio, <0 = visual)
    d_ro = W_ro_sum[:, :10].mean(axis=1) - W_ro_sum[:, 10:].mean(axis=1)

    # 2. Static sensory weight domain preference score
    if is_paula:
        hl = model.hidden_layers[0]
        w_in = (hl.u_i_info if hl.cfg.metaplastic_consolidation else (hl.u_i_info + hl.u_i_plast)).detach().cpu().numpy()
        w_in = w_in.reshape(hl.in_dim, N, hl.n_branches)  # [D, N, br]
        aud_norm = np.linalg.norm(w_in[:d_audio].reshape(-1, N), axis=0)
        vis_norm = np.linalg.norm(w_in[d_audio:].reshape(-1, N), axis=0)
        d_sens = (aud_norm - vis_norm) / (aud_norm + vis_norm + 1e-8)

        # PAULA-specific STC consolidation tags
        u_p = hl.u_i_plast.detach().cpu().numpy().reshape(hl.in_dim, N, hl.n_branches)
        stc_aud = np.abs(u_p[:d_audio]).sum(axis=(0, 2))
        stc_vis = np.abs(u_p[d_audio:]).sum(axis=(0, 2))
        d_stc = (stc_aud - stc_vis) / (stc_aud + stc_vis + 1e-8)
        u_neuron_tag = hl.u_neuron_plast.detach().cpu().numpy().copy()

        # PAULA-specific HLOP consolidated subspace modality purity vs random isotropic basis null
        hlop_info: Dict[str, Any] = {"n_tagged": 0, "mean_purity": 0.5, "audio_subspaces": 0, "visual_subspaces": 0}
        if hl.H_sub is not None and hl.H_tag is not None:
            H_np = hl.H_sub.detach().cpu().numpy()  # [m_sub, D]
            tags = hl.H_tag.detach().cpu().numpy()
            tagged_idx = np.where(tags > 0.10)[0]
            if len(tagged_idx) > 0:
                H_t = H_np[tagged_idx]
                e_a = np.sum(H_t[:, :d_audio] ** 2, axis=1)
                e_v = np.sum(H_t[:, d_audio:] ** 2, axis=1)
                frac_a = e_a / (e_a + e_v + 1e-12)
                purity = np.maximum(frac_a, 1.0 - frac_a)
                # Random isotropic null
                rng_n = np.random.default_rng(seed + 77)
                R_null = rng_n.standard_normal(H_t.shape)
                ea_n = np.sum(R_null[:, :d_audio] ** 2, axis=1)
                ev_n = np.sum(R_null[:, d_audio:] ** 2, axis=1)
                fa_n = ea_n / (ea_n + ev_n + 1e-12)
                pur_null = float(np.mean(np.maximum(fa_n, 1.0 - fa_n)))
                hlop_info = {
                    "n_tagged": int(len(tagged_idx)),
                    "mean_purity": float(np.mean(purity)),
                    "random_null_purity": pur_null,
                    "purity_excess_vs_null": float(np.mean(purity) - pur_null),
                    "audio_subspaces": int(np.sum(frac_a > 0.70)),
                    "visual_subspaces": int(np.sum(frac_a < 0.30)),
                    "mixed_subspaces": int(np.sum((frac_a >= 0.30) & (frac_a <= 0.70))),
                    "mean_audio_energy_frac": float(np.mean(frac_a)),
                }
    else:
        w_in = model.fc_in.weight.detach().cpu().numpy().T  # [D, N]
        aud_norm = np.linalg.norm(w_in[:d_audio], axis=0)
        vis_norm = np.linalg.norm(w_in[d_audio:], axis=0)
        d_sens = (aud_norm - vis_norm) / (aud_norm + vis_norm + 1e-8)
        d_stc = np.zeros(N, dtype=np.float64)
        u_neuron_tag = np.zeros(N, dtype=np.float64)
        hlop_info = {"n_tagged": 0, "mean_purity": None, "random_null_purity": None, "purity_excess_vs_null": None}

    # 3. Validate static memory decoding against held-out empirical firing preference
    _, O_aud = ev.rollout_domain("audio", return_spikes=True)
    _, O_vis = ev.rollout_domain("visual", return_spikes=True)
    assert O_aud is not None and O_vis is not None
    r_aud = O_aud.mean(axis=(0, 1))  # spikes/tick per neuron on SHD
    r_vis = O_vis.mean(axis=(0, 1))  # spikes/tick per neuron on N-MNIST
    emp_dom_diff = r_aud - r_vis
    emp_dom_lbl = (emp_dom_diff > 0.0).astype(np.int64)
    active = (r_aud + r_vis) > 1e-4

    def _dom_eval(score: np.ndarray) -> Tuple[float, float]:
        if np.std(score[active]) < 1e-10 or len(np.unique(emp_dom_lbl[active])) < 2:
            return 0.0, 0.5
        rho = float(spearmanr(score[active], emp_dom_diff[active]).statistic)
        auc = float(roc_auc_score(emp_dom_lbl[active], score[active]))
        return (0.0 if np.isnan(rho) else rho), auc

    rho_ro, auc_ro = _dom_eval(d_ro)
    rho_sens, auc_sens = _dom_eval(d_sens)
    rho_stc, auc_stc = _dom_eval(d_stc) if is_paula else (None, None)

    # Shuffled-weight null check
    rng_sh = np.random.default_rng(seed + 313)
    shuf_aucs = [
        float(roc_auc_score(emp_dom_lbl[active], rng_sh.permutation(d_ro[active])))
        if len(np.unique(emp_dom_lbl[active])) >= 2
        else 0.5
        for _ in range(20)
    ]

    # 4. Pairwise static engram disjointness (within-domain vs cross-domain Jaccard@10%)
    k10 = max(4, int(round(0.10 * N)))
    top_sets = [set(np.argsort(s_static_cls[:, c])[-k10:].tolist()) for c in range(20)]
    same_j, cross_j = [], []
    for i in range(20):
        for j in range(i + 1, 20):
            jac = len(top_sets[i] & top_sets[j]) / float(len(top_sets[i] | top_sets[j]))
            if (i < 10 and j < 10) or (i >= 10 and j >= 10):
                same_j.append(jac)
            else:
                cross_j.append(jac)

    # Mean spikes/trial across both domains
    sp_aud = float(O_aud.sum(axis=1).mean())
    sp_vis = float(O_vis.sum(axis=1).mean())
    dead_frac = float((~active).mean())

    metrics = {
        "mean_spikes_audio": sp_aud,
        "mean_spikes_visual": sp_vis,
        "mean_spikes_avg": 0.5 * (sp_aud + sp_vis),
        "dead_neuron_frac": dead_frac,
        "static_ro_dom_spearman": rho_ro,
        "static_ro_dom_auroc": auc_ro,
        "static_sens_dom_spearman": rho_sens,
        "static_sens_dom_auroc": auc_sens,
        "static_stc_dom_spearman": rho_stc,
        "static_stc_dom_auroc": auc_stc,
        "shuffled_dom_auroc_null": float(np.mean(shuf_aucs)),
        "static_engram_jaccard_within_domain": float(np.mean(same_j)),
        "static_engram_jaccard_cross_domain": float(np.mean(cross_j)),
        "engram_cross_domain_separation_ratio": float(np.mean(same_j) / max(1e-4, np.mean(cross_j))),
        "hlop_subspace_inventory": hlop_info,
    }
    scores = {
        "d_ro": d_ro,
        "d_sens": d_sens,
        "d_stc": d_stc,
        "s_static_cls": s_static_cls,
        "s_static_cls_mid": s_static_cls_mid,
        "s_static_task": s_static_task,
        "u_neuron_tag": u_neuron_tag,
    }
    return metrics, scores


def run_surgical_amnesia(
    ev: UnifiedMultiDomainEvaluator,
    scores: Dict[str, np.ndarray],
    *,
    domain_fracs: Sequence[float] = (0.10, 0.20, 0.35, 0.50),
    task_fracs: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.30),
    n_random_draws: int = 5,
    seed: int = 11,
) -> Dict[str, Any]:
    """Selective hidden-engram surgical erasure (domain-level + 10-task-level + norm-matched recurrent weight surgery)."""
    N = ev.N
    sc_a0, _ = ev.rollout_domain("audio")
    sc_v0, _ = ev.rollout_domain("visual")
    pa0, pv0 = sc_a0.argmax(axis=1), sc_v0.argmax(axis=1)
    base_tasks = _per_task_acc(pa0, ev.y_aud, pv0, ev.y_vis)
    base_aud = float(np.mean(base_tasks[:5]))
    base_vis = float(np.mean(base_tasks[5:]))

    rng = np.random.default_rng(seed + 1500)

    # 1. Domain-Level Surgical Amnesia (on SHARED hidden neurons only!)
    dom_curve: Dict[str, Any] = {}
    for frac in domain_fracs:
        m = max(1, int(round(float(frac) * N)))
        rnd_a_drops, rnd_v_drops = [], []
        for _ in range(n_random_draws):
            idx = rng.choice(N, size=m, replace=False)
            mask = torch.zeros(N, dtype=torch.bool)
            mask[idx] = True
            sa, _ = ev.rollout_domain("audio", ablate_mask=mask)
            sv, _ = ev.rollout_domain("visual", ablate_mask=mask)
            tk = _per_task_acc(sa.argmax(axis=1), ev.y_aud, sv.argmax(axis=1), ev.y_vis)
            rnd_a_drops.append(base_aud - float(np.mean(tk[:5])))
            rnd_v_drops.append(base_vis - float(np.mean(tk[5:])))

        rankers = {"static_ro": scores["d_ro"], "static_sens": scores["d_sens"]}
        if ev.is_paula:
            rankers["static_stc"] = scores["d_stc"]

        r_out: Dict[str, Any] = {}
        for rname, vec in rankers.items():
            # Erase Audio (highest +vec) vs preserve Visual
            idx_aud = np.argsort(vec)[-m:]
            mask_a = torch.zeros(N, dtype=torch.bool)
            mask_a[idx_aud] = True
            sa, _ = ev.rollout_domain("audio", ablate_mask=mask_a)
            sv, _ = ev.rollout_domain("visual", ablate_mask=mask_a)
            tk_ea = _per_task_acc(sa.argmax(axis=1), ev.y_aud, sv.argmax(axis=1), ev.y_vis)
            ea_tgt = base_aud - float(np.mean(tk_ea[:5]))
            ea_col = base_vis - float(np.mean(tk_ea[5:]))

            # Erase Visual (lowest -vec) vs preserve Audio
            idx_vis = np.argsort(-vec)[-m:]
            mask_v = torch.zeros(N, dtype=torch.bool)
            mask_v[idx_vis] = True
            sa2, _ = ev.rollout_domain("audio", ablate_mask=mask_v)
            sv2, _ = ev.rollout_domain("visual", ablate_mask=mask_v)
            tk_ev = _per_task_acc(sa2.argmax(axis=1), ev.y_aud, sv2.argmax(axis=1), ev.y_vis)
            ev_tgt = base_vis - float(np.mean(tk_ev[5:]))
            ev_col = base_aud - float(np.mean(tk_ev[:5]))

            tgt_m = 0.5 * (ea_tgt + ev_tgt)
            col_m = 0.5 * (ea_col + ev_col)
            r_out[rname] = {
                "erase_audio_target_drop": float(ea_tgt),
                "erase_audio_visual_col_drop": float(ea_col),
                "erase_audio_visual_retained": float(np.mean(tk_ea[5:])),
                "erase_visual_target_drop": float(ev_tgt),
                "erase_visual_audio_col_drop": float(ev_col),
                "erase_visual_audio_retained": float(np.mean(tk_ev[:5])),
                "mean_target_drop": float(tgt_m),
                "mean_other_domain_col_drop": float(col_m),
                "domain_selectivity_ratio": float(tgt_m / max(0.5, col_m)),
                "domain_excess_vs_rand": float(tgt_m - 0.5 * (np.mean(rnd_a_drops) + np.mean(rnd_v_drops))),
            }

        dom_curve[f"{frac:.2f}"] = {
            "m": m,
            "random_control": {
                "audio_drop": float(np.mean(rnd_a_drops)),
                "visual_drop": float(np.mean(rnd_v_drops)),
                "mean_drop": float(0.5 * (np.mean(rnd_a_drops) + np.mean(rnd_v_drops))),
            },
            "modes": r_out,
        }

    # 2. Single-Task Surgical Amnesia across all 10 tasks (same-domain vs cross-domain collateral!)
    s_task = scores["s_static_task"]  # [N, 10]
    task_curve: Dict[str, Any] = {}
    for frac in task_fracs:
        m = max(1, int(round(float(frac) * N)))
        rnd_drops = []
        for _ in range(n_random_draws):
            idx = rng.choice(N, size=m, replace=False)
            mask = torch.zeros(N, dtype=torch.bool)
            mask[idx] = True
            sa, _ = ev.rollout_domain("audio", ablate_mask=mask)
            sv, _ = ev.rollout_domain("visual", ablate_mask=mask)
            tk = _per_task_acc(sa.argmax(axis=1), ev.y_aud, sv.argmax(axis=1), ev.y_vis)
            rnd_drops.append(float(np.mean(base_tasks - tk)))

        tgt_l, same_col_l, cross_col_l, all_col_l, all_abs_l = [], [], [], [], []
        for t in range(10):
            top_idx = np.argsort(s_task[:, t])[-m:]
            mask = torch.zeros(N, dtype=torch.bool)
            mask[top_idx] = True
            sa, _ = ev.rollout_domain("audio", ablate_mask=mask)
            sv, _ = ev.rollout_domain("visual", ablate_mask=mask)
            tk = _per_task_acc(sa.argmax(axis=1), ev.y_aud, sv.argmax(axis=1), ev.y_vis)
            diff = base_tasks - tk
            tgt_l.append(float(diff[t]))
            same_idx = [j for j in (range(5) if t < 5 else range(5, 10)) if j != t]
            cross_idx = list(range(5, 10) if t < 5 else range(5))
            other_idx = [j for j in range(10) if j != t]
            same_col_l.append(float(np.mean(diff[same_idx])))
            cross_col_l.append(float(np.mean(diff[cross_idx])))
            all_col_l.append(float(np.mean(diff[other_idx])))
            all_abs_l.append(float(np.mean(np.abs(diff[other_idx]))))

        tm = float(np.mean(tgt_l))
        sm = float(np.mean(same_col_l))
        cm = float(np.mean(cross_col_l))
        am = float(np.mean(all_col_l))
        aab = float(np.mean(all_abs_l))
        rm = float(np.mean(rnd_drops))
        task_curve[f"{frac:.2f}"] = {
            "m": m,
            "target_task_drop": tm,
            "same_domain_col_drop": sm,
            "cross_domain_col_drop": cm,
            "all_other_col_drop": am,
            "all_other_abs_change": aab,
            "random_control_drop": rm,
            "task_selectivity_ratio": float(tm / max(0.5, am)),
            "task_selectivity_ratio_abs": float(tm / max(0.5, aab)),
            "same_domain_selectivity_ratio": float(tm / max(0.5, sm)),
            "causal_excess_vs_rand": float(tm - rm),
            "per_task_target_drop": [round(x, 2) for x in tgt_l],
        }

    # 3. Norm-Matched Recurrent Synaptic Surgery (W_rec rows/cols incident to top-10% task engram vs exact L2-matched random)
    w_rec_base = ev.hl.W_rec.detach().clone() if ev.is_paula else ev.w_rec.detach().clone()
    rec_surgery: Dict[str, Any] = {}
    if w_rec_base is not None and float(w_rec_base.norm().item()) > 1e-6:
        m10 = max(1, int(round(0.10 * N)))
        tgt_r, col_r, rnd_r, norm_ratios = [], [], [], []
        for t in range(10):
            top_idx = np.argsort(s_task[:, t])[-m10:]
            w_mod = w_rec_base.clone()
            w_mod[:, top_idx] = 0.0
            w_mod[top_idx, :] = 0.0
            removed_norm = float((w_rec_base - w_mod).norm().item())
            sa, _ = ev.rollout_domain("audio", W_rec_override=w_mod)
            sv, _ = ev.rollout_domain("visual", W_rec_override=w_mod)
            tk = _per_task_acc(sa.argmax(axis=1), ev.y_aud, sv.argmax(axis=1), ev.y_vis)
            diff = base_tasks - tk
            tgt_r.append(float(diff[t]))
            col_r.append(float(np.mean(np.delete(diff, t))))

            # Exact L2-norm-matched random recurrent weight zeroing
            r_idx = rng.choice(N, size=m10, replace=False)
            w_rnd = w_rec_base.clone()
            delta_rnd = torch.zeros_like(w_rec_base)
            delta_rnd[:, r_idx] = w_rec_base[:, r_idx]
            delta_rnd[r_idx, :] = w_rec_base[r_idx, :]
            d_norm = float(delta_rnd.norm().item())
            scale = removed_norm / max(1e-8, d_norm)
            w_rnd = w_rec_base - delta_rnd * min(scale, 2.0)
            norm_ratios.append(float((w_rec_base - w_rnd).norm().item() / max(1e-8, removed_norm)))
            sa_r, _ = ev.rollout_domain("audio", W_rec_override=w_rnd)
            sv_r, _ = ev.rollout_domain("visual", W_rec_override=w_rnd)
            tk_r = _per_task_acc(sa_r.argmax(axis=1), ev.y_aud, sv_r.argmax(axis=1), ev.y_vis)
            rnd_r.append(float(np.mean(base_tasks - tk_r)))

        rec_surgery = {
            "target_task_drop": float(np.mean(tgt_r)),
            "other_task_col_drop": float(np.mean(col_r)),
            "norm_matched_random_drop": float(np.mean(rnd_r)),
            "selectivity_ratio": float(np.mean(tgt_r) / max(0.5, np.mean(col_r))),
            "mean_norm_match_ratio": float(np.mean(norm_ratios)),
        }

    return {
        "base_audio_acc": base_aud,
        "base_visual_acc": base_vis,
        "base_mean_acc": 0.5 * (base_aud + base_vis),
        "base_per_task_acc": [round(float(x), 2) for x in base_tasks],
        "domain_surgery": dom_curve,
        "task_surgery": task_curve,
        "recurrent_synapse_surgery": rec_surgery,
    }


def run_midstream_steering(
    ev: UnifiedMultiDomainEvaluator,
    scores: Dict[str, np.ndarray],
    *,
    engram_frac: float = 0.15,
    gains: Sequence[float] = (1.0, 2.0, 4.0, 6.0, 8.0, 12.0),
    n_random_draws: int = 3,
    seed: int = 11,
) -> Dict[str, Any]:
    """Live mid-stream (t in [T/4, 3T/4)) minimal-current behavioral steering + cross-domain hijacking + reversibility."""
    N = ev.N
    m = max(1, int(round(float(engram_frac) * N)))
    s_cls = scores.get("s_static_cls_mid", scores["s_static_cls"])  # [N, 20] aligned with mid-stream windows [1, 2]!

    sc_a0, O_a0 = ev.rollout_domain("audio", return_spikes=True)
    sc_v0, O_v0 = ev.rollout_domain("visual", return_spikes=True)
    assert O_a0 is not None and O_v0 is not None
    pa0, pv0 = sc_a0.argmax(axis=1), sc_v0.argmax(axis=1)
    base_sp_a = float(O_a0.sum(axis=1).mean())
    base_sp_v = float(O_v0.sum(axis=1).mean())

    Ta, Tv = ev.I_aud.shape[1], ev.I_vis.shape[1]
    wa0, wa1 = Ta // 4, (3 * Ta) // 4
    wv0, wv1 = Tv // 4, (3 * Tv) // 4

    # Post-pulse unperturbed final quarter baseline rates [B, N]
    post_a0 = O_a0[:, wa1:, :].mean(axis=1)
    post_v0 = O_v0[:, wv1:, :].mean(axis=1)

    I_std_a = max(1e-4, float(ev.I_aud.std().item()))
    I_std_v = max(1e-4, float(ev.I_vis.std().item()))

    rng = np.random.default_rng(seed + 2200)
    rand_draws = [rng.choice(N, size=m, replace=False) for _ in range(n_random_draws)]

    def _cos_recovery(p0: np.ndarray, p1: np.ndarray) -> float:
        num = np.sum(p0 * p1, axis=1)
        den = (np.linalg.norm(p0, axis=1) * np.linalg.norm(p1, axis=1)) + 1e-8
        return float(np.mean(num / den))

    curve: Dict[str, Any] = {}
    for gain in gains:
        da = float(gain) * I_std_a
        dv = float(gain) * I_std_v

        # 1. Norm-matched random mid-stream current injection
        rnd_within, rnd_cross, rnd_any, rnd_prec, rnd_ext_sp, rnd_recov = [], [], [], [], [], []
        for r_idx in rand_draws:
            Ia_d = torch.zeros_like(ev.I_aud)
            Ia_d[:, wa0:wa1, r_idx] = da
            Iv_d = torch.zeros_like(ev.I_vis)
            Iv_d[:, wv0:wv1, r_idx] = dv
            sa_r, Oa_r = ev.rollout_domain("audio", I_delta=Ia_d, return_spikes=True)
            sv_r, Ov_r = ev.rollout_domain("visual", I_delta=Iv_d, return_spikes=True)
            assert Oa_r is not None and Ov_r is not None
            pra, prv = sa_r.argmax(axis=1), sv_r.argmax(axis=1)
            ext_sp = 0.5 * ((float(Oa_r.sum(axis=1).mean()) - base_sp_a) + (float(Ov_r.sum(axis=1).mean()) - base_sp_v))
            rnd_ext_sp.append(ext_sp)
            rnd_recov.append(0.5 * (_cos_recovery(post_a0, Oa_r[:, wa1:, :].mean(axis=1)) + _cos_recovery(post_v0, Ov_r[:, wv1:, :].mean(axis=1))))

            for c in range(20):
                is_aud_c = c < 10
                # Within-domain trials vs cross-domain trials
                ea = (ev.y_aud != c) & (pa0 != c)
                ev_m = (ev.y_vis != c) & (pv0 != c)
                fa_t = 100.0 * float((pra[ea] == c).mean()) if np.any(ea) else 0.0
                fv_t = 100.0 * float((prv[ev_m] == c).mean()) if np.any(ev_m) else 0.0
                fa_a = 100.0 * float((pra[ea] != pa0[ea]).mean()) if np.any(ea) else 0.0
                fv_a = 100.0 * float((prv[ev_m] != pv0[ev_m]).mean()) if np.any(ev_m) else 0.0
                if is_aud_c:
                    rnd_within.append(fa_t)
                    rnd_cross.append(fv_t)
                else:
                    rnd_within.append(fv_t)
                    rnd_cross.append(fa_t)
                tot_t = 0.5 * (fa_t + fv_t)
                tot_a = 0.5 * (fa_a + fv_a)
                rnd_any.append(tot_a)
                rnd_prec.append(100.0 * tot_t / max(1e-3, tot_a) if tot_a > 1e-3 else 0.0)

        # 2. Targeted static-engram mid-stream steering (all 20 classes)
        st_within, st_cross, st_overall, st_any, st_prec_w, st_prec_all, st_ext_sp, st_recov = [], [], [], [], [], [], [], []
        for c in range(20):
            top_idx = np.argsort(s_cls[:, c])[-m:]
            Ia_d = torch.zeros_like(ev.I_aud)
            Ia_d[:, wa0:wa1, top_idx] = da
            Iv_d = torch.zeros_like(ev.I_vis)
            Iv_d[:, wv0:wv1, top_idx] = dv
            sa_s, Oa_s = ev.rollout_domain("audio", I_delta=Ia_d, return_spikes=True)
            sv_s, Ov_s = ev.rollout_domain("visual", I_delta=Iv_d, return_spikes=True)
            assert Oa_s is not None and Ov_s is not None
            psa, psv = sa_s.argmax(axis=1), sv_s.argmax(axis=1)

            ext_sp = 0.5 * ((float(Oa_s.sum(axis=1).mean()) - base_sp_a) + (float(Ov_s.sum(axis=1).mean()) - base_sp_v))
            st_ext_sp.append(ext_sp)
            st_recov.append(0.5 * (_cos_recovery(post_a0, Oa_s[:, wa1:, :].mean(axis=1)) + _cos_recovery(post_v0, Ov_s[:, wv1:, :].mean(axis=1))))

            ea = (ev.y_aud != c) & (pa0 != c)
            ev_m = (ev.y_vis != c) & (pv0 != c)
            fa_t = 100.0 * float((psa[ea] == c).mean()) if np.any(ea) else 0.0
            fv_t = 100.0 * float((psv[ev_m] == c).mean()) if np.any(ev_m) else 0.0
            fa_a = 100.0 * float((psa[ea] != pa0[ea]).mean()) if np.any(ea) else 0.0
            fv_a = 100.0 * float((psv[ev_m] != pv0[ev_m]).mean()) if np.any(ev_m) else 0.0

            if c < 10:
                w_t, w_a, cr_t = fa_t, fa_a, fv_t
            else:
                w_t, w_a, cr_t = fv_t, fv_a, fa_t
            ov_t = 0.5 * (fa_t + fv_t)
            ov_a = 0.5 * (fa_a + fv_a)
            st_within.append(w_t)
            st_cross.append(cr_t)
            st_overall.append(ov_t)
            st_any.append(ov_a)
            st_prec_w.append(100.0 * w_t / max(1e-3, w_a) if w_a > 1e-3 else 0.0)
            st_prec_all.append(100.0 * ov_t / max(1e-3, ov_a) if ov_a > 1e-3 else 0.0)

        ov_m = float(np.mean(st_overall))
        r_ov_m = 0.5 * (float(np.mean(rnd_within)) + float(np.mean(rnd_cross)))
        sp_m = float(np.mean(st_ext_sp))
        curve[f"{gain:.2f}"] = {
            "gain_std": float(gain),
            "m": m,
            "random_control": {
                "within_domain_flip": float(np.mean(rnd_within)),
                "cross_domain_hijack_flip": float(np.mean(rnd_cross)),
                "overall_target_flip": r_ov_m,
                "any_flip": float(np.mean(rnd_any)),
                "steering_precision": float(np.mean(rnd_prec)),
                "extra_spikes": float(np.mean(rnd_ext_sp)),
                "post_pulse_cosine_recovery": float(np.mean(rnd_recov)),
            },
            "static": {
                "within_domain_flip": float(np.mean(st_within)),
                "cross_domain_hijack_flip": float(np.mean(st_cross)),
                "overall_target_flip": ov_m,
                "any_flip": float(np.mean(st_any)),
                "within_domain_precision": float(np.mean(st_prec_w)),
                "steering_precision": float(np.mean(st_prec_all)),
                "extra_spikes": sp_m,
                "flip_per_extra_spike": float(ov_m / max(0.05, sp_m)),
                "steering_excess_vs_rand": float(ov_m - r_ov_m),
                "post_pulse_cosine_recovery": float(np.mean(st_recov)),
            },
        }

    # Interpolate minimal perturbation budget (gain_50 & extra_spikes_50) for >=50% overall target flip
    pts = sorted((v["gain_std"], v["static"]["overall_target_flip"], v["static"]["extra_spikes"]) for v in curve.values())
    gain_50: Optional[float] = None
    sp_50: Optional[float] = None
    for i, (g, fl, sp) in enumerate(pts):
        if fl >= 50.0:
            if i == 0:
                gain_50, sp_50 = float(g), float(sp)
            else:
                g0, fl0, sp0 = pts[i - 1]
                w = (50.0 - fl0) / max(1e-6, fl - fl0)
                gain_50 = float(g0 + w * (g - g0))
                sp_50 = float(sp0 + w * (sp - sp0))
            break

    return {
        "engram_frac": float(engram_frac),
        "m": m,
        "window_audio": [wa0, wa1, Ta],
        "window_visual": [wv0, wv1, Tv],
        "gain_for_50pct_flip": gain_50,
        "extra_spikes_for_50pct_flip": sp_50,
        "curve": curve,
    }
