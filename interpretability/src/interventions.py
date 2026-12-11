"""Causal ablation & delay-lesion engine for PAULA and Backprop RSNNs (zero test leakage)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.models import BackpropRecurrentSNN, PAULASpikingNetwork


class FastPAULACausalEvaluator:
    """Caches feedforward current I_arr on X_test for exact, fast somatic-silencing rollouts."""

    def __init__(self, net: PAULASpikingNetwork, X_eval: np.ndarray, y_eval: np.ndarray) -> None:
        self.net = net
        self.hl = net.hidden_layers[0]
        self.cfg = self.hl.cfg
        self.N = int(self.hl.out_dim)
        self.y_eval = np.asarray(y_eval, dtype=np.int64)
        self.num_classes = int(net.num_classes)

        X_t = torch.from_numpy(np.asarray(X_eval, dtype=np.float32))
        self.B, self.T, _ = X_t.shape

        with torch.no_grad():
            if self.hl._dirty_bins or self.hl._w_bin is None:
                self.hl._rebuild_delay_bins()
            use_rust_drive = bool(self.cfg.use_rust_kernel and self.hl.device.type == "cpu")
            # Process in chunks to keep RAM modest, then concat [B, T, N]
            i_chunks = []
            for s0 in range(0, self.B, 256):
                I_arr_b, _, _ = self.hl._compute_feedforward_current(
                    X_t[s0 : s0 + 256], use_rust=use_rust_drive, record_traces=False
                )
                i_chunks.append(I_arr_b)
            self.I_arr = torch.cat(i_chunks, dim=0)  # [B, T, N]

            r_vec = (
                float(self.cfg.r_base) + float(self.cfg.k_homeo) * (self.hl.F_avg - float(self.cfg.f_target))
                if self.cfg.homeostatic_r
                else torch.full((self.N,), float(self.cfg.r_base), dtype=torch.float32)
            )
            r_vec = torch.clamp(r_vec, min=0.02, max=5.0)
            b_vec = r_vec + max(0.1, float(self.cfg.b_base - self.cfg.r_base))
            self.r_eff = r_vec.unsqueeze(0)
            self.b_eff = b_vec.unsqueeze(0)

            ro = net.readout_layer
            self.w_ro = (
                ro.u_i_info if ro.cfg.metaplastic_consolidation else (ro.u_i_info + ro.u_i_plast)
            ).detach().clone()

    @torch.no_grad()
    def predict_scores_masked(
        self,
        ablate_mask: Optional[torch.Tensor] = None,
        I_arr_override: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """Run exact PAULA somatic + recurrent + 4-window readout rollout with optional silencing."""
        cfg = self.cfg
        hl = self.hl
        B, T, N = self.B, self.T, self.N
        I_base = self.I_arr if I_arr_override is None else I_arr_override

        keep_mask: Optional[torch.Tensor] = None
        if ablate_mask is not None:
            keep_mask = (~ablate_mask.to(dtype=torch.bool)).to(torch.float32).unsqueeze(0)

        S = torch.zeros((B, N), dtype=torch.float32)
        O_prev = torch.zeros((B, N), dtype=torch.float32)
        t_last_fire = torch.full((B, N), -1e9, dtype=torch.float32)
        a_sfa = torch.zeros((B, N), dtype=torch.float32)
        w_res = torch.zeros((B, N), dtype=torch.float32) if cfg.sfa_resonant else None
        res_a = hl.sfa_res_a_vec.unsqueeze(0) if (cfg.sfa_resonant and hl.sfa_res_a_vec is not None) else None
        res_dec = hl.sfa_decay_vec.unsqueeze(0) if (cfg.sfa_resonant and hl.sfa_decay_vec is not None) else None
        I_inh = torch.zeros((B,), dtype=torch.float32)
        inv_lam = hl.inv_lambda_vec.unsqueeze(0)
        w_rec = hl.W_rec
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

            O_cur = torch.where(fired, torch.full_like(S, float(cfg.p)), torch.zeros_like(S))
            S = torch.where(fired, torch.zeros_like(S), S)
            t_last_fire = torch.where(fired, torch.full_like(t_last_fire, float(t)), t_last_fire)
            if cfg.sfa_resonant and w_res is not None and res_a is not None and res_dec is not None:
                w_res = torch.clamp(
                    res_dec * w_res + (1.0 - res_dec) * (res_a * S) + float(cfg.sfa_inc) * O_cur,
                    -5.0,
                    5.0,
                )
                if keep_mask is not None:
                    w_res = w_res * keep_mask
            O_seq[:, t, :] = O_cur
            O_prev = O_cur

        chunks = torch.chunk(O_seq, self.net.n_ro_windows, dim=1)
        ro_feat = torch.cat([ch.mean(dim=1) for ch in chunks], dim=1)
        if self.net.cfg.ro_scale_norm:
            ro_feat = ro_feat * float(np.sqrt(1536.0 / float(max(1, ro_feat.shape[1]))))
        V_ro = ro_feat @ self.w_ro
        return V_ro.numpy()


class FastBPCausalEvaluator:
    """Caches fc_in(X_eval) for fast exact somatic-silencing rollouts in BackpropRecurrentSNN."""

    def __init__(self, model: BackpropRecurrentSNN, X_eval: np.ndarray, y_eval: np.ndarray) -> None:
        self.model = model
        self.model.eval()
        self.N = int(model.hidden_dim)
        self.y_eval = np.asarray(y_eval, dtype=np.int64)
        self.num_classes = int(model.num_classes)
        X_t = torch.from_numpy(np.asarray(X_eval, dtype=np.float32))
        self.B, self.T, _ = X_t.shape
        with torch.no_grad():
            self.in_cur = model.fc_in(X_t)
            self.beta = torch.sigmoid(model.beta_logit).unsqueeze(0)
            self.w_rec = (model.W_rec * model.rec_diag_mask).detach()

    @torch.no_grad()
    def predict_scores_masked(self, ablate_mask: Optional[torch.Tensor] = None) -> np.ndarray:
        B, T, N = self.B, self.T, self.N
        mem = torch.zeros((B, N), dtype=torch.float32)
        spk = torch.zeros((B, N), dtype=torch.float32)
        keep_mask = (~ablate_mask.to(dtype=torch.bool)).to(torch.float32).unsqueeze(0) if ablate_mask is not None else None
        spk_list = []
        for t in range(T):
            cur_t = self.in_cur[:, t, :] + spk @ self.w_rec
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
        return self.model.ro(feat).numpy()


def _per_class_acc(preds: np.ndarray, y: np.ndarray, num_classes: int = 20) -> np.ndarray:
    accs = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        m = y == c
        if np.any(m):
            accs[c] = float((preds[m] == c).mean() * 100.0)
    return accs


def verify_paula_evaluator_equivalence(net: PAULASpikingNetwork, X_sample: np.ndarray, y_sample: np.ndarray) -> float:
    """Verify FastPAULACausalEvaluator matches net.predict_scores within 1e-4."""
    sc_ref = net.predict_scores(X_sample, batch_size=128)
    ev = FastPAULACausalEvaluator(net, X_sample, y_sample)
    sc_fast = ev.predict_scores_masked(None)
    max_diff = float(np.max(np.abs(sc_ref - sc_fast)))
    return max_diff


def run_causal_ablation_scaling(
    model: Any,
    X_te: np.ndarray,
    y_te: np.ndarray,
    s_act: np.ndarray,
    s_static: np.ndarray,
    *,
    fractions: Sequence[float] = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30),
    n_random_draws: int = 5,
    seed: int = 11,
) -> Dict[str, Any]:
    """Evaluate causal necessity & collateral damage across ablation fractions on held-out test set."""
    if isinstance(model, PAULASpikingNetwork):
        evaluator: Any = FastPAULACausalEvaluator(model, X_te, y_te)
    elif isinstance(model, BackpropRecurrentSNN):
        evaluator = FastBPCausalEvaluator(model, X_te, y_te)
    else:
        raise TypeError(f"Unsupported model: {type(model)}")

    N = evaluator.N
    C = evaluator.num_classes
    base_scores = evaluator.predict_scores_masked(None)
    base_preds = base_scores.argmax(axis=1)
    base_acc_total = float((base_preds == y_te).mean() * 100.0)
    base_cls_acc = _per_class_acc(base_preds, y_te, num_classes=C)

    rng = np.random.default_rng(seed + 500)
    curve: Dict[str, Any] = {}

    for frac in fractions:
        m = max(1, int(round(float(frac) * N)))
        actual_frac = float(m) / float(N)

        # 1. Random-m baseline (n_random_draws shared across all 20 classes)
        rand_tgt_drops, rand_col_drops, rand_tot_drops = [], [], []
        for _ in range(n_random_draws):
            idx_r = rng.choice(N, size=m, replace=False)
            mask_r = torch.zeros(N, dtype=torch.bool)
            mask_r[idx_r] = True
            preds_r = evaluator.predict_scores_masked(mask_r).argmax(axis=1)
            cls_r = _per_class_acc(preds_r, y_te, num_classes=C)
            tot_r = float((preds_r == y_te).mean() * 100.0)
            rand_tot_drops.append(base_acc_total - tot_r)
            for c in range(C):
                drop_c = base_cls_acc[c] - cls_r[c]
                other_drop = float(np.mean(np.delete(base_cls_acc - cls_r, c)))
                rand_tgt_drops.append(float(drop_c))
                rand_col_drops.append(float(other_drop))

        # 2. Activity-guided (train-only) & Static-connectome-guided ablation across all 20 classes
        modes = {"activity": s_act, "static": s_static}
        mode_res: Dict[str, Any] = {}
        for mode_name, score_mat in modes.items():
            tgt_drops, col_drops, col_abs_changes = [], [], []
            for c in range(C):
                top_idx = np.argsort(score_mat[:, c])[-m:]
                mask = torch.zeros(N, dtype=torch.bool)
                mask[top_idx] = True
                preds = evaluator.predict_scores_masked(mask).argmax(axis=1)
                cls_now = _per_class_acc(preds, y_te, num_classes=C)
                diff_vec = base_cls_acc - cls_now
                tgt_drop = float(diff_vec[c])
                col_drop = float(np.mean(np.delete(diff_vec, c)))
                col_abs = float(np.mean(np.abs(np.delete(diff_vec, c))))
                tgt_drops.append(tgt_drop)
                col_drops.append(col_drop)
                col_abs_changes.append(col_abs)

            mean_tgt = float(np.mean(tgt_drops))
            mean_col = float(np.mean(col_drops))
            mean_col_abs = float(np.mean(col_abs_changes))
            rand_tgt = float(np.mean(rand_tgt_drops))
            rand_col = float(np.mean(rand_col_drops))
            sel_ratio = mean_tgt / max(0.5, mean_col)
            sel_ratio_abs = mean_tgt / max(0.5, mean_col_abs)
            mode_res[mode_name] = {
                "target_drop_mean": mean_tgt,
                "target_drop_std": float(np.std(tgt_drops)),
                "collateral_drop_mean": mean_col,
                "collateral_abs_change_mean": mean_col_abs,
                "specificity_margin": float(mean_tgt - mean_col),
                "causal_excess_vs_rand": float(mean_tgt - rand_tgt),
                "selectivity_ratio": float(sel_ratio),
                "selectivity_ratio_abs": float(sel_ratio_abs),
                "per_class_target_drop": [round(float(x), 2) for x in tgt_drops],
            }

        curve[f"{frac:.2f}"] = {
            "m": m,
            "actual_frac": actual_frac,
            "random_control": {
                "target_drop_mean": float(np.mean(rand_tgt_drops)),
                "collateral_drop_mean": float(np.mean(rand_col_drops)),
                "total_acc_drop_mean": float(np.mean(rand_tot_drops)),
            },
            "activity": mode_res["activity"],
            "static": mode_res["static"],
        }

    # Compute critical fraction m*/N to achieve >= 40 percentage points target drop (linearly interpolated)
    def _crit_frac(mode_key: str, threshold_drop: float = 40.0) -> Tuple[Optional[float], Optional[float]]:
        pts = sorted((v["actual_frac"], v[mode_key]["target_drop_mean"], v[mode_key]["collateral_drop_mean"]) for v in curve.values())
        for i, (fr, td, cd) in enumerate(pts):
            if td >= threshold_drop:
                if i == 0:
                    return float(fr), float(cd)
                fr0, td0, cd0 = pts[i - 1]
                w = (threshold_drop - td0) / max(1e-6, td - td0)
                return float(fr0 + w * (fr - fr0)), float(cd0 + w * (cd - cd0))
        return None, None

    crit_act_f, crit_act_col = _crit_frac("activity", 40.0)
    crit_stat_f, crit_stat_col = _crit_frac("static", 40.0)

    return {
        "base_test_acc": base_acc_total,
        "base_per_class_acc": [round(float(x), 2) for x in base_cls_acc],
        "curve": curve,
        "crit_frac_40pt_activity": crit_act_f,
        "crit_col_at_40pt_activity": crit_act_col,
        "crit_frac_40pt_static": crit_stat_f,
        "crit_col_at_40pt_static": crit_stat_col,
    }


@torch.no_grad()
def eval_paula_delay_specificity(
    net: PAULASpikingNetwork,
    X_te: np.ndarray,
    y_te: np.ndarray,
    s_act: np.ndarray,
    *,
    frac: float = 0.10,
    seed: int = 11,
) -> Dict[str, Any]:
    """Test whether PAULA's learned conduction delays on engram neurons are causally necessary.

    Compares replacing learned delays with global mean delay (preserving weights & total drive norm)
    for top-m class-engram neurons vs random-m neurons on held-out test speakers.
    """
    hl = net.hidden_layers[0]
    N = hl.out_dim
    n_br = hl.n_branches
    C = net.num_classes
    m = max(1, int(round(frac * N)))

    orig_delays = hl.delays.detach().clone()
    mean_delay = float(orig_delays.mean().item())
    ev_base = FastPAULACausalEvaluator(net, X_te, y_te)
    base_preds = ev_base.predict_scores_masked(None).argmax(axis=1)
    base_cls_acc = _per_class_acc(base_preds, y_te, num_classes=C)

    # 1. Global delay-flatten control (sanity check: do delays matter at all?)
    hl.delays.copy_(torch.full_like(orig_delays, mean_delay))
    hl._dirty_bins = True
    sc_all_flat = net.predict_scores(X_te, batch_size=256)
    all_flat_acc = float((sc_all_flat.argmax(axis=1) == y_te).mean() * 100.0)

    # 2. Target-engram delay flattening (flatten delays ONLY for top-m neurons of class c)
    tgt_drops, col_drops = [], []
    delays_reshaped = orig_delays.view(hl.in_dim, N, n_br)
    for c in range(C):
        top_idx = np.argsort(s_act[:, c])[-m:]
        d_mod = delays_reshaped.clone()
        d_mod[:, top_idx, :] = mean_delay
        hl.delays.copy_(d_mod.view(hl.in_dim, N * n_br))
        hl._dirty_bins = True
        preds = net.predict_scores(X_te, batch_size=256).argmax(axis=1)
        cls_now = _per_class_acc(preds, y_te, num_classes=C)
        diff = base_cls_acc - cls_now
        tgt_drops.append(float(diff[c]))
        col_drops.append(float(np.mean(np.delete(diff, c))))

    # 3. Random-m delay flattening (3 draws)
    rng = np.random.default_rng(seed + 900)
    rand_tgt, rand_col = [], []
    for _ in range(3):
        r_idx = rng.choice(N, size=m, replace=False)
        d_mod = delays_reshaped.clone()
        d_mod[:, r_idx, :] = mean_delay
        hl.delays.copy_(d_mod.view(hl.in_dim, N * n_br))
        hl._dirty_bins = True
        preds = net.predict_scores(X_te, batch_size=256).argmax(axis=1)
        cls_now = _per_class_acc(preds, y_te, num_classes=C)
        diff = base_cls_acc - cls_now
        for c in range(C):
            rand_tgt.append(float(diff[c]))
            rand_col.append(float(np.mean(np.delete(diff, c))))

    # Restore exact delays
    hl.delays.copy_(orig_delays)
    hl._dirty_bins = True

    base_total = float((base_preds == y_te).mean() * 100.0)
    return {
        "frac": float(frac),
        "m": int(m),
        "base_test_acc": base_total,
        "global_delay_flatten_acc": all_flat_acc,
        "global_delay_flatten_drop": float(base_total - all_flat_acc),
        "engram_delay_flatten_target_drop": float(np.mean(tgt_drops)),
        "engram_delay_flatten_col_drop": float(np.mean(col_drops)),
        "random_delay_flatten_target_drop": float(np.mean(rand_tgt)),
        "random_delay_flatten_col_drop": float(np.mean(rand_col)),
    }
