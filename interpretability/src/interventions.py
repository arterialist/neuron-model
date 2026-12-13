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
        return_spikes: bool = False,
    ) -> Any:
        """Run exact PAULA somatic + recurrent + 4-window readout rollout with optional silencing/steering."""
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
        if return_spikes:
            mean_sp = float(O_seq.sum(dim=1).mean().item())
            return V_ro.numpy(), mean_sp
        return V_ro.numpy()


class FastBPCausalEvaluator:
    """Caches fc_in(X_eval) for fast exact somatic-silencing & steering rollouts in BackpropRecurrentSNN."""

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
            self.I_arr = self.in_cur  # Unified alias for steering perturbations
            self.beta = torch.sigmoid(model.beta_logit).unsqueeze(0)
            self.w_rec = (model.W_rec * model.rec_diag_mask).detach()

    @torch.no_grad()
    def predict_scores_masked(
        self,
        ablate_mask: Optional[torch.Tensor] = None,
        I_arr_override: Optional[torch.Tensor] = None,
        return_spikes: bool = False,
    ) -> Any:
        B, T, N = self.B, self.T, self.N
        I_base = self.in_cur if I_arr_override is None else I_arr_override
        mem = torch.zeros((B, N), dtype=torch.float32)
        spk = torch.zeros((B, N), dtype=torch.float32)
        keep_mask = (~ablate_mask.to(dtype=torch.bool)).to(torch.float32).unsqueeze(0) if ablate_mask is not None else None
        spk_list = []
        for t in range(T):
            cur_t = I_base[:, t, :] + spk @ self.w_rec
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
        if return_spikes:
            mean_sp = float(O_seq.sum(dim=1).mean().item())
            return logits, mean_sp
        return logits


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
    evaluator: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate causal necessity & collateral damage across ablation fractions on held-out test set."""
    evaluator = evaluator if evaluator is not None else make_causal_evaluator(model, X_te, y_te)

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


def make_causal_evaluator(model: Any, X_te: np.ndarray, y_te: np.ndarray) -> Any:
    if isinstance(model, PAULASpikingNetwork):
        return FastPAULACausalEvaluator(model, X_te, y_te)
    if isinstance(model, BackpropRecurrentSNN):
        return FastBPCausalEvaluator(model, X_te, y_te)
    raise TypeError(f"Unsupported model: {type(model)}")


def _one_vs_rest_metrics(preds: np.ndarray, y: np.ndarray, c: int, base_cls_acc: np.ndarray) -> Dict[str, float]:
    """Compute target recall, FPR, balanced accuracy (anti-collapse!), F1, and other-class accuracy."""
    pos = y == c
    neg = ~pos
    pred_pos = preds == c
    tp = float(np.sum(pos & pred_pos))
    fp = float(np.sum(neg & pred_pos))
    fn = float(np.sum(pos & (~pred_pos)))
    recall = 100.0 * tp / max(1.0, float(np.sum(pos)))
    fpr = 100.0 * fp / max(1.0, float(np.sum(neg)))
    bal_acc = 0.5 * (recall + (100.0 - fpr))
    f1 = 100.0 * (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    cls_now = _per_class_acc(preds, y, num_classes=len(base_cls_acc))
    other_acc = float(np.mean(np.delete(cls_now, c)))
    return {
        "target_recall": float(recall),
        "target_fpr": float(fpr),
        "target_balanced_acc": float(bal_acc),
        "target_f1": float(f1),
        "keep_other_acc": other_acc,
    }


def run_causal_sufficiency_scaling(
    model: Any,
    X_te: np.ndarray,
    y_te: np.ndarray,
    s_act: np.ndarray,
    s_static: np.ndarray,
    *,
    keep_fractions: Sequence[float] = (0.05, 0.10, 0.20, 0.30, 0.50),
    n_random_draws: int = 5,
    seed: int = 11,
    evaluator: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate causal sufficiency: keep ONLY top-k engram neurons (silence N-k) vs keep k random neurons.

    Uses One-vs-Rest Balanced Accuracy = 0.5*(Recall + (1-FPR)) and F1 so trivial all-c collapse scores 50% (chance).
    """
    ev = evaluator if evaluator is not None else make_causal_evaluator(model, X_te, y_te)
    N = ev.N
    C = ev.num_classes
    base_preds = ev.predict_scores_masked(None).argmax(axis=1)
    base_cls_acc = _per_class_acc(base_preds, y_te, num_classes=C)
    base_ovr = [_one_vs_rest_metrics(base_preds, y_te, c, base_cls_acc) for c in range(C)]
    base_bal_mean = float(np.mean([r["target_balanced_acc"] for r in base_ovr]))
    base_f1_mean = float(np.mean([r["target_f1"] for r in base_ovr]))

    rng = np.random.default_rng(seed + 700)
    curve: Dict[str, Any] = {}

    for frac in keep_fractions:
        k = max(1, int(round(float(frac) * N)))
        actual_frac = float(k) / float(N)

        # Random-k keep baseline
        rand_rec, rand_fpr, rand_bal, rand_f1, rand_oth = [], [], [], [], []
        for _ in range(n_random_draws):
            keep_idx = rng.choice(N, size=k, replace=False)
            ablate_mask = torch.ones(N, dtype=torch.bool)
            ablate_mask[keep_idx] = False
            preds_r = ev.predict_scores_masked(ablate_mask).argmax(axis=1)
            for c in range(C):
                m_c = _one_vs_rest_metrics(preds_r, y_te, c, base_cls_acc)
                rand_rec.append(m_c["target_recall"])
                rand_fpr.append(m_c["target_fpr"])
                rand_bal.append(m_c["target_balanced_acc"])
                rand_f1.append(m_c["target_f1"])
                rand_oth.append(m_c["keep_other_acc"])

        modes = {"activity": s_act, "static": s_static}
        mode_res: Dict[str, Any] = {}
        for mode_name, score_mat in modes.items():
            recs, fprs, bals, f1s, oths = [], [], [], [], []
            for c in range(C):
                keep_idx = np.argsort(score_mat[:, c])[-k:]
                ablate_mask = torch.ones(N, dtype=torch.bool)
                ablate_mask[keep_idx] = False
                preds = ev.predict_scores_masked(ablate_mask).argmax(axis=1)
                m_c = _one_vs_rest_metrics(preds, y_te, c, base_cls_acc)
                recs.append(m_c["target_recall"])
                fprs.append(m_c["target_fpr"])
                bals.append(m_c["target_balanced_acc"])
                f1s.append(m_c["target_f1"])
                oths.append(m_c["keep_other_acc"])

            r_bal = float(np.mean(rand_bal))
            r_rec = float(np.mean(rand_rec))
            r_f1 = float(np.mean(rand_f1))
            m_bal = float(np.mean(bals))
            m_rec = float(np.mean(recs))
            m_f1 = float(np.mean(f1s))
            mode_res[mode_name] = {
                "target_recall": m_rec,
                "target_fpr": float(np.mean(fprs)),
                "target_balanced_acc": m_bal,
                "target_f1": m_f1,
                "keep_other_acc": float(np.mean(oths)),
                "balanced_acc_excess_vs_rand": float(m_bal - r_bal),
                "recall_excess_vs_rand": float(m_rec - r_rec),
                "f1_excess_vs_rand": float(m_f1 - r_f1),
                "balanced_acc_retention_pct": float(100.0 * (m_bal - 50.0) / max(1e-3, base_bal_mean - 50.0)),
            }

        curve[f"{frac:.2f}"] = {
            "k": k,
            "actual_frac": actual_frac,
            "random_control": {
                "target_recall": float(np.mean(rand_rec)),
                "target_fpr": float(np.mean(rand_fpr)),
                "target_balanced_acc": float(np.mean(rand_bal)),
                "target_f1": float(np.mean(rand_f1)),
                "keep_other_acc": float(np.mean(rand_oth)),
            },
            "activity": mode_res["activity"],
            "static": mode_res["static"],
        }

    return {
        "base_balanced_acc": base_bal_mean,
        "base_f1": base_f1_mean,
        "curve": curve,
    }


def run_realtime_causal_steering(
    model: Any,
    X_te: np.ndarray,
    y_te: np.ndarray,
    s_act: np.ndarray,
    s_static: np.ndarray,
    *,
    engram_frac: float = 0.10,
    gains: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    n_random_draws: int = 5,
    seed: int = 11,
    evaluator: Optional[Any] = None,
) -> Dict[str, Any]:
    """Steer unseen test utterances toward target class c via real-time depolarizing current injection.

    Compares Activity-discovered and Static-connectome engram steering against norm-matched
    and size-matched random-neuron current injections across normalized current gains.
    """
    ev = evaluator if evaluator is not None else make_causal_evaluator(model, X_te, y_te)
    N = ev.N
    C = ev.num_classes
    m = max(1, int(round(float(engram_frac) * N)))

    base_scores, base_sp = ev.predict_scores_masked(None, return_spikes=True)
    base_preds = base_scores.argmax(axis=1)
    I_base = ev.I_arr  # [B, T, N]
    I_std = max(1e-4, float(I_base.std().item()))

    rng = np.random.default_rng(seed + 1100)
    rand_idx_draws = [rng.choice(N, size=m, replace=False) for _ in range(n_random_draws)]

    curve: Dict[str, Any] = {}
    for gain in gains:
        delta = float(gain) * I_std
        # 1. Norm-matched random steering
        rnd_flip_tgt, rnd_flip_any, rnd_prec, rnd_true_pres, rnd_extra_sp = [], [], [], [], []
        for r_idx in rand_idx_draws:
            I_pert = I_base.clone()
            I_pert[:, :, r_idx] += delta
            sc_r, sp_r = ev.predict_scores_masked(None, I_arr_override=I_pert, return_spikes=True)
            preds_r = sc_r.argmax(axis=1)
            rnd_extra_sp.append(sp_r - base_sp)
            for c in range(C):
                elig = (y_te != c) & (base_preds != c)
                tgt_flip = 100.0 * float((preds_r[elig] == c).mean()) if np.any(elig) else 0.0
                any_flip = 100.0 * float((preds_r[elig] != base_preds[elig]).mean()) if np.any(elig) else 0.0
                prec = 100.0 * tgt_flip / max(1e-3, any_flip) if any_flip > 1e-3 else 0.0
                true_c = y_te == c
                pres = 100.0 * float((preds_r[true_c] == c).mean()) if np.any(true_c) else 0.0
                rnd_flip_tgt.append(tgt_flip)
                rnd_flip_any.append(any_flip)
                rnd_prec.append(prec)
                rnd_true_pres.append(pres)

        r_tgt_m = float(np.mean(rnd_flip_tgt))
        r_any_m = float(np.mean(rnd_flip_any))
        r_prec_m = float(np.mean(rnd_prec))
        r_sp_m = float(np.mean(rnd_extra_sp))

        # 2. Targeted engram steering (activity & static)
        modes = {"activity": s_act, "static": s_static}
        mode_res: Dict[str, Any] = {}
        for mode_name, score_mat in modes.items():
            flips_tgt, flips_any, precs, true_pres, extra_sps = [], [], [], [], []
            for c in range(C):
                top_idx = np.argsort(score_mat[:, c])[-m:]
                I_pert = I_base.clone()
                I_pert[:, :, top_idx] += delta
                sc_s, sp_s = ev.predict_scores_masked(None, I_arr_override=I_pert, return_spikes=True)
                preds_s = sc_s.argmax(axis=1)
                elig = (y_te != c) & (base_preds != c)
                tgt_flip = 100.0 * float((preds_s[elig] == c).mean()) if np.any(elig) else 0.0
                any_flip = 100.0 * float((preds_s[elig] != base_preds[elig]).mean()) if np.any(elig) else 0.0
                prec = 100.0 * tgt_flip / max(1e-3, any_flip) if any_flip > 1e-3 else 0.0
                true_c = y_te == c
                pres = 100.0 * float((preds_s[true_c] == c).mean()) if np.any(true_c) else 0.0
                flips_tgt.append(tgt_flip)
                flips_any.append(any_flip)
                precs.append(prec)
                true_pres.append(pres)
                extra_sps.append(sp_s - base_sp)

            m_tgt = float(np.mean(flips_tgt))
            m_any = float(np.mean(flips_any))
            m_prec = float(np.mean(precs))
            m_sp = float(np.mean(extra_sps))
            mode_res[mode_name] = {
                "target_flip_rate": m_tgt,
                "target_flip_std": float(np.std(flips_tgt)),
                "any_flip_rate": m_any,
                "steering_precision": m_prec,
                "true_class_acc": float(np.mean(true_pres)),
                "extra_spikes": m_sp,
                "steering_selectivity_ratio": float(m_tgt / max(0.5, r_tgt_m)),
                "steering_excess_vs_rand": float(m_tgt - r_tgt_m),
                "flip_per_extra_spike": float(m_tgt / max(0.05, m_sp)),
            }

        curve[f"{gain:.2f}"] = {
            "gain_std": float(gain),
            "delta_current": delta,
            "m": m,
            "random_control": {
                "target_flip_rate": r_tgt_m,
                "any_flip_rate": r_any_m,
                "steering_precision": r_prec_m,
                "true_class_acc": float(np.mean(rnd_true_pres)),
                "extra_spikes": r_sp_m,
            },
            "activity": mode_res["activity"],
            "static": mode_res["static"],
        }

    return {
        "engram_frac": float(engram_frac),
        "m": m,
        "base_I_std": I_std,
        "base_mean_spikes": float(base_sp),
        "curve": curve,
    }
