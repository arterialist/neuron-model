"""Mechanistic interpretability metrics: superposition, monosemanticity, and static connectome decoding."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.models import BackpropRecurrentSNN, PAULASpikingNetwork


@torch.no_grad()
def extract_hidden_spikes(
    model: Any,
    X: np.ndarray,
    *,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract hidden spike train [N_samples, T, N], logits [N_samples, C], and mean spikes."""
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
    n = len(X_t)
    O_list = []
    V_list = []

    if isinstance(model, PAULASpikingNetwork):
        for s0 in range(0, n, batch_size):
            xb = X_t[s0 : s0 + batch_size]
            V_ro, _, hid_outs, _ = model.forward_batch(
                xb, record_traces=False, update_homeostasis=False, training=False
            )
            O_seq = hid_outs[0]["O_seq"].detach().cpu().numpy()
            O_list.append(O_seq)
            V_list.append(V_ro.detach().cpu().numpy())
    elif isinstance(model, BackpropRecurrentSNN):
        model.eval()
        for s0 in range(0, n, batch_size):
            xb = X_t[s0 : s0 + batch_size]
            logits, O_seq = model.forward_with_spikes(xb)
            O_list.append(O_seq.detach().cpu().numpy())
            V_list.append(logits.detach().cpu().numpy())
    else:
        raise TypeError(f"Unsupported model type: {type(model)}")

    O_all = np.concatenate(O_list, axis=0)
    V_all = np.concatenate(V_list, axis=0)
    mean_sp = float(O_all.sum(axis=1).mean())
    return O_all, V_all, mean_sp


def pool_4win(O_seq: np.ndarray, n_windows: int = 4) -> np.ndarray:
    """Pool [B, T, N] spike train into [B, n_windows * N] mean window rates."""
    chunks = np.array_split(O_seq, n_windows, axis=1)
    return np.concatenate([c.mean(axis=1) for c in chunks], axis=1)


def compute_class_tuning(
    O_seq: np.ndarray,
    y: np.ndarray,
    num_classes: int = 20,
    n_windows: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return rate tuning [N, C] (spikes/trial) and windowed tuning [N, W, C]."""
    B, T, N = O_seq.shape
    sp_counts = O_seq.sum(axis=1)  # [B, N]
    chunks = np.array_split(O_seq, n_windows, axis=1)
    win_rates = np.stack([c.mean(axis=1) for c in chunks], axis=1)  # [B, W, N]

    mu_rate = np.zeros((N, num_classes), dtype=np.float64)
    mu_win = np.zeros((N, n_windows, num_classes), dtype=np.float64)
    for c in range(num_classes):
        mask = y == c
        if np.any(mask):
            mu_rate[:, c] = sp_counts[mask].mean(axis=0)
            mu_win[:, :, c] = win_rates[mask].mean(axis=0).T
    return mu_rate, mu_win


def _linear_probe_acc(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_te: np.ndarray,
    y_te: np.ndarray,
    num_classes: int = 20,
    alpha: float = 2.0,
) -> float:
    d = F_tr.shape[1]
    Y = np.zeros((len(y_tr), num_classes), dtype=np.float64)
    Y[np.arange(len(y_tr)), y_tr] = 1.0
    mu = F_tr.mean(axis=0, keepdims=True)
    sd = F_tr.std(axis=0, keepdims=True) + 1e-6
    Xtr = (F_tr.astype(np.float64) - mu) / sd
    Xte = (F_te.astype(np.float64) - mu) / sd
    G = Xtr.T @ Xtr
    G[np.diag_indices(d)] += float(alpha)
    W = np.linalg.solve(G, Xtr.T @ Y)
    return float(((Xte @ W).argmax(axis=1) == y_te).mean() * 100.0)


def compute_superposition_metrics(
    O_tr: np.ndarray,
    y_tr: np.ndarray,
    O_te: np.ndarray,
    y_te: np.ndarray,
    *,
    num_classes: int = 20,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute rigorous out-of-sample monosemanticity, superposition geometry, and timing-vs-rate metrics.

    Returns (metrics_dict, activity_selectivity_matrix [N, C] computed strictly on train).
    """
    _, T, N = O_tr.shape
    mu_tr, mu_win_tr = compute_class_tuning(O_tr, y_tr, num_classes=num_classes)
    mu_te, mu_win_te = compute_class_tuning(O_te, y_te, num_classes=num_classes)

    # Train-only activity selectivity score s_act[j, c] = (mu[j,c] - mean(mu[j,-c])) / (mu[j,c] + mean(mu[j,-c]) + eps)
    # Also compute train d-prime / z-scored selectivity for neuron ranking
    sp_tr = O_tr.sum(axis=1)  # [B_tr, N]
    s_act = np.zeros((N, num_classes), dtype=np.float64)
    for c in range(num_classes):
        m_c = y_tr == c
        m_o = ~m_c
        mu_c = sp_tr[m_c].mean(axis=0)
        mu_o = sp_tr[m_o].mean(axis=0)
        sd_c = sp_tr[m_c].var(axis=0)
        sd_o = sp_tr[m_o].var(axis=0)
        # Positive t-like / d-prime selectivity for class c
        s_act[:, c] = (mu_c - mu_o) / np.sqrt(0.5 * (sd_c + sd_o) + 1e-4)

    # Active neurons on test (> 0.01 spikes/trial mean across classes)
    total_te = mu_te.sum(axis=1)
    mean_te_per_trial = total_te / float(num_classes)
    active_mask = mean_te_per_trial > 0.01
    dead_frac = float((~active_mask).mean())

    # Out-of-sample Selectivity Index using TRAIN-assigned preferred class c*_j
    pref_tr = np.argmax(mu_tr, axis=1)
    si_te = np.zeros(N, dtype=np.float64)
    si_win_te = np.zeros(N, dtype=np.float64)
    k_eff = np.full(N, float(num_classes), dtype=np.float64)
    tuning_corr = np.zeros(N, dtype=np.float64)

    for j in range(N):
        c_star = int(pref_tr[j])
        rest = np.delete(mu_te[j], c_star).mean()
        pref_v = mu_te[j, c_star]
        si_te[j] = (pref_v - rest) / (pref_v + rest + 1e-6)

        # Best single-window selectivity (using train-assigned (w*, c*) pair!)
        w_star, cw_star = np.unravel_index(np.argmax(mu_win_tr[j]), mu_win_tr[j].shape)
        w_pref = mu_win_te[j, w_star, cw_star]
        w_rest = np.delete(mu_win_te[j, w_star], cw_star).mean()
        si_win_te[j] = (w_pref - w_rest) / (w_pref + w_rest + 1e-6)

        row_te = np.maximum(0.0, mu_te[j])
        s1 = row_te.sum()
        s2 = np.sum(row_te ** 2)
        if s2 > 1e-12:
            k_eff[j] = (s1 * s1) / s2
        if np.std(mu_tr[j]) > 1e-8 and np.std(mu_te[j]) > 1e-8:
            tuning_corr[j] = float(np.corrcoef(mu_tr[j], mu_te[j])[0, 1])

    act_idx = np.where(active_mask)[0]
    if len(act_idx) == 0:
        act_idx = np.arange(N)

    # Firing sparsity (fraction of neuron-ticks that spike)
    firing_density = float((O_te > 0.0).mean())
    mean_spikes_per_neuron = float(O_te.sum(axis=1).mean())

    # Superposition geometry on 4-window features F_te [B_te, 4*N]
    F_tr = pool_4win(O_tr, n_windows=4)
    F_te = pool_4win(O_te, n_windows=4)
    R_tr = O_tr.mean(axis=1)
    R_te = O_te.mean(axis=1)

    # Raw & centered class prototypes in 4N space
    protos_raw = np.zeros((num_classes, F_te.shape[1]), dtype=np.float64)
    for c in range(num_classes):
        m = y_te == c
        if np.any(m):
            protos_raw[c] = F_te[m].mean(axis=0)
    protos_cent = protos_raw - F_te.mean(axis=0, keepdims=True)

    def _off_diag_cos(P: np.ndarray) -> Tuple[float, float]:
        norms = np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
        Pn = P / norms
        Cmat = np.abs(Pn @ Pn.T)
        off = Cmat[~np.eye(len(P), dtype=bool)]
        return float(off.mean()), float(off.max())

    raw_cos_mean, raw_cos_max = _off_diag_cos(protos_raw)
    cent_cos_mean, cent_cos_max = _off_diag_cos(protos_cent)

    # Participation Ratio of covariance (centered features)
    def _part_ratio(Xmat: np.ndarray) -> float:
        Xc = Xmat.astype(np.float64) - Xmat.mean(axis=0, keepdims=True)
        # Use smaller dimension Gram matrix for speed and exactness
        if Xc.shape[0] < Xc.shape[1]:
            G = (Xc @ Xc.T) / max(1, len(Xc) - 1)
        else:
            G = (Xc.T @ Xc) / max(1, len(Xc) - 1)
        evals = np.maximum(0.0, np.linalg.eigvalsh(G))
        s1 = evals.sum()
        s2 = np.sum(evals ** 2)
        return float((s1 * s1) / s2) if s2 > 1e-12 else 0.0

    pr_4win = _part_ratio(F_te)
    pr_rate = _part_ratio(R_te)

    # Probe comparison: rate-only vs 4-window temporal (fit on train, eval on test)
    probe_rate_acc = _linear_probe_acc(R_tr, y_tr, R_te, y_te, num_classes=num_classes)
    probe_4win_acc = _linear_probe_acc(F_tr, y_tr, F_te, y_te, num_classes=num_classes)

    metrics = {
        "firing_density": firing_density,
        "mean_spikes_per_neuron": mean_spikes_per_neuron,
        "dead_neuron_frac": dead_frac,
        "si_test_mean": float(si_te[act_idx].mean()),
        "si_test_median": float(np.median(si_te[act_idx])),
        "si_win_test_mean": float(si_win_te[act_idx].mean()),
        "temporal_multiplex_gain_si": float(si_win_te[act_idx].mean() - si_te[act_idx].mean()),
        "monosemantic_frac_si05": float((si_te[act_idx] >= 0.50).mean()),
        "monosemantic_frac_keff3": float((k_eff[act_idx] <= 3.0).mean()),
        "effective_polysemanticity_keff": float(k_eff[act_idx].mean()),
        "cross_split_tuning_corr": float(tuning_corr[act_idx].mean()),
        "proto_raw_cos_mean": raw_cos_mean,
        "proto_raw_cos_max": raw_cos_max,
        "proto_cent_cos_mean": cent_cos_mean,
        "proto_cent_cos_max": cent_cos_max,
        "pr_4win": pr_4win,
        "pr_4win_norm": float(pr_4win / float(4 * N)),
        "pr_rate": pr_rate,
        "pr_rate_norm": float(pr_rate / float(N)),
        "probe_rate_acc": probe_rate_acc,
        "probe_4win_acc": probe_4win_acc,
        "temporal_probe_gain_pct": float(probe_4win_acc - probe_rate_acc),
    }
    return metrics, s_act


def compute_static_readout_engram_scores(
    model: Any,
    *,
    num_classes: int = 20,
    n_windows: int = 4,
) -> np.ndarray:
    """Compute static-only neuron-to-class engram score [N, C] using ZERO inputs/labels."""
    if isinstance(model, PAULASpikingNetwork):
        ro = model.readout_layer
        w = ro.u_i_info if ro.cfg.metaplastic_consolidation else (ro.u_i_info + ro.u_i_plast)
        W_ro = w.detach().cpu().numpy()  # [4*N, C]
        N = model.hidden_dims[0]
    elif isinstance(model, BackpropRecurrentSNN):
        W_ro = model.ro.weight.detach().cpu().numpy().T  # [4*N, C]
        N = model.hidden_dim
    else:
        raise TypeError(f"Unsupported model type: {type(model)}")

    # Reshape [W, N, C] — excitatory positive projection summed over temporal windows
    W_win = W_ro.reshape(n_windows, N, num_classes)
    # Use positive excitatory drive from neuron j to class c minus mean positive drive to non-target classes
    W_pos = np.maximum(0.0, W_win).sum(axis=0)  # [N, C]
    sum_all = W_pos.sum(axis=1, keepdims=True)
    mean_other = (sum_all - W_pos) / float(max(1, num_classes - 1))
    s_static_pos = W_pos - mean_other

    # Also check signed margin in case inhibitory off-class weights carry selectivity
    W_sum = W_win.sum(axis=0)
    sum_signed = W_sum.sum(axis=1, keepdims=True)
    mean_other_signed = (sum_signed - W_sum) / float(max(1, num_classes - 1))
    s_static_signed = W_sum - mean_other_signed

    # Combine: positive excitatory readout selectivity is the primary causal engram signal;
    # keep signed margin stored too if needed, return positive-selective margin.
    return s_static_pos.astype(np.float64), s_static_signed.astype(np.float64)


def compute_connectome_metrics(
    model: Any,
    O_tr: np.ndarray,
    y_tr: np.ndarray,
    s_act: np.ndarray,
    *,
    num_classes: int = 20,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Evaluate how accurately static weights & delays predict train-activity engrams without test data."""
    s_static_pos, s_static_signed = compute_static_readout_engram_scores(model, num_classes=num_classes)
    N = s_static_pos.shape[0]

    # 1. Static readout-backtrace vs train-activity selectivity correlation & top-10% Jaccard
    rhos_pos, rhos_sig = [], []
    jacc_pos, jacc_sig = [], []
    k_top = max(5, int(round(0.10 * N)))
    for c in range(num_classes):
        r_p = spearmanr(s_static_pos[:, c], s_act[:, c]).statistic
        r_s = spearmanr(s_static_signed[:, c], s_act[:, c]).statistic
        rhos_pos.append(0.0 if np.isnan(r_p) else float(r_p))
        rhos_sig.append(0.0 if np.isnan(r_s) else float(r_s))

        top_act = set(np.argsort(s_act[:, c])[-k_top:].tolist())
        top_sp = set(np.argsort(s_static_pos[:, c])[-k_top:].tolist())
        top_ss = set(np.argsort(s_static_signed[:, c])[-k_top:].tolist())
        jacc_pos.append(len(top_act & top_sp) / float(len(top_act | top_sp)))
        jacc_sig.append(len(top_act & top_ss) / float(len(top_act | top_ss)))

    # 2. Pure sensory-connectome clustering (NO readout weights, NO labels!)
    # Extract static hidden input descriptors per neuron
    if isinstance(model, PAULASpikingNetwork):
        hl = model.hidden_layers[0]
        w_hid = hl.u_i_info if hl.cfg.metaplastic_consolidation else (hl.u_i_info + hl.u_i_plast)
        w_np = w_hid.detach().cpu().numpy()  # [in_dim, N * n_branches]
        d_np = hl.delays.detach().cpu().numpy() / max(1.0, float(hl.cfg.max_delay))
        # Concatenate weight pattern and weight-modulated delay pattern per neuron
        n_br = hl.n_branches
        w_resh = w_np.reshape(hl.in_dim, N, n_br).transpose(1, 0, 2).reshape(N, -1)
        wd_resh = (w_np * d_np).reshape(hl.in_dim, N, n_br).transpose(1, 0, 2).reshape(N, -1)
        feat_static = np.concatenate([w_resh, wd_resh], axis=1)
        if hl.W_rec is not None:
            w_rec_np = hl.W_rec.detach().cpu().numpy()
            feat_static = np.concatenate([feat_static, 0.5 * w_rec_np.T], axis=1)
    else:
        w_in = model.fc_in.weight.detach().cpu().numpy()  # [N, in_dim]
        w_rec_np = (model.W_rec * model.rec_diag_mask).detach().cpu().numpy()
        feat_static = np.concatenate([w_in, 0.5 * w_rec_np.T], axis=1)

    mu_tr, _ = compute_class_tuning(O_tr, y_tr, num_classes=num_classes)
    pref_tr = np.argmax(mu_tr, axis=1)

    # Cosine similarity matrix of static sensory connectome vs empirical tuning similarity
    fn = feat_static / (np.linalg.norm(feat_static, axis=1, keepdims=True) + 1e-8)
    K_stat = fn @ fn.T
    mn = mu_tr / (np.linalg.norm(mu_tr, axis=1, keepdims=True) + 1e-8)
    K_act = mn @ mn.T

    iu = np.triu_indices(N, k=1)
    v_stat, v_act = K_stat[iu], K_act[iu]
    mantel_r = float(np.corrcoef(v_stat, v_act)[0, 1]) if (np.std(v_stat) > 1e-8 and np.std(v_act) > 1e-8) else 0.0

    # Spectral clustering on static sensory affinity -> compare against empirical class preference
    aff = np.maximum(0.0, K_stat)
    np.fill_diagonal(aff, 1.0)
    try:
        clusters = SpectralClustering(
            n_clusters=num_classes, affinity="precomputed", random_state=11, n_init=5
        ).fit_predict(aff)
        static_ari = float(adjusted_rand_score(pref_tr, clusters))
        static_nmi = float(normalized_mutual_info_score(pref_tr, clusters))
    except Exception:
        static_ari, static_nmi = 0.0, 0.0

    # Choose stronger static readout formulation for downstream ablation, while reporting both!
    use_signed = float(np.mean(rhos_sig)) > float(np.mean(rhos_pos))
    s_static_best = s_static_signed if use_signed else s_static_pos

    # Zero-activation neuron preferred-class decoding accuracy (chance = 5% for 20 classes, top3 = 15%)
    emp_pref = np.argmax(mu_tr, axis=1)
    stat_pref = np.argmax(s_static_best, axis=1)
    stat_top3 = np.argsort(s_static_best, axis=1)[:, -3:]
    active_tr = mu_tr.sum(axis=1) > 0.05
    act_mask = active_tr if np.any(active_tr) else np.ones(N, dtype=bool)
    stat_top1_acc = float((stat_pref[act_mask] == emp_pref[act_mask]).mean() * 100.0)
    stat_top3_acc = float(
        np.mean([emp_pref[j] in stat_top3[j] for j in np.where(act_mask)[0]]) * 100.0
    )

    metrics = {
        "static_ro_spearman_pos": float(np.mean(rhos_pos)),
        "static_ro_spearman_signed": float(np.mean(rhos_sig)),
        "static_ro_top10_jaccard_pos": float(np.mean(jacc_pos)),
        "static_ro_top10_jaccard_signed": float(np.mean(jacc_sig)),
        "static_neuron_pref_top1_acc": stat_top1_acc,
        "static_neuron_pref_top3_acc": stat_top3_acc,
        "static_sensory_mantel_r": mantel_r,
        "static_sensory_cluster_ari": static_ari,
        "static_sensory_cluster_nmi": static_nmi,
    }
    return metrics, s_static_best
