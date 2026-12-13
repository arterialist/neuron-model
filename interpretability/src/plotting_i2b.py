"""Publication-grade figure generator for Phase 2B (`I2B`): Live PAULA ARC-AGI-3 Neurophysiology & Causal Surgery."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 200,
})

C_INT = "#1B6CA8"
C_REF = "#2A9D8F"
C_NOCF = "#E76F51"
C_SHLD = "#8E44AD"
C_RAND = "#6E6E6E"


def _g(d: Dict[str, Any], *keys: str) -> float:
    cur: Any = d
    for k in keys:
        cur = cur[k]
    return np.nan if cur is None else float(cur)


def generate_i2b_figures(results: Dict[str, Any], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summ = results["summary"]
    figs: List[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: Live Spike Decoding & Closed-Loop Causal Steering ("Silicon Lab Rat")
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), constrained_layout=True)
    fig.suptitle(
        "Phase 2B (I2B): Live Pure-PAULA ARC-AGI-3 (N=3,792) — Pre-Motor Spike Decoding & Closed-Loop Causal Steering",
        fontsize=11.3, fontweight="bold",
    )

    # Panel A: Real-Time Internal-State Decoding (Pre-Motor Action + Action-Switch + CA1 Novelty)
    ax = axes[0, 0]
    labels = ["Pre-Motor\nBalAcc", "Action-Switch\nOnly Acc", "Lag-1\nPersist Bal", "Shuffled\nNull Bal", "CA1 Novelty\nAUROC×100", "CA1 Shuf\nNull×100"]
    int_d = summ["Intact_v12"]["decoding"]
    ref_d = summ["Reflex_Clock_v12"]["decoding"]
    v_int = [
        _g(int_d, "pre_motor_action", "bal_acc", "mean"),
        _g(int_d, "pre_motor_action", "switch_only_acc", "mean"),
        _g(int_d, "pre_motor_action", "lag1_persistence_bal_acc", "mean"),
        _g(int_d, "pre_motor_action", "shuffled_bal_acc", "mean"),
        _g(int_d, "ca1_novelty", "auroc", "mean") * 100.0,
        _g(int_d, "ca1_novelty", "shuffled_auroc", "mean") * 100.0,
    ]
    v_ref = [
        _g(ref_d, "pre_motor_action", "bal_acc", "mean"),
        _g(ref_d, "pre_motor_action", "switch_only_acc", "mean"),
        _g(ref_d, "pre_motor_action", "lag1_persistence_bal_acc", "mean"),
        _g(ref_d, "pre_motor_action", "shuffled_bal_acc", "mean"),
        _g(ref_d, "ca1_novelty", "auroc", "mean") * 100.0,
        _g(ref_d, "ca1_novelty", "shuffled_auroc", "mean") * 100.0,
    ]
    x = np.arange(len(labels))
    bw = 0.36
    ax.bar(x - bw / 2, v_int, bw, color=C_INT, label="Intact_v12 (Deliberative)")
    ax.bar(x + bw / 2, v_ref, bw, color=C_REF, label="Reflex_Clock_v12")
    ax.set_title("A. Real-Time Raw-Spike Decoding (Chronological Split)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel B: Live 1-Neuron Colliculus Steering (0.026% of brain!)
    ax = axes[0, 1]
    gains = ["0.5", "1.0", "2.0", "4.0"]
    gv = [float(g) for g in gains]
    cs_int = summ["Intact_v12"]["steering"]["colliculus_1neuron_pulse"]
    cs_ref = summ["Reflex_Clock_v12"]["steering"]["colliculus_1neuron_pulse"]
    ax.plot(gv, [_g(cs_int, g, "pixel_hijack", "trial_weighted_mean") for g in gains], marker="o", lw=2.2, color=C_INT, label="Intact: Pixel Hijack (1/3792)")
    ax.plot(gv, [_g(cs_int, g, "ppc_reorient", "trial_weighted_mean") for g in gains], marker="s", lw=1.9, ls="--", color="#3A86FF", label="Intact: PPC Reorient")
    ax.plot(gv, [_g(cs_int, g, "action_flip", "trial_weighted_mean") for g in gains], marker="^", lw=1.9, color=C_NOCF, label="Intact: Motor Action Flip")
    ax.plot(gv, [_g(cs_ref, g, "action_flip", "trial_weighted_mean") for g in gains], marker="d", lw=1.9, ls="--", color=C_REF, label="Reflex: Motor Action Flip")
    ax.plot(gv, [_g(cs_int, g, "rnd_pixel_hijack", "trial_weighted_mean") for g in gains], marker="x", lw=1.3, ls=":", color=C_RAND, label="Norm-Matched 1-Neuron Ctrl")
    ax.set_title("B. Single-Neuron Colliculus Steering (0.026% of Brain)")
    ax.set_xlabel("Injected Pulse Amplitude δ")
    ax.set_ylabel("Causal Effect Rate (%)")
    ax.set_ylim(-4, 114)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel C: Live Push-Pull PPC_DIR Steering (16 neurons = 0.42% of brain)
    ax = axes[1, 0]
    ps_int = summ["Intact_v12"]["steering"]["ppc_dir_pulse"]
    ps_ref = summ["Reflex_Clock_v12"]["steering"]["ppc_dir_pulse"]
    ax.plot(gv, [_g(ps_int, g, "tgt_flip", "trial_weighted_mean") for g in gains], marker="o", lw=2.2, color=C_INT, label="Intact: Target Action Flip")
    ax.plot(gv, [_g(ps_ref, g, "tgt_flip", "trial_weighted_mean") for g in gains], marker="s", lw=2.2, color=C_REF, label="Reflex: Target Action Flip")
    ax.plot(gv, [_g(ps_int, g, "rev_match", "trial_weighted_mean") for g in gains], marker="^", lw=1.7, ls="--", color=C_SHLD, label="Post-Pulse Quiescence (%)")
    ax.plot(gv, [_g(ps_int, g, "rnd_tgt_flip", "trial_weighted_mean") for g in gains], marker="x", lw=1.3, ls=":", color=C_RAND, label="Norm-Matched 16-N Hippo Ctrl")
    ax.set_title("C. Push-Pull PPC_Dir Steering (0.42% of Brain)")
    ax.set_xlabel("Injected Pulse Amplitude δ")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-4, 108)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="center right")

    # Panel D: Norm-Preserving Surgical W_jac Permutation & Exact Restoration
    ax = axes[1, 1]
    wj_int = summ["Intact_v12"]["steering"]["wjac_surgical_swap"]
    wj_ref = summ["Reflex_Clock_v12"]["steering"]["wjac_surgical_swap"]
    w_labels = ["Target\nAction Flip", "Any\nAction Flip", "Colliculus\nUnchanged", "Exact\nRestore", "Norm-Match\nRnd Edit Flip"]
    w_keys = ["swap_target_flip", "swap_any_flip", "swap_coll_unchanged", "restore_exact_match", "rnd_norm_matched_flip"]
    wi = [_g(wj_int, k, "trial_weighted_mean") for k in w_keys]
    wr = [_g(wj_ref, k, "trial_weighted_mean") for k in w_keys]
    xw = np.arange(len(w_labels))
    ax.bar(xw - bw / 2, wi, bw, color=C_INT, label="Intact_v12")
    ax.bar(xw + bw / 2, wr, bw, color=C_REF, label="Reflex_Clock_v12")
    ax.set_title("D. Online-Learned W_jac Surgical Permutation & Restore")
    ax.set_ylabel("Trial Rate (%)")
    ax.set_xticks(xw)
    ax.set_xticklabels(w_labels, fontsize=8.0)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    p1 = out_dir / "fig_i2b_arc_decoding_and_steering.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    figs.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: Mechanistic Diagnosis of v12 Deliberation Clock-Dilution
    # ------------------------------------------------------------------
    cond_order = ["Intact_v12", "No_Counterfactual_v12", "Clock_Shielded_v12", "Reflex_Clock_v12"]
    cond_labels = ["Intact\nv12", "No-CF\nv12", "Clock-\nShielded", "Reflex\nClock"]
    colors = [C_INT, C_NOCF, C_SHLD, C_REF]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8), constrained_layout=True)
    fig.suptitle(
        "Phase 2B (I2B): Mechanistic Neurophysiology Diagnosis — How v12 Deliberation Perturbs M_vector, SFA, & CA1/IT Dynamics",
        fontsize=11.0, fontweight="bold",
    )
    xc = np.arange(len(cond_order))

    # Panel A: Neuromodulatory M_vector Arriving at Decision Ticks
    ax = axes[0, 0]
    mc = [_g(summ[c], "physiology", "m_vector_at_colliculus_mean", "mean") for c in cond_order]
    mm = [_g(summ[c], "physiology", "m_vector_at_motor_mean", "mean") for c in cond_order]
    ax.bar(xc - 0.18, mc, 0.35, color=C_INT, label="|M_vector| at Colliculus (I_coll)")
    ax.bar(xc + 0.18, mm, 0.35, color=C_REF, label="|M_vector| at Motor (I_mot)")
    ax.set_title("A. Clock-Dilution of Neuromodulatory M_vector")
    ax.set_ylabel("Mean |M_vector| at Decision Tick")
    ax.set_xticks(xc)
    ax.set_xticklabels(cond_labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0)

    # Panel B: Anti-Revisit SFA Arriving at Colliculus & Motor
    ax = axes[0, 1]
    sc = [_g(summ[c], "physiology", "sfa_at_colliculus_mean", "mean") * 1000.0 for c in cond_order]
    sm = [_g(summ[c], "physiology", "sfa_at_motor_mean", "mean") * 1000.0 for c in cond_order]
    ax.bar(xc - 0.18, sc, 0.35, color=C_SHLD, label="Colliculus a_sfa (×1e-3)")
    ax.bar(xc + 0.18, sm, 0.35, color=C_NOCF, label="Motor a_sfa (×1e-3)")
    ax.set_title("B. Clock-Dilution of Anti-Revisit Adaptation (a_sfa)")
    ax.set_ylabel("Mean a_sfa (×10⁻³)")
    ax.set_xticks(xc)
    ax.set_xticklabels(cond_labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0)

    # Panel C: Phantom Covert Spikes Fired During Deliberation Ticks
    ax = axes[1, 0]
    dca1 = [_g(summ[c], "physiology", "delib_ca1_spikes_per_action", "mean") for c in cond_order]
    dlcne = [_g(summ[c], "physiology", "delib_lcne_spikes_per_action", "mean") for c in cond_order]
    dit = [_g(summ[c], "physiology", "delib_it_spikes_per_action", "mean") for c in cond_order]
    ax.bar(xc - 0.25, dca1, 0.24, color=C_INT, label="Covert CA1_nov Spikes/Act")
    ax.bar(xc, dlcne, 0.24, color=C_NOCF, label="Covert LC-NE Spikes/Act")
    ax.bar(xc + 0.25, dit, 0.24, color=C_REF, label="Covert IT_obj Spikes/Act")
    ax.set_title("C. Phantom Spikes Fired Inside Deliberation Loops")
    ax.set_ylabel("Spikes / Action During Delib")
    ax.set_xticks(xc)
    ax.set_xticklabels(cond_labels)
    ax.set_ylim(0, 56)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper center")

    # Panel D: Behavioral Exploration & Novelty Outcomes Across Conditions
    ax = axes[1, 1]
    uf = [_g(summ[c], "unique_frames", "mean") for c in cond_order]
    uf_sd = [_g(summ[c], "unique_frames", "std") / np.sqrt(max(1, summ[c]["n_episodes"])) for c in cond_order]
    lv = [_g(summ[c], "levels_completed", "mean") for c in cond_order]
    ca1_auc = [_g(summ[c], "decoding", "ca1_novelty", "auroc", "mean") for c in cond_order]

    ax.bar(xc, uf, 0.45, yerr=uf_sd, color=colors, alpha=0.85, label="Unique Frames (Mean ± SEM)")
    ax.set_title("D. Exploration, CA1 Novelty AUROC & Levels (6 Dev Games)")
    ax.set_ylabel("Mean Unique Frames Explored")
    ax.set_xticks(xc)
    ax.set_xticklabels(cond_labels)
    ax.set_ylim(0, 82)
    ax.grid(axis="y", alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(xc, ca1_auc, marker="o", lw=2.0, color="black", label="CA1 Novelty AUROC")
    ax2.set_ylabel("CA1 Novelty AUROC")
    ax2.set_ylim(0.5, 1.0)
    for i, (u, s_u, l) in enumerate(zip(uf, uf_sd, lv)):
        ax.text(i, u + s_u + 1.8, f"L={l:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc="upper left")

    p2 = out_dir / "fig_i2b_v12_deliberation_diagnosis.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    figs.append(p2)
    return figs
