"""Publication-grade scaling comparison figures for Phase 1B: PAULA vs. Matched Backprop RSNNs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FAMILY_STYLE = {
    "PAULA": {"color": "#1f77b4", "marker": "o", "ls": "-", "label": "PAULA (Local Spiking)"},
    "BP_Std": {"color": "#d62728", "marker": "s", "ls": "--", "label": "Backprop RSNN (Std)"},
    "BP_Sparse": {"color": "#2ca02c", "marker": "^", "ls": "-.", "label": "Backprop RSNN (Rate-Matched)"},
}


def _series(summary: Dict[str, Any], fam: str, widths: List[int], key: str) -> tuple[np.ndarray, np.ndarray]:
    m = [float(summary[fam][str(w)][key]["mean"]) for w in widths]
    s = [float(summary[fam][str(w)][key]["std"]) for w in widths]
    return np.asarray(m), np.asarray(s)


def _nested_series(summary: Dict[str, Any], fam: str, widths: List[int], path: List[str]) -> tuple[np.ndarray, np.ndarray]:
    m, s = [], []
    for w in widths:
        cur = summary[fam][str(w)]
        for k in path:
            cur = cur[k]
        m.append(float(cur["mean"]))
        s.append(float(cur["std"]))
    return np.asarray(m), np.asarray(s)


def generate_i1b_figures(results: Dict[str, Any], fig_dir: Path) -> List[Path]:
    """Generate comprehensive Phase 1B PAULA vs. Backprop comparison figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    widths = [int(w) for w in results["widths"]]
    families = [f for f in ["PAULA", "BP_Std", "BP_Sparse"] if f in results["summary"]]
    summary = results["summary"]
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    saved: List[Path] = []
    ref_w = str(384 if 384 in widths else widths[-1])

    # --- Figure 1: Headline 2x3 PAULA vs Backprop Scaling Laws ---
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))

    # A. Test Accuracy + Spike density labels
    ax = axes[0, 0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        m, s = _series(summary, fam, widths, "test_acc")
        sp_m, _ = _series(summary, fam, widths, "mean_spikes_per_neuron")
        ax.errorbar(widths, m, yerr=s, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=st["label"])
        for xi, yi, spi in zip(widths, m, sp_m):
            dy = 7 if fam != "BP_Sparse" else -12
            ax.annotate(f"{spi:.1f}sp", (xi, yi), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.5, color=st["color"])
    ax.set_title("A. SHD Test Accuracy & Spike Budget vs. Width")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Held-Out Test Accuracy (%)")
    ax.set_xticks(widths)
    ax.legend(fontsize=8, frameon=True)

    # B. Superposition & Monosemanticity: SI_test and Centroid Overlap
    ax = axes[0, 1]
    for fam in families:
        st = FAMILY_STYLE[fam]
        m_si, s_si = _series(summary, fam, widths, "si_test_mean")
        ax.errorbar(widths, m_si, yerr=s_si, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=st["label"])
    ax.set_title("B. Neuron Class Selectivity Index (SI_test)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Mean SI_test (1.0 = Monosemantic)")
    ax.set_xticks(widths)
    ax.set_ylim(bottom=0.0)
    ax.legend(fontsize=8, frameon=True)

    # C. Superposition Interference & Normalized Participation Ratio
    ax = axes[0, 2]
    for fam in families:
        st = FAMILY_STYLE[fam]
        m_cos, s_cos = _series(summary, fam, widths, "proto_cent_cos_mean")
        ax.errorbar(widths, m_cos, yerr=s_cos, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=f"{fam} |cos|")
    ax2 = ax.twinx()
    for fam in families:
        st = FAMILY_STYLE[fam]
        m_pr, _ = _series(summary, fam, widths, "pr_4win")
        ax2.plot(widths, m_pr, color=st["color"], marker="x", ls=":", lw=1.4, alpha=0.75)
    ax.set_title("C. Class Prototype Overlap (solid) & Dim PR (dotted)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Centered Prototype |cos|")
    ax2.set_ylabel("Participation Ratio PR (4-win)")
    ax.set_xticks(widths)
    ax.legend(fontsize=8, frameon=True, loc="upper left")

    # D. Causal Necessity Selectivity Ratio at 10% ablation (Static vs Activity)
    ax = axes[1, 0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        sr_a, srs_a = _nested_series(summary, fam, widths, ["ablation", "0.10", "activity", "selectivity_ratio"])
        sr_s, srs_s = _nested_series(summary, fam, widths, ["ablation", "0.10", "static", "selectivity_ratio"])
        ax.errorbar(widths, sr_s, yerr=srs_s, color=st["color"], marker=st["marker"], ls="-", lw=2.2, capsize=4, label=f"{fam} (Static)")
        ax.errorbar(widths, sr_a, yerr=srs_a, color=st["color"], marker="o", ls=":", lw=1.6, capsize=3, alpha=0.75, label=f"{fam} (Activity)")
    ax.axhline(1.0, color="gray", ls=":", lw=0.9)
    ax.set_title("D. Causal Ablation Selectivity Ratio (m/N=10%)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Target Drop / max(0.5, Collateral Drop)")
    ax.set_xticks(widths)
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    # E. Causal Sufficiency Excess (Balanced Acc above Random-k at k/N=20%)
    ax = axes[1, 1]
    k_key = "0.20"
    for fam in families:
        st = FAMILY_STYLE[fam]
        ex_a, exs_a = _nested_series(summary, fam, widths, ["sufficiency", k_key, "activity", "balanced_acc_excess_vs_rand"])
        ex_s, exs_s = _nested_series(summary, fam, widths, ["sufficiency", k_key, "static", "balanced_acc_excess_vs_rand"])
        ax.errorbar(widths, ex_a, yerr=exs_a, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=f"{fam} (Activity)")
        ax.errorbar(widths, ex_s, yerr=exs_s, color=st["color"], marker="D", ls=":", lw=1.6, capsize=3, alpha=0.75, label=f"{fam} (Static)")
    ax.axhline(0.0, color="black", ls=":", lw=0.9)
    ax.set_title(f"E. Causal Sufficiency Excess vs. Random Keep (k/N={float(k_key)*100:.0f}%)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Balanced Acc Excess vs. Random-k (pp)")
    ax.set_xticks(widths)
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    # F. Real-Time Causal Steering Excess vs Norm-Matched Random (gain=2.0x I_std, m/N=10%)
    ax = axes[1, 2]
    g_key = "2.00"
    for fam in families:
        st = FAMILY_STYLE[fam]
        st_ex, st_exs = _nested_series(summary, fam, widths, ["steering", g_key, "static", "steering_excess_vs_rand"])
        act_ex, act_exs = _nested_series(summary, fam, widths, ["steering", g_key, "activity", "steering_excess_vs_rand"])
        ax.errorbar(widths, st_ex, yerr=st_exs, color=st["color"], marker=st["marker"], ls="-", lw=2.2, capsize=4, label=f"{fam} (Static)")
        ax.errorbar(widths, act_ex, yerr=act_exs, color=st["color"], marker="o", ls=":", lw=1.6, capsize=3, alpha=0.75, label=f"{fam} (Activity)")
    ax.axhline(0.0, color="black", ls=":", lw=0.9)
    ax.set_title("F. Real-Time Steering Flip Excess vs. Random (gain=2.0)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Target Flip Rate Excess vs. Random (pp)")
    ax.set_xticks(widths)
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    fig.suptitle("Phase 1B (I1): PAULA vs. Matched Backprop RSNN — Scaling Laws of Interpretability & Causality", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = fig_dir / "fig_i1_paula_vs_backprop_scaling.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(p1)

    # --- Figure 2: Necessity & Sufficiency Curves at N=384 ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    nec_fracs = sorted(summary[families[0]][ref_w]["ablation"].keys(), key=float)
    nec_x = [float(f) * 100.0 for f in nec_fracs]
    suf_fracs = sorted(summary[families[0]][ref_w]["sufficiency"].keys(), key=float)
    suf_x = [float(f) * 100.0 for f in suf_fracs]

    ax = axes[0, 0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        y_s = [summary[fam][ref_w]["ablation"][f]["static"]["target_drop_mean"]["mean"] for f in nec_fracs]
        y_a = [summary[fam][ref_w]["ablation"][f]["activity"]["target_drop_mean"]["mean"] for f in nec_fracs]
        y_r = [summary[fam][ref_w]["ablation"][f]["random_control"]["target_drop_mean"]["mean"] for f in nec_fracs]
        ax.plot(nec_x, y_s, color=st["color"], marker=st["marker"], ls="-", lw=2.2, label=f"{fam} Static")
        ax.plot(nec_x, y_a, color=st["color"], marker="o", ls="--", lw=1.6, alpha=0.8, label=f"{fam} Activity")
        ax.plot(nec_x, y_r, color=st["color"], ls=":", lw=1.2, alpha=0.6)
    ax.set_title(f"A. Necessity: Target Class Drop (N={ref_w}, dotted=Random)")
    ax.set_xlabel("Ablated Fraction m/N (%)")
    ax.set_ylabel("Target Class Accuracy Drop (pp)")
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    ax = axes[0, 1]
    for fam in families:
        st = FAMILY_STYLE[fam]
        y_sc = [summary[fam][ref_w]["ablation"][f]["static"]["collateral_drop_mean"]["mean"] for f in nec_fracs]
        y_ac = [summary[fam][ref_w]["ablation"][f]["activity"]["collateral_drop_mean"]["mean"] for f in nec_fracs]
        ax.plot(nec_x, y_sc, color=st["color"], marker=st["marker"], ls="-", lw=2.2, label=f"{fam} Static")
        ax.plot(nec_x, y_ac, color=st["color"], marker="o", ls="--", lw=1.6, alpha=0.8, label=f"{fam} Activity")
    ax.set_title(f"B. Necessity: Collateral Non-Target Drop (N={ref_w})")
    ax.set_xlabel("Ablated Fraction m/N (%)")
    ax.set_ylabel("Collateral Accuracy Drop (pp)")
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    ax = axes[1, 0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        y_a = [summary[fam][ref_w]["sufficiency"][f]["activity"]["target_balanced_acc"]["mean"] for f in suf_fracs]
        y_s = [summary[fam][ref_w]["sufficiency"][f]["static"]["target_balanced_acc"]["mean"] for f in suf_fracs]
        y_r = [summary[fam][ref_w]["sufficiency"][f]["random_control"]["target_balanced_acc"]["mean"] for f in suf_fracs]
        ax.plot(suf_x, y_a, color=st["color"], marker=st["marker"], ls="-", lw=2.2, label=f"{fam} Activity")
        ax.plot(suf_x, y_s, color=st["color"], marker="D", ls="--", lw=1.6, alpha=0.8, label=f"{fam} Static")
        ax.plot(suf_x, y_r, color=st["color"], ls=":", lw=1.2, alpha=0.6)
    ax.axhline(50.0, color="black", ls=":", lw=0.9, label="Chance / Collapse (50%)")
    ax.set_title(f"C. Sufficiency: OvR Balanced Acc Keeping Top-k Only (N={ref_w})")
    ax.set_xlabel("Kept Fraction k/N (%)")
    ax.set_ylabel("Target Balanced Accuracy (%)")
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    ax = axes[1, 1]
    for fam in families:
        st = FAMILY_STYLE[fam]
        y_a = [summary[fam][ref_w]["sufficiency"][f]["activity"]["target_f1"]["mean"] for f in suf_fracs]
        y_s = [summary[fam][ref_w]["sufficiency"][f]["static"]["target_f1"]["mean"] for f in suf_fracs]
        y_r = [summary[fam][ref_w]["sufficiency"][f]["random_control"]["target_f1"]["mean"] for f in suf_fracs]
        ax.plot(suf_x, y_a, color=st["color"], marker=st["marker"], ls="-", lw=2.2, label=f"{fam} Activity")
        ax.plot(suf_x, y_s, color=st["color"], marker="D", ls="--", lw=1.6, alpha=0.8, label=f"{fam} Static")
        ax.plot(suf_x, y_r, color=st["color"], ls=":", lw=1.2, alpha=0.6)
    ax.set_title(f"D. Sufficiency: Target F1 Keeping Top-k Only (N={ref_w})")
    ax.set_xlabel("Kept Fraction k/N (%)")
    ax.set_ylabel("Target Class F1 (%)")
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    fig.suptitle("Phase 1B (I1): Causal Necessity & Anti-Collapse Sufficiency Curves (Held-Out SHD Test)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = fig_dir / "fig_i1_necessity_sufficiency_curves.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(p2)

    # --- Figure 3: Real-Time Causal Steering & Static Connectome Decodability ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    gains = sorted(summary[families[0]][ref_w]["steering"].keys(), key=float)
    gx = [float(g) for g in gains]

    ax = axes[0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        y_st = [summary[fam][ref_w]["steering"][g]["static"]["target_flip_rate"]["mean"] for g in gains]
        y_ac = [summary[fam][ref_w]["steering"][g]["activity"]["target_flip_rate"]["mean"] for g in gains]
        y_rn = [summary[fam][ref_w]["steering"][g]["random_control"]["target_flip_rate"]["mean"] for g in gains]
        ax.plot(gx, y_st, color=st["color"], marker=st["marker"], ls="-", lw=2.2, label=f"{fam} Static")
        ax.plot(gx, y_ac, color=st["color"], marker="o", ls="--", lw=1.6, alpha=0.8, label=f"{fam} Activity")
        ax.plot(gx, y_rn, color=st["color"], ls=":", lw=1.3, alpha=0.6)
    ax.set_title(f"A. Steering Target Flip Rate (N={ref_w}, dotted=Random)")
    ax.set_xlabel("Normalized Current Gain (x I_std)")
    ax.set_ylabel("Counterfactual Flip to Target (%)")
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    ax = axes[1]
    for fam in families:
        st = FAMILY_STYLE[fam]
        p_st = [summary[fam][ref_w]["steering"][g]["static"]["steering_precision"]["mean"] for g in gains]
        p_ac = [summary[fam][ref_w]["steering"][g]["activity"]["steering_precision"]["mean"] for g in gains]
        p_rn = [summary[fam][ref_w]["steering"][g]["random_control"]["steering_precision"]["mean"] for g in gains]
        ax.plot(gx, p_st, color=st["color"], marker=st["marker"], ls="-", lw=2.2, label=f"{fam} Static")
        ax.plot(gx, p_ac, color=st["color"], marker="o", ls="--", lw=1.6, alpha=0.8, label=f"{fam} Activity")
        ax.plot(gx, p_rn, color=st["color"], ls=":", lw=1.3, alpha=0.6)
    ax.axhline(5.26, color="gray", ls=":", lw=0.9, label="Random 1/19 (5.3%)")
    ax.set_title(f"B. Steering Precision (Target Flips / All Flips, N={ref_w})")
    ax.set_xlabel("Normalized Current Gain (x I_std)")
    ax.set_ylabel("Steering Precision (%)")
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    ax = axes[2]
    for fam in families:
        st = FAMILY_STYLE[fam]
        t1, t1s = _series(summary, fam, widths, "static_neuron_pref_top1_acc")
        sp_r, sp_rs = _series(summary, fam, widths, "static_ro_spearman_signed")
        ax.errorbar(widths, t1, yerr=t1s, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=f"{fam} Top-1")
    ax.axhline(5.0, color="gray", ls=":", lw=0.9, label="Chance (5%)")
    ax.set_title("C. Zero-Data Static Neuron Class Decoding")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Static Pref Top-1 Accuracy (%)")
    ax.set_xticks(widths)
    ax.legend(fontsize=8, frameon=True)

    fig.suptitle("Phase 1B (I1): Real-Time Steering Selectivity & Zero-Data Static Connectome Decoding", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "fig_i1_steering_and_connectome.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(p3)
    return saved
