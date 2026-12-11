"""Publication-grade diagnostic figures for Phase 1 (I1) Scaling & Causal Interpretability."""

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


def _extract_series(summary: Dict[str, Any], family: str, widths: List[int], key: str) -> tuple[np.ndarray, np.ndarray]:
    means, stds = [], []
    for w in widths:
        d = summary[family][str(w)][key]
        means.append(float(d["mean"]))
        stds.append(float(d["std"]))
    return np.asarray(means), np.asarray(stds)


def _extract_ablation_series(
    summary: Dict[str, Any], family: str, widths: List[int], frac_key: str, mode: str, metric: str
) -> tuple[np.ndarray, np.ndarray]:
    means, stds = [], []
    for w in widths:
        d = summary[family][str(w)]["ablation"][frac_key][mode][metric]
        means.append(float(d["mean"]))
        stds.append(float(d["std"]))
    return np.asarray(means), np.asarray(stds)


def generate_i1_figures(results: Dict[str, Any], fig_dir: Path) -> List[Path]:
    """Generate all 3 Phase 1 multi-panel figures from structured I1 JSON results."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    widths = [int(w) for w in results["widths"]]
    families = [f for f in ["PAULA", "BP_Std", "BP_Sparse"] if f in results["summary"]]
    summary = results["summary"]
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    saved: List[Path] = []

    # --- Figure 1: Accuracy, Monosemanticity, Superposition Geometry & Temporal Multiplexing ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
    ax = axes[0, 0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        m, s = _extract_series(summary, fam, widths, "test_acc")
        sp_m, _ = _extract_series(summary, fam, widths, "mean_spikes_per_neuron")
        ax.errorbar(widths, m, yerr=s, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=st["label"])
        for xi, yi, spi in zip(widths, m, sp_m):
            ax.annotate(f"{spi:.1f}sp", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=st["color"])
    ax.set_title("A. Held-Out SHD Test Accuracy & Spike Density vs. Width")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(widths)
    ax.legend(frameon=True, fontsize=8.5)

    ax = axes[0, 1]
    for fam in families:
        st = FAMILY_STYLE[fam]
        m_si, s_si = _extract_series(summary, fam, widths, "si_test_mean")
        m_ke, s_ke = _extract_series(summary, fam, widths, "effective_polysemanticity_keff")
        ax.errorbar(widths, m_si, yerr=s_si, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=f"{st['label']} (SI)")
    ax.set_title("B. Out-of-Sample Neuron Class Selectivity Index (SI_test)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Mean Selectivity Index (Higher = Monosemantic)")
    ax.set_xticks(widths)
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=True, fontsize=8.5)

    ax = axes[1, 0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        m_cos, s_cos = _extract_series(summary, fam, widths, "proto_cent_cos_mean")
        ax.errorbar(widths, m_cos, yerr=s_cos, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=st["label"])
    ax.set_title("C. Centered Class Prototype Overlap (Superposition Interference)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Mean |cos(p_c, p_c')| (Lower = Orthogonal)")
    ax.set_xticks(widths)
    ax.legend(frameon=True, fontsize=8.5)

    ax = axes[1, 1]
    for fam in families:
        st = FAMILY_STYLE[fam]
        m_tg, s_tg = _extract_series(summary, fam, widths, "temporal_probe_gain_pct")
        m_rc, s_rc = _extract_series(summary, fam, widths, "cross_split_tuning_corr")
        ax.errorbar(widths, m_tg, yerr=s_tg, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=f"{st['label']} (4Win - Rate)")
    ax.axhline(0.0, color="black", lw=0.8, ls=":")
    ax.set_title("D. Temporal-Phase Coding Gain (4-Window Probe minus Rate Probe)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Accuracy Gain from Spike Timing (%)")
    ax.set_xticks(widths)
    ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle("Phase 1 (I1): PAULA vs. Matched Backprop RSNN — Accuracy, Monosemanticity & Superposition", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = fig_dir / "fig_i1_1_accuracy_and_superposition_scaling.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(p1)

    # --- Figure 2: Causal Necessity vs Collateral Damage & Random Control ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
    ref_w = str(384 if 384 in widths else widths[-1])
    fracs = sorted(summary[families[0]][ref_w]["ablation"].keys(), key=lambda x: float(x))
    frac_vals = [float(f) * 100.0 for f in fracs]

    # Panel A: Target Drop vs Fraction at N=384 (Activity vs Static vs Random)
    ax = axes[0, 0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        tgt_m = [summary[fam][ref_w]["ablation"][f]["activity"]["target_drop_mean"]["mean"] for f in fracs]
        tgt_s = [summary[fam][ref_w]["ablation"][f]["activity"]["target_drop_mean"]["std"] for f in fracs]
        ax.errorbar(frac_vals, tgt_m, yerr=tgt_s, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=3, label=f"{fam} (Activity)")
    # Add PAULA Static and PAULA Random
    if "PAULA" in families:
        st_m = [summary["PAULA"][ref_w]["ablation"][f]["static"]["target_drop_mean"]["mean"] for f in fracs]
        rnd_m = [summary["PAULA"][ref_w]["ablation"][f]["random_control"]["target_drop_mean"]["mean"] for f in fracs]
        ax.plot(frac_vals, st_m, color="#ff7f0e", marker="D", ls="-", lw=2.0, label="PAULA (Static Connectome)")
        ax.plot(frac_vals, rnd_m, color="#7f7f7f", marker="x", ls=":", lw=1.8, label="PAULA (Random Control)")
    ax.set_title(f"A. Target Class Drop vs. Ablation Fraction (N={ref_w}, Held-Out Test)")
    ax.set_xlabel("Ablated Hidden Fraction m/N (%)")
    ax.set_ylabel("Target Class Accuracy Drop (pp)")
    ax.legend(frameon=True, fontsize=8)

    # Panel B: Collateral Drop vs Fraction at N=384
    ax = axes[0, 1]
    for fam in families:
        st = FAMILY_STYLE[fam]
        col_m = [summary[fam][ref_w]["ablation"][f]["activity"]["collateral_drop_mean"]["mean"] for f in fracs]
        col_s = [summary[fam][ref_w]["ablation"][f]["activity"]["collateral_drop_mean"]["std"] for f in fracs]
        ax.errorbar(frac_vals, col_m, yerr=col_s, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=3, label=f"{fam} (Activity)")
    if "PAULA" in families:
        st_cm = [summary["PAULA"][ref_w]["ablation"][f]["static"]["collateral_drop_mean"]["mean"] for f in fracs]
        rnd_cm = [summary["PAULA"][ref_w]["ablation"][f]["random_control"]["collateral_drop_mean"]["mean"] for f in fracs]
        ax.plot(frac_vals, st_cm, color="#ff7f0e", marker="D", ls="-", lw=2.0, label="PAULA (Static Connectome)")
        ax.plot(frac_vals, rnd_cm, color="#7f7f7f", marker="x", ls=":", lw=1.8, label="PAULA (Random Control)")
    ax.set_title(f"B. Non-Target Collateral Damage vs. Ablation Fraction (N={ref_w})")
    ax.set_xlabel("Ablated Hidden Fraction m/N (%)")
    ax.set_ylabel("Mean Non-Target Accuracy Drop (pp)")
    ax.legend(frameon=True, fontsize=8)

    # Panel C: Selectivity Ratio & Causal Excess at 10% ablation across widths
    f10 = "0.10" if "0.10" in fracs else fracs[len(fracs) // 2]
    ax = axes[1, 0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        sr_m, sr_s = _extract_ablation_series(summary, fam, widths, f10, "activity", "selectivity_ratio")
        ax.errorbar(widths, sr_m, yerr=sr_s, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=f"{fam} (Activity)")
    if "PAULA" in families:
        sr_sm, sr_ss = _extract_ablation_series(summary, "PAULA", widths, f10, "static", "selectivity_ratio")
        ax.errorbar(widths, sr_sm, yerr=sr_ss, color="#ff7f0e", marker="D", ls="-", lw=2.0, capsize=4, label="PAULA (Static)")
    ax.axhline(1.0, color="gray", ls=":", lw=1.0, label="Non-selective (1.0)")
    ax.set_title(f"C. Causal Selectivity Ratio at m/N={float(f10)*100:.0f}% vs. Width N")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Target Drop / max(0.5, Collateral Drop)")
    ax.set_xticks(widths)
    ax.legend(frameon=True, fontsize=8)

    # Panel D: Causal Excess over Random-m Control at 10% ablation across widths
    ax = axes[1, 1]
    for fam in families:
        st = FAMILY_STYLE[fam]
        ex_m, ex_s = _extract_ablation_series(summary, fam, widths, f10, "activity", "causal_excess_vs_rand")
        ax.errorbar(widths, ex_m, yerr=ex_s, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=f"{fam} (Activity - Rand)")
    if "PAULA" in families:
        ex_sm, ex_ss = _extract_ablation_series(summary, "PAULA", widths, f10, "static", "causal_excess_vs_rand")
        ax.errorbar(widths, ex_sm, yerr=ex_ss, color="#ff7f0e", marker="D", ls="-", lw=2.0, capsize=4, label="PAULA (Static - Rand)")
    ax.axhline(0.0, color="black", ls=":", lw=0.9)
    ax.set_title(f"D. Causal Excess Over Size-Matched Random Ablation (m/N={float(f10)*100:.0f}%)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Excess Target Drop vs. Random (pp)")
    ax.set_xticks(widths)
    ax.legend(frameon=True, fontsize=8)

    fig.suptitle("Phase 1 (I1): Causal Necessity, Collateral Damage & Random-Control Scaling Laws", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = fig_dir / "fig_i1_2_causal_ablation_scaling.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(p2)

    # --- Figure 3: Connectome-Only Engram Decoding & Delay Causality ---
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    ax = axes[0]
    for fam in families:
        st = FAMILY_STYLE[fam]
        m_sp, s_sp = _extract_series(summary, fam, widths, "static_ro_spearman_signed")
        ax.errorbar(widths, m_sp, yerr=s_sp, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.2, capsize=4, label=f"{fam} (Readout Spearman)")
    if "PAULA" in families:
        m_man, s_man = _extract_series(summary, "PAULA", widths, "static_sensory_mantel_r")
        ax.errorbar(widths, m_man, yerr=s_man, color="#9467bd", marker="v", ls=":", lw=2.0, capsize=4, label="PAULA (Sensory-Only Mantel r)")
    ax.set_title("A. Connectome-Only vs. Train Activity Alignment")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Rank / Similarity Correlation")
    ax.set_xticks(widths)
    ax.legend(frameon=True, fontsize=8)

    ax = axes[1]
    if "PAULA" in families:
        act_t, act_ts = _extract_ablation_series(summary, "PAULA", widths, f10, "activity", "target_drop_mean")
        stat_t, stat_ts = _extract_ablation_series(summary, "PAULA", widths, f10, "static", "target_drop_mean")
        rnd_t, rnd_ts = _extract_ablation_series(summary, "PAULA", widths, f10, "random_control", "target_drop_mean")
        x = np.arange(len(widths))
        bw = 0.25
        ax.bar(x - bw, act_t, bw, yerr=act_ts, capsize=3, label="Train-Activity Engram", color="#1f77b4")
        ax.bar(x, stat_t, bw, yerr=stat_ts, capsize=3, label="Static-Connectome Engram", color="#ff7f0e")
        ax.bar(x + bw, rnd_t, bw, yerr=rnd_ts, capsize=3, label="Random-m Control", color="#7f7f7f")
        ax.set_xticks(x)
        ax.set_xticklabels([str(w) for w in widths])
    ax.set_title(f"B. PAULA Static vs. Activity Causal Drop (m/N={float(f10)*100:.0f}%)")
    ax.set_xlabel("Hidden Width N")
    ax.set_ylabel("Target Class Accuracy Drop (pp)")
    ax.legend(frameon=True, fontsize=8)

    ax = axes[2]
    dl = results.get("delay_lesion_384_summary")
    if dl:
        labels = [
            "Engram\nSomatic\nSilence",
            "Engram\nDelay\nFlatten",
            "Random\nDelay\nFlatten",
            "Global\nDelay\nFlatten",
        ]
        tgt_vals = [
            dl["somatic_target_drop"]["mean"],
            dl["engram_delay_flatten_target_drop"]["mean"],
            dl["random_delay_flatten_target_drop"]["mean"],
            dl["global_delay_flatten_drop"]["mean"],
        ]
        tgt_errs = [
            dl["somatic_target_drop"]["std"],
            dl["engram_delay_flatten_target_drop"]["std"],
            dl["random_delay_flatten_target_drop"]["std"],
            dl["global_delay_flatten_drop"]["std"],
        ]
        col_vals = [
            dl["somatic_col_drop"]["mean"],
            dl["engram_delay_flatten_col_drop"]["mean"],
            dl["random_delay_flatten_col_drop"]["mean"],
            dl["global_delay_flatten_drop"]["mean"],
        ]
        x = np.arange(len(labels))
        bw = 0.34
        ax.bar(x - bw / 2, tgt_vals, bw, yerr=tgt_errs, capsize=3, label="Target Class Drop", color="#1f77b4")
        ax.bar(x + bw / 2, col_vals, bw, label="Collateral / Global Drop", color="#d62728", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Accuracy Drop on Held-Out Test (pp)")
        ax.legend(frameon=True, fontsize=8)
    ax.set_title(f"C. Delay Causal Specificity (N={ref_w}, 10%)")

    fig.suptitle("Phase 1 (I1): Static Connectome Engram Decoding & Conduction Delay Causality", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "fig_i1_3_connectome_and_delay_causality.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(p3)
    return saved
