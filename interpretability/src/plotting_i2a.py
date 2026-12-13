"""Publication-grade figure generator for Phase 2A (`I2A`): Unified Cross-Domain PAULAConnectome Surgery & Steering."""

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

C_PAULA = "#1B6CA8"
C_BP = "#D95F02"
C_STC = "#2A9D8F"
C_RAND = "#6E6E6E"


def _arr(summary: Dict[str, Any], fam: str, widths: List[int], path: List[str]) -> tuple[np.ndarray, np.ndarray]:
    ms, sds = [], []
    for w in widths:
        cur = summary[fam][str(w)]
        for k in path:
            cur = cur[k]
        ms.append(np.nan if cur["mean"] is None else float(cur["mean"]))
        sds.append(0.0 if cur["std"] is None else float(cur["std"]))
    return np.array(ms, dtype=float), np.array(sds, dtype=float)


def generate_i2a_figures(results: Dict[str, Any], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    widths = [int(w) for w in results["widths"]]
    summ = results["summary"]
    w_max = str(max(widths))
    figs: List[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: Zero-Data Static Memory Inventory & Surgical Amnesia
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4), constrained_layout=True)
    fig.suptitle(
        "Phase 2A (I2A): Cross-Domain Connectome (SHD → N-MNIST) — Static Memory Decoding & Surgical Amnesia",
        fontsize=10.8, fontweight="bold",
    )

    # Panel A: Zero-Data Static Domain Decoding AUROC vs Width
    ax = axes[0, 0]
    m_stc, s_stc = _arr(summ, "PAULA_Unified_CL", widths, ["inventory", "static_stc_dom_auroc"])
    m_pro, s_pro = _arr(summ, "PAULA_Unified_CL", widths, ["inventory", "static_ro_dom_auroc"])
    m_bro, s_bro = _arr(summ, "BP_Joint_Sparse", widths, ["inventory", "static_ro_dom_auroc"])
    m_bsn, s_bsn = _arr(summ, "BP_Joint_Sparse", widths, ["inventory", "static_sens_dom_auroc"])
    m_null, _ = _arr(summ, "PAULA_Unified_CL", widths, ["inventory", "shuffled_dom_auroc_null"])

    ax.errorbar(widths, m_stc, yerr=s_stc, marker="o", lw=2.2, color=C_STC, label="PAULA Static STC Tags (u_i_plast)")
    ax.errorbar(widths, m_pro, yerr=s_pro, marker="s", lw=2.0, color=C_PAULA, label="PAULA Static Readout (W_ro)")
    ax.errorbar(widths, m_bro, yerr=s_bro, marker="^", lw=1.9, ls="--", color=C_BP, label="BP_Joint Static Readout (W_ro)")
    ax.errorbar(widths, m_bsn, yerr=s_bsn, marker="v", lw=1.5, ls=":", color="#E76F51", label="BP_Joint Static Sensory (W_in)")
    ax.axhline(float(np.mean(m_null)), color=C_RAND, ls=":", lw=1.2, label="Shuffled-Weight Null (0.50)")
    ax.set_title("A. Zero-Data Modality Decoding (Audio vs Visual)")
    ax.set_xlabel("Hidden Sheet Width N")
    ax.set_ylabel("Held-Out Domain AUROC")
    ax.set_xticks(widths)
    ax.set_ylim(0.45, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right")

    # Panel B: Static Engram Disjointness (Within vs Cross-Domain Jaccard@10%)
    ax = axes[0, 1]
    x = np.arange(len(widths))
    bw = 0.19
    pw, pw_s = _arr(summ, "PAULA_Unified_CL", widths, ["inventory", "static_engram_jaccard_within_domain"])
    pc, pc_s = _arr(summ, "PAULA_Unified_CL", widths, ["inventory", "static_engram_jaccard_cross_domain"])
    bw_m, bw_s = _arr(summ, "BP_Joint_Sparse", widths, ["inventory", "static_engram_jaccard_within_domain"])
    bc_m, bc_s = _arr(summ, "BP_Joint_Sparse", widths, ["inventory", "static_engram_jaccard_cross_domain"])
    ax.bar(x - 1.5 * bw, pw, bw, yerr=pw_s, color=C_PAULA, alpha=0.85, label="PAULA Within-Domain")
    ax.bar(x - 0.5 * bw, pc, bw, yerr=pc_s, color=C_STC, alpha=0.9, label="PAULA Cross-Domain")
    ax.bar(x + 0.5 * bw, bw_m, bw, yerr=bw_s, color=C_BP, alpha=0.85, label="BP_Joint Within-Domain")
    ax.bar(x + 1.5 * bw, bc_m, bw, yerr=bc_s, color="#F4A261", alpha=0.9, label="BP_Joint Cross-Domain")
    ax.set_title("B. Static Engram Overlap (Top-10% Jaccard)")
    ax.set_xlabel("Hidden Sheet Width N")
    ax.set_ylabel("Pairwise Jaccard Overlap")
    ax.set_xticks(x)
    ax.set_xticklabels([str(w) for w in widths])
    ax.set_ylim(0, 0.46)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", ncol=2)

    # Panel C: Domain-Level Hemisphere Surgical Amnesia Curve (at largest N)
    ax = axes[1, 0]
    dfracs = sorted(summ["PAULA_Unified_CL"][w_max]["domain_surgery"].keys(), key=float)
    df_pct = [float(f) * 100.0 for f in dfracs]
    p_dt = [summ["PAULA_Unified_CL"][w_max]["domain_surgery"][f]["modes"]["static_stc"]["mean_target_drop"]["mean"] for f in dfracs]
    p_dc = [summ["PAULA_Unified_CL"][w_max]["domain_surgery"][f]["modes"]["static_stc"]["mean_other_domain_col_drop"]["mean"] for f in dfracs]
    p_ro_dt = [summ["PAULA_Unified_CL"][w_max]["domain_surgery"][f]["modes"]["static_ro"]["mean_target_drop"]["mean"] for f in dfracs]
    p_ro_dc = [summ["PAULA_Unified_CL"][w_max]["domain_surgery"][f]["modes"]["static_ro"]["mean_other_domain_col_drop"]["mean"] for f in dfracs]
    b_dt = [summ["BP_Joint_Sparse"][w_max]["domain_surgery"][f]["modes"]["static_ro"]["mean_target_drop"]["mean"] for f in dfracs]
    b_dc = [summ["BP_Joint_Sparse"][w_max]["domain_surgery"][f]["modes"]["static_ro"]["mean_other_domain_col_drop"]["mean"] for f in dfracs]
    r_dm = [summ["PAULA_Unified_CL"][w_max]["domain_surgery"][f]["random_control"]["mean"] for f in dfracs]

    ax.plot(df_pct, p_dt, marker="o", lw=2.0, color=C_STC, label="PAULA STC-Tag Target Drop")
    ax.plot(df_pct, p_ro_dt, marker="s", lw=2.2, color=C_PAULA, label="PAULA W_ro Target Drop")
    ax.plot(df_pct, p_ro_dc, marker="s", lw=1.6, ls="--", color=C_PAULA, alpha=0.75, label="PAULA W_ro Other-Domain Col")
    ax.plot(df_pct, b_dt, marker="^", lw=2.0, color=C_BP, label="BP_Joint W_ro Target Drop")
    ax.plot(df_pct, b_dc, marker="^", lw=1.6, ls="--", color=C_BP, alpha=0.75, label="BP_Joint W_ro Other-Domain Col")
    ax.plot(df_pct, r_dm, marker="x", lw=1.3, ls=":", color=C_RAND, label="Random Ablation Control")
    ax.set_title(f"C. Hemisphere Surgical Amnesia (N={w_max}, Shared Hidden Sheet)")
    ax.set_xlabel("Ablated Shared Hidden Neurons (%)")
    ax.set_ylabel("Accuracy Drop (pp)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel D: Single-Task Surgical Erasure (10 Tasks: Target vs Same-Domain vs Cross-Domain Collateral at 15% ablation)
    ax = axes[1, 1]
    fk = "0.15"
    p_tgt, p_tgts = _arr(summ, "PAULA_Unified_CL", widths, ["task_surgery", fk, "target_task_drop"])
    p_same, p_sames = _arr(summ, "PAULA_Unified_CL", widths, ["task_surgery", fk, "same_domain_col_drop"])
    p_cross, p_crosss = _arr(summ, "PAULA_Unified_CL", widths, ["task_surgery", fk, "cross_domain_col_drop"])
    b_tgt, b_tgts = _arr(summ, "BP_Joint_Sparse", widths, ["task_surgery", fk, "target_task_drop"])
    b_same, b_sames = _arr(summ, "BP_Joint_Sparse", widths, ["task_surgery", fk, "same_domain_col_drop"])
    b_cross, b_crosss = _arr(summ, "BP_Joint_Sparse", widths, ["task_surgery", fk, "cross_domain_col_drop"])

    ax.errorbar(widths, p_tgt, yerr=p_tgts, marker="o", lw=2.2, color=C_PAULA, label="PAULA Target Task Drop")
    ax.errorbar(widths, p_same, yerr=p_sames, marker="s", lw=1.7, ls="--", color=C_STC, label="PAULA Same-Domain Col (4 tasks)")
    ax.errorbar(widths, p_cross, yerr=p_crosss, marker="d", lw=1.5, ls=":", color="#457B9D", label="PAULA Cross-Domain Col (5 tasks)")
    ax.errorbar(widths, b_tgt, yerr=b_tgts, marker="^", lw=2.0, color=C_BP, label="BP_Joint Target Task Drop")
    ax.errorbar(widths, b_same, yerr=b_sames, marker="v", lw=1.6, ls="--", color="#E76F51", label="BP_Joint Same-Domain Col")
    ax.errorbar(widths, b_cross, yerr=b_crosss, marker="x", lw=1.4, ls=":", color="#F4A261", label="BP_Joint Cross-Domain Col")
    ax.axhline(0.0, color="black", lw=0.7, alpha=0.4)
    ax.set_title("D. Single-Task Surgical Erasure (Top-15% Static Engram)")
    ax.set_xlabel("Hidden Sheet Width N")
    ax.set_ylabel("Accuracy Drop (pp)")
    ax.set_xticks(widths)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="best")

    p1 = out_dir / "fig_i2a_memory_inventory_and_amnesia.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    figs.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: Live Mid-Stream Steering, Cross-Domain Hijacking & Recovery
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    fig.suptitle(
        "Phase 2A (I2A): Live Mid-Stream Behavioral Steering (t ∈ [T/4, 3T/4)), Cross-Domain Hijacking & State Recovery",
        fontsize=11.0, fontweight="bold",
    )

    gains_k = sorted(summ["PAULA_Unified_CL"][w_max]["steering"]["curve"].keys(), key=float)
    g_vals = [float(g) for g in gains_k]

    # Panel A: Dose-Response Flip Rate (Within-Domain & Cross-Domain Hijack at N_max)
    ax = axes[0]
    pw_fl = [summ["PAULA_Unified_CL"][w_max]["steering"]["curve"][g]["static"]["within_domain_flip"]["mean"] for g in gains_k]
    pc_fl = [summ["PAULA_Unified_CL"][w_max]["steering"]["curve"][g]["static"]["cross_domain_hijack_flip"]["mean"] for g in gains_k]
    bw_fl = [summ["BP_Joint_Sparse"][w_max]["steering"]["curve"][g]["static"]["within_domain_flip"]["mean"] for g in gains_k]
    bc_fl = [summ["BP_Joint_Sparse"][w_max]["steering"]["curve"][g]["static"]["cross_domain_hijack_flip"]["mean"] for g in gains_k]
    pr_fl = [summ["PAULA_Unified_CL"][w_max]["steering"]["curve"][g]["random_control"]["overall_target_flip"]["mean"] for g in gains_k]

    ax.plot(g_vals, pw_fl, marker="o", lw=2.2, color=C_PAULA, label="PAULA Within-Domain Flip")
    ax.plot(g_vals, pc_fl, marker="s", lw=2.0, ls="--", color=C_STC, label="PAULA Cross-Domain Hijack")
    ax.plot(g_vals, bw_fl, marker="^", lw=2.0, color=C_BP, label="BP_Joint Within-Domain Flip")
    ax.plot(g_vals, bc_fl, marker="v", lw=1.8, ls="--", color="#F4A261", label="BP_Joint Cross-Domain Hijack")
    ax.plot(g_vals, pr_fl, marker="x", lw=1.3, ls=":", color=C_RAND, label="Random Current Control")
    ax.set_title(f"A. Mid-Stream Dose-Response (N={w_max})")
    ax.set_xlabel("Injected Current Gain (× I_std)")
    ax.set_ylabel("Target Flip Rate (%)")
    ax.set_ylim(-3, 96)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="center right")

    # Panel B: Steering Precision vs Width (at gain=6.0 sigma)
    ax = axes[1]
    gk_ref = "6.00" if "6.00" in gains_k else gains_k[-2]
    pp, pp_s = _arr(summ, "PAULA_Unified_CL", widths, ["steering", "curve", gk_ref, "static", "steering_precision"])
    bp, bp_s = _arr(summ, "BP_Joint_Sparse", widths, ["steering", "curve", gk_ref, "static", "steering_precision"])
    pr, pr_s = _arr(summ, "PAULA_Unified_CL", widths, ["steering", "curve", gk_ref, "random_control", "steering_precision"])
    ax.errorbar(widths, pp, yerr=pp_s, marker="o", lw=2.2, color=C_PAULA, label="PAULA Static Steering")
    ax.errorbar(widths, bp, yerr=bp_s, marker="^", lw=2.0, color=C_BP, label="BP_Joint Static Steering")
    ax.errorbar(widths, pr, yerr=pr_s, marker="x", lw=1.4, ls=":", color=C_RAND, label="Norm-Matched Random")
    ax.set_title(f"B. Mid-Stream Steering Precision ({float(gk_ref):.0f}σ)")
    ax.set_xlabel("Hidden Sheet Width N")
    ax.set_ylabel("Precision: Target / Any Flip (%)")
    ax.set_xticks(widths)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="best")

    # Panel C: Spike Efficiency & Post-Pulse Recovery vs Width
    ax = axes[2]
    pe, pe_s = _arr(summ, "PAULA_Unified_CL", widths, ["steering", "curve", gk_ref, "static", "flip_per_extra_spike"])
    be, be_s = _arr(summ, "BP_Joint_Sparse", widths, ["steering", "curve", gk_ref, "static", "flip_per_extra_spike"])
    prec_p, _ = _arr(summ, "PAULA_Unified_CL", widths, ["steering", "curve", gk_ref, "static", "post_pulse_cosine_recovery"])
    prec_b, _ = _arr(summ, "BP_Joint_Sparse", widths, ["steering", "curve", gk_ref, "static", "post_pulse_cosine_recovery"])
    ax.errorbar(widths, pe, yerr=pe_s, marker="o", lw=2.2, color=C_PAULA, label="PAULA Flip / Extra Spike")
    ax.errorbar(widths, be, yerr=be_s, marker="^", lw=2.0, color=C_BP, label="BP_Joint Flip / Extra Spike")
    ax.set_title(f"C. Steering Efficiency ({float(gk_ref):.0f}σ) & Recovery")
    ax.set_xlabel("Hidden Sheet Width N")
    ax.set_ylabel("Target Flip (%) per Extra Spike")
    ax.set_xticks(widths)
    ax.set_ylim(8, 36)
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(widths, prec_p, marker="s", ls="--", lw=1.5, color=C_STC, label="PAULA Post-Pulse Cos")
    ax2.plot(widths, prec_b, marker="d", ls="--", lw=1.5, color="#E76F51", label="BP_Joint Post-Pulse Cos")
    ax2.set_ylabel("Post-Pulse Final-Quarter Cosine")
    ax2.set_ylim(0.0, 1.05)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.2, loc="lower right")

    p2 = out_dir / "fig_i2a_midstream_steering_scaling.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    figs.append(p2)
    return figs
