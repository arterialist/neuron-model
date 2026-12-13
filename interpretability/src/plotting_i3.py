"""Publication-grade figure generators for Phase 3 (`I3A` crystallization/STC pinning & `I3B` SAE bridge + k-WTA firewall)."""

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
C_NOSTC = "#E76F51"
C_BPSEQ = "#6E6E6E"
C_BPSTD = "#D95F02"
C_BPSPA = "#2A9D8F"
C_PURP = "#8E44AD"


def generate_i3a_figure(res: Dict[str, Any], res_pin: Dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summ = res["summary"]
    w_max = str(max(res["widths"]))
    ts = list(range(11))

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), constrained_layout=True)
    fig.suptitle(
        f"Phase 3A (I3A): Engram Crystallization, Representational Drift & Causal STC Pinning (N={w_max} Trajectory + 27 Models)",
        fontsize=10.8, fontweight="bold",
    )

    fams = [
        ("PAULA_Unified_CL", "PAULA Unified CL (STC+HLOP)", C_PAULA, "o", "-"),
        ("Lesion_No_STC_PAULA", "Lesion: No-STC PAULA", C_NOSTC, "s", "--"),
        ("BP_Sequential_Sparse", "BP Sequential Sparse", C_BPSEQ, "^", ":"),
    ]

    # Panel A: Full 10-Task Continual Retention Trajectory (all_acc & SHD across t=0..10)
    ax = axes[0, 0]
    ax.axvline(5, color="black", ls="--", lw=1.0, alpha=0.55)
    ax.text(5.15, 72, "Domain 2\n(N-MNIST)", fontsize=8.0, color="#333333")
    for fk, lbl, col, mk, ls in fams:
        m = [summ[fk][w_max]["trajectory"][str(t)]["seen_acc"]["mean"] for t in ts]
        sd = [summ[fk][w_max]["trajectory"][str(t)]["seen_acc"]["std"] for t in ts]
        ax.errorbar(ts[1:], m[1:], yerr=sd[1:], marker=mk, lw=2.1, ls=ls, color=col, label=lbl)
    ax.set_title(f"A. Continual Retention Across All Seen Tasks (N={w_max})")
    ax.set_xlabel("Sequential Task Step t (1–5: SHD Audio, 6–10: N-MNIST Visual)")
    ax.set_ylabel("Mean Acc Across Seen Tasks (%)")
    ax.set_xticks(ts[1:])
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left")

    # Panel B: Zero-Data Static Domain Decoding Crystallization (domAUC(t))
    ax = axes[0, 1]
    ax.axvline(5, color="black", ls="--", lw=1.0, alpha=0.55)
    for fk, lbl, col, mk, ls in fams:
        m = [summ[fk][w_max]["trajectory"][str(t)]["static_ro_dom_auroc"]["mean"] for t in ts]
        sd = [summ[fk][w_max]["trajectory"][str(t)]["static_ro_dom_auroc"]["std"] for t in ts]
        ax.errorbar(ts, m, yerr=sd, marker=mk, lw=1.9, ls=ls, color=col, label=f"{lbl} (W_ro)")
    m_stc = [summ["PAULA_Unified_CL"][w_max]["trajectory"][str(t)]["static_stc_dom_auroc"]["mean"] for t in ts]
    sd_stc = [summ["PAULA_Unified_CL"][w_max]["trajectory"][str(t)]["static_stc_dom_auroc"]["std"] for t in ts]
    ax.errorbar(ts, m_stc, yerr=sd_stc, marker="D", lw=2.1, color=C_BPSPA, label="PAULA STC Tags (u_i_plast)")
    ax.axhline(0.5, color="#888888", ls=":", lw=1.0)
    ax.set_title(f"B. Engram Crystallization: Zero-Data Domain AUROC (N={w_max})")
    ax.set_xlabel("Sequential Task Step t")
    ax.set_ylabel("Audio vs Visual AUROC (Zero Data)")
    ax.set_xticks(ts)
    ax.set_ylim(0.42, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right")

    # Panel C: Causal STC Pinning Mechanism (Same-Channel SHD 5-Task, Peak -> Final across all 9 models/family)
    ax = axes[1, 0]
    recs_p = res_pin["records"]
    m_keys = [
        ("col_engram_jaccard_peak_to_final", "Top-10% Engram\nJaccard"),
        ("w_ro_col_cosine_peak_to_final", "Readout W_ro\nCosine"),
        ("hid_rep_cosine_peak_to_final", "Hidden Spike\nRep Cosine"),
    ]
    x = np.arange(len(m_keys))
    bw = 0.25
    for i, (fk, lbl, col, _, _) in enumerate(fams):
        f_recs = [r for r in recs_p if r["family"] == fk]
        vals = [float(np.mean([r[mk] for r in f_recs])) for mk, _ in m_keys]
        errs = [float(np.std([r[mk] for r in f_recs], ddof=1)) for mk, _ in m_keys]
        ax.bar(x + (i - 1) * bw, vals, bw, yerr=errs, color=col, alpha=0.88, label=lbl)
    ax.set_title("C. Causal STC Pinning vs. Two Forgetting Modes (Peak → Final)")
    ax.set_ylabel("Retention Stability (0 to 1)")
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb in m_keys], fontsize=8.5)
    ax.set_ylim(0, 1.26)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right")

    # Panel D: Quantitative Predictive Law Across All 27 Models (Engram Pinning -> Catastrophic Forgetting)
    ax = axes[1, 1]
    law_j = res_pin["predictive_laws"]["col_engram_jaccard_peak_to_final"]
    # Combined stability product (Jaccard * RepCos) captures BOTH readout overwrite & hidden collapse!
    xs_j = np.array([r["col_engram_jaccard_peak_to_final"] for r in recs_p], dtype=float)
    xs_prod = np.array([r["col_engram_jaccard_peak_to_final"] * r["hid_rep_cosine_peak_to_final"] for r in recs_p], dtype=float)
    ys = np.array([r["forgetting_peak_to_final"] for r in recs_p], dtype=float)
    r_prod = float(np.corrcoef(xs_prod, ys)[0, 1])

    cmap = {"PAULA_Unified_CL": C_PAULA, "Lesion_No_STC_PAULA": C_NOSTC, "BP_Sequential_Sparse": C_BPSEQ}
    mmap = {128: "o", 256: "s", 384: "^"}
    seen_lbl = set()
    for r, xp, yf in zip(recs_p, xs_prod, ys):
        fam = r["family"]
        lbl = fam.replace("_", " ") if fam not in seen_lbl else None
        seen_lbl.add(fam)
        ax.scatter(xp, yf, color=cmap[fam], marker=mmap[r["width"]], s=62, alpha=0.9, edgecolor="white", lw=0.6, label=lbl)
    coef = np.polyfit(xs_prod, ys, 1)
    xfit = np.linspace(0.0, 1.0, 50)
    ax.plot(xfit, np.polyval(coef, xfit), color="black", ls="--", lw=1.4, alpha=0.8)
    ax.text(
        0.04, 0.08,
        f"Jaccard × RepCos: R² = {r_prod**2:.3f} (r = {r_prod:.3f})\nStatic Jaccard alone: R² = {law_j['r_squared']:.3f} (p = {law_j['pearson_p']:.1e})",
        transform=ax.transAxes, fontsize=8.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F7F7", edgecolor="#CCCCCC"),
    )
    ax.set_title("D. Predictive Law: Engram × Rep Pinning vs. Forgetting (n=27)")
    ax.set_xlabel("Combined Stability: Static Engram Jaccard × Hidden Rep Cosine")
    ax.set_ylabel("Peak-to-Final Catastrophic Forgetting (pp)")
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    p = out_dir / "fig_i3a_crystallization_and_stc_pinning.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def generate_i3b_sae_figure(res: Dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summ = res["summary"]
    widths = [int(w) for w in res["widths"]]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), constrained_layout=True)
    fig.suptitle(
        "Phase 3B (I3B Part 1): Top-K SAE Superposition Bridge vs. Native Static Weights Across 36 SHD Models",
        fontsize=10.8, fontweight="bold",
    )

    fams = [("PAULA", C_PAULA, "o"), ("BP_Std", C_BPSTD, "s"), ("BP_Sparse", C_BPSPA, "^")]

    # Panel A: Out-of-Sample Monosemanticity Unlock (SI: Raw vs SAE 2x vs SAE 4x at N=512)
    ax = axes[0, 0]
    w_ref = str(max(widths))
    x = np.arange(3)
    bw = 0.24
    for i, (fam, col, _) in enumerate(fams):
        vals = [
            summ[fam][w_ref]["raw_si"]["mean"],
            summ[fam][w_ref]["sae"]["2x"]["si"]["mean"],
            summ[fam][w_ref]["sae"]["4x"]["si"]["mean"],
        ]
        errs = [
            summ[fam][w_ref]["raw_si"]["std"],
            summ[fam][w_ref]["sae"]["2x"]["si"]["std"],
            summ[fam][w_ref]["sae"]["4x"]["si"]["std"],
        ]
        ax.bar(x + (i - 1) * bw, vals, bw, yerr=errs, color=col, alpha=0.88, label=fam)
    ax.set_title(f"A. Out-of-Sample Feature Monosemanticity Unlock (N={w_ref})")
    ax.set_ylabel("Mean Test Selectivity Index (SI)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Raw 4-Win\nNeurons", "Top-K SAE\n(2× Dict)", "Top-K SAE\n(4× Dict)"])
    ax.set_ylim(0, 0.92)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel B: Causal Readout-Space Ablation Selectivity (Equal-Count SR_abs: Raw Static vs Raw Act vs SAE 4x Act vs SAE 4x Static at N=512)
    ax = axes[0, 1]
    x4 = np.arange(4)
    for i, (fam, col, _) in enumerate(fams):
        vals = [
            summ[fam][w_ref]["raw_static_sr_abs"]["mean"],
            summ[fam][w_ref]["raw_act_sr_abs"]["mean"],
            summ[fam][w_ref]["sae"]["4x"]["eq_act_sr_abs"]["mean"],
            summ[fam][w_ref]["sae"]["4x"]["eq_static_sr_abs"]["mean"],
        ]
        errs = [
            summ[fam][w_ref]["raw_static_sr_abs"]["std"],
            summ[fam][w_ref]["raw_act_sr_abs"]["std"],
            summ[fam][w_ref]["sae"]["4x"]["eq_act_sr_abs"]["std"],
            summ[fam][w_ref]["sae"]["4x"]["eq_static_sr_abs"]["std"],
        ]
        ax.bar(x4 + (i - 1) * bw, vals, bw, yerr=errs, color=col, alpha=0.88, label=fam)
    ax.set_title(f"B. Equal-Count Causal Ablation Selectivity SR_abs (N={w_ref})")
    ax.set_ylabel("Causal Selectivity Ratio (Tgt / |Col|)")
    ax.set_xticks(x4)
    ax.set_xticklabels(["Raw Static\nW_ro (0-Data)", "Raw Act\n(Train d')", "SAE 4×\nAct (d')", "SAE 4×\nStatic (W_dec·W_ro)"], fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel C: Width Scaling of Raw Static SR_abs vs SAE 4x Activity SR_abs
    ax = axes[1, 0]
    for fam, col, mk in fams:
        m_st = [summ[fam][str(w)]["raw_static_sr_abs"]["mean"] for w in widths]
        s_st = [summ[fam][str(w)]["raw_static_sr_abs"]["std"] for w in widths]
        m_sae = [summ[fam][str(w)]["sae"]["4x"]["eq_act_sr_abs"]["mean"] for w in widths]
        s_sae = [summ[fam][str(w)]["sae"]["4x"]["eq_act_sr_abs"]["std"] for w in widths]
        ax.errorbar(widths, m_st, yerr=s_st, marker=mk, lw=2.2, ls="-", color=col, label=f"{fam} Raw Static (0-Data)")
        ax.errorbar(widths, m_sae, yerr=s_sae, marker=mk, lw=1.7, ls="--", color=col, alpha=0.75, label=f"{fam} SAE 4× Act")
    ax.set_title("C. Width Scaling: Native Static Weights vs. Top-K SAE (4×)")
    ax.set_xlabel("Hidden Sheet Width N")
    ax.set_ylabel("Causal Selectivity Ratio SR_abs")
    ax.set_xticks(widths)
    ax.set_ylim(0, 31)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, ncol=2, loc="upper right")

    # Panel D: SAE Reconstruction Quality (FVE & Accuracy Retention) Across Widths
    ax = axes[1, 1]
    for fam, col, mk in fams:
        fve4 = [summ[fam][str(w)]["sae"]["4x"]["fve"]["mean"] * 100.0 for w in widths]
        rec4 = [summ[fam][str(w)]["sae"]["4x"]["rec_test_acc"]["mean"] for w in widths]
        ax.plot(widths, fve4, marker=mk, lw=2.0, ls="-", color=col, label=f"{fam} SAE 4× FVE (%)")
        ax.plot(widths, rec4, marker=mk, lw=1.6, ls="--", color=col, alpha=0.75, label=f"{fam} SAE 4× Rec Acc (%)")
    ax.set_title("D. Top-K SAE (4×) Functional Fidelity & Variance Explained")
    ax.set_xlabel("Hidden Sheet Width N")
    ax.set_ylabel("Percentage (%)")
    ax.set_xticks(widths)
    ax.set_ylim(55, 96)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, loc="lower left")

    p = out_dir / "fig_i3b_sae_vs_static_engrams.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def generate_i3b_firewall_figure(res: Dict[str, Any], res_true: Dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summ = res["summary"]
    w_ref = str(max(res["widths"]))
    k_keys = sorted(summ["BP_Joint_Sparse"][w_ref].keys(), key=float)
    k_pct = [float(k) * 100.0 for k in k_keys]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5), constrained_layout=True)
    fig.suptitle(
        "Phase 3B (I3B Part 2): Falsifying the k-WTA Hypothesis & Isolating the True Biophysical Hijack Firewall (Refractory c=4)",
        fontsize=10.6, fontweight="bold",
    )

    # Panel A: Falsification of k-WTA Firewall Hypothesis (N=384, 6-sigma Mid-Stream)
    ax = axes[0]
    for fam, col, mk in [("PAULA_Unified_CL", C_PAULA, "o"), ("BP_Joint_Sparse", C_BPSTD, "^")]:
        if w_ref not in summ.get(fam, {}):
            continue
        cr = [summ[fam][w_ref][k]["steer6_cross_hijack"]["mean"] for k in k_keys]
        wi = [summ[fam][w_ref][k]["steer6_within_flip"]["mean"] for k in k_keys]
        ax.plot(k_pct, cr, marker=mk, lw=2.2, ls="-", color=col, label=f"{fam.split('_')[0]} Cross-Dom Hijack")
        ax.plot(k_pct, wi, marker=mk, lw=1.7, ls="--", color=col, alpha=0.8, label=f"{fam.split('_')[0]} Within-Dom Flip")
    ax.axvline(20, color="#666666", ls=":", lw=1.1)
    ax.set_title(f"A. k-WTA Falsified: Tight k Amplifies BP Hijack (N={w_ref})", fontsize=9.8)
    ax.set_xlabel("Active Somatic k-WTA Cap (% of N; 100% = Off)")
    ax.set_ylabel("Mid-Stream 6σ Target Flip Rate (%)")
    ax.set_ylim(-3, 104)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4, loc="center right")

    # Panel B: Causal Necessity & Sufficiency of Refractory Period c=4 (N=128, 3 seeds)
    ax = axes[1]
    st = res_true["summary"]
    p_order = [
        ("Intact (c=4, Shunt, Cos)", "PAULA\nIntact\n(c=4)"),
        ("No_Refractory (c=0)", "PAULA\nNo Ref\n(c=0)"),
        ("No_Shunting", "PAULA\nNo\nShunt"),
        ("No_Cosine_RO (Linear)", "PAULA\nLinear\nRO"),
    ]
    b_order = [
        ("Native BP (c=0, NoShunt, Lin)", "BP\nNative\n(c=0)"),
        ("Add_Refractory (c=4)", "BP +\nRef\n(c=4)"),
        ("Add_Shunting", "BP +\nShunt"),
        ("Add_Cosine_RO", "BP +\nCosine"),
    ]
    labels_b = [lb for _, lb in p_order] + [lb for _, lb in b_order]
    vals_b = [st["PAULA_Unified_CL"][k]["cross_hijack"]["mean"] for k, _ in p_order] + [
        st["BP_Joint_Sparse"][k]["cross_hijack"]["mean"] for k, _ in b_order
    ]
    errs_b = [st["PAULA_Unified_CL"][k]["cross_hijack"]["std"] for k, _ in p_order] + [
        st["BP_Joint_Sparse"][k]["cross_hijack"]["std"] for k, _ in b_order
    ]
    cols_b = [C_PAULA, C_NOSTC, "#6BAED6", "#9ECAE1", C_BPSTD, C_BPSPA, "#F4A261", "#E9C46A"]
    xb = np.arange(len(labels_b))
    ax.bar(xb, vals_b, 0.64, yerr=errs_b, color=cols_b, alpha=0.90)
    ax.axvline(3.5, color="black", ls="--", lw=0.9, alpha=0.5)
    ax.set_title("B. True Firewall: Refractory c=4 (N=128)", fontsize=9.8)
    ax.set_ylabel("Cross-Domain Hijack Rate at 6σ (%)")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.2)
    ax.set_ylim(0, 78)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Robustness–Accuracy Pareto Frontier (k-WTA vs Refractory c=4)
    ax = axes[2]
    for fam, col, mk in [("PAULA_Unified_CL", C_PAULA, "o"), ("BP_Joint_Sparse", C_BPSTD, "^")]:
        if w_ref not in summ.get(fam, {}):
            continue
        rob = [100.0 - summ[fam][w_ref][k]["steer6_cross_hijack"]["mean"] for k in k_keys]
        ac = [summ[fam][w_ref][k]["cl_acc"]["mean"] for k in k_keys]
        ax.plot(rob, ac, marker=mk, lw=2.0, color=col, label=f"{fam.split('_')[0]} k-WTA sweep (N={w_ref})")
        if fam == "PAULA_Unified_CL":
            ax.annotate("k=20–100%", (rob[-1], ac[-1]), textcoords="offset points", xytext=(-54, 4), fontsize=7.3, color=col, fontweight="bold")
            ax.annotate("k=10%", (rob[0], ac[0]), textcoords="offset points", xytext=(-36, -3), fontsize=7.3, color=col, fontweight="bold")
        else:
            for r_v, a_v, kp in zip(rob, ac, k_pct):
                if kp == 10.0:
                    ax.annotate("k=10%", (r_v, a_v), textcoords="offset points", xytext=(5, -2), fontsize=7.3, color=col, fontweight="bold")
                elif kp == 20.0:
                    ax.annotate("k=20%", (r_v, a_v), textcoords="offset points", xytext=(4, 5), fontsize=7.3, color=col, fontweight="bold")
                elif kp == 100.0:
                    ax.annotate("k=100%", (r_v, a_v), textcoords="offset points", xytext=(4, 5), fontsize=7.3, color=col, fontweight="bold")
    # Overlay the N=128 c=4 causal jump arrow for BP!
    bp0 = st["BP_Joint_Sparse"]["Native BP (c=0, NoShunt, Lin)"]
    bp4 = st["BP_Joint_Sparse"]["Add_Refractory (c=4)"]
    ax.scatter([100.0 - bp0["cross_hijack"]["mean"]], [bp0["acc"]["mean"]], color=C_BPSPA, marker="D", s=60, zorder=5)
    ax.scatter([100.0 - bp4["cross_hijack"]["mean"]], [bp4["acc"]["mean"]], color=C_BPSPA, marker="*", s=110, zorder=6, label="BP + Refractory c=4 (N=128)")
    ax.annotate(
        "", xy=(100.0 - bp4["cross_hijack"]["mean"], bp4["acc"]["mean"]),
        xytext=(100.0 - bp0["cross_hijack"]["mean"], bp0["acc"]["mean"]),
        arrowprops=dict(arrowstyle="->", color=C_BPSPA, lw=1.8),
    )
    ax.set_title("C. Robustness–Accuracy Frontier (k-WTA vs. c=4)", fontsize=9.8)
    ax.set_xlabel("Hijack Robustness: 100 − Cross-Domain Hijack (%)")
    ax.set_ylabel("Multi-Domain Held-Out Acc (%)")
    ax.set_xlim(-2, 106)
    ax.set_ylim(50, 98)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    p = out_dir / "fig_i3b_kwta_hijack_firewall_pareto.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p
