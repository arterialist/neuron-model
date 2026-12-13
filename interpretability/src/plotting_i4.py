"""Publication-grade figure generation for Phase 4 (`I4A` Refractory Firewall Scaling & `I4B` Transformer Transfer)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

C_PAULA = "#1b7837"
C_PAULA_LT = "#7fbf7b"
C_BP = "#c51b7d"
C_BP_LT = "#e9a3c9"
C_TF_GELU = "#d95f02"
C_TF_TOPK = "#7570b3"
C_TF_REF = "#1b9e77"
C_SLATE = "#4d4d4d"
C_BLUE = "#2166ac"


def generate_i4a_figure(d: Dict[str, Any], out_dir: Path) -> Path:
    """3-panel Phase 4A figure: Refractory dose-response across widths, symmetric c=0 vs c=4 scaling, and biophysical controls."""
    out_dir.mkdir(parents=True, exist_ok=True)
    widths = [int(w) for w in d["widths"]]
    c_vals = [int(c) for c in d["c_sweep"]]
    summ = d["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=220)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.15, wspace=0.28)
    fig.suptitle(
        "Phase 4A: Absolute Refractory Period (c) Is the Necessary & Sufficient Hijack Firewall Across Widths (N = 128–384)",
        fontsize=12.0, fontweight="bold", y=0.97,
    )

    # Panel A: Cross-domain Hijack vs c across all 3 widths (PAULA solid, BP dashed)
    ax = axes[0]
    w_styles = {128: ("o", 0.55, 1.5), 256: ("s", 0.78, 2.0), 384: ("^", 1.0, 2.4)}
    for fam, col, ls, short in [
        ("PAULA_Unified_CL", C_PAULA, "-", "PAULA"),
        ("BP_Joint_Sparse", C_BP, "--", "BP"),
    ]:
        for w in widths:
            mk, alp, lw = w_styles[w]
            ys = [summ[fam][str(w)]["c_sweep"][str(c)]["cross_hijack"]["mean"] for c in c_vals]
            es = [summ[fam][str(w)]["c_sweep"][str(c)]["cross_hijack"]["std"] for c in c_vals]
            ax.errorbar(
                c_vals, ys, yerr=es, marker=mk, linestyle=ls, color=col, alpha=alp, linewidth=lw,
                markersize=5.5, capsize=2.5, label=f"{short} N={w}",
            )
    ax.axvline(4, color=C_SLATE, linestyle=":", linewidth=1.2, alpha=0.75)
    ax.text(4.12, 54.0, "Native PAULA\nc = 4", fontsize=8.0, color=C_SLATE, va="top")
    ax.set_xticks(c_vals)
    ax.set_xlabel("Absolute Refractory Period c (timesteps)")
    ax.set_ylabel("6σ Cross-Domain Hijack Rate (%)")
    ax.set_title("A. Dose–Response: Hijack Rate vs. Refractory c")
    ax.set_ylim(-2, 92)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, columnspacing=0.8, handlelength=1.8)

    # Panel B: Width scaling of Hijack (bars) + Clean Acc (markers/annotations) at c=0 vs c=4
    ax = axes[1]
    x = np.arange(len(widths))
    bw = 0.19
    series = [
        ("PAULA c=4 (Native)", "PAULA_Unified_CL", "4", C_PAULA, 1.0, -1.5 * bw),
        ("PAULA c=0 (No Ref)", "PAULA_Unified_CL", "0", C_PAULA_LT, 0.95, -0.5 * bw),
        ("BP c=0 (Native)", "BP_Joint_Sparse", "0", C_BP, 1.0, 0.5 * bw),
        ("BP c=4 (+Ref)", "BP_Joint_Sparse", "4", C_BP_LT, 0.95, 1.5 * bw),
    ]
    for label, fam, ck, col, alp, off in series:
        means = [summ[fam][str(w)]["c_sweep"][ck]["cross_hijack"]["mean"] for w in widths]
        stds = [summ[fam][str(w)]["c_sweep"][ck]["cross_hijack"]["std"] for w in widths]
        bars = ax.bar(x + off, means, width=bw * 0.92, yerr=stds, color=col, alpha=alp, capsize=2.5, edgecolor="#222", linewidth=0.5, label=label)
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2.0, m + s + 1.8, f"{m:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={w}" for w in widths])
    ax.set_ylabel("6σ Cross-Domain Hijack Rate (%)")
    ax.set_title("B. Width Scaling: Symmetric Necessity & Sufficiency")
    ax.set_ylim(0, 98)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.9)

    # Panel C: Mean Across Widths (n=9) — Biophysical Mechanism Controls (Hijack vs Clean Acc)
    ax = axes[2]
    # Gather n=9 model records per condition
    recs = d["records"]
    def _agg(fam: str, getter):
        vals = [getter(r) for r in recs if r["family"] == fam]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    conds = [
        ("PAULA\nNative\n(c=4)", "PAULA_Unified_CL", lambda r: r["c_sweep"]["4"]["cross_hijack"], lambda r: r["c_sweep"]["4"]["cl_acc"], C_PAULA),
        ("PAULA\nNo Shunt", "PAULA_Unified_CL", lambda r: r["controls"]["toggle_shunting"]["cross_hijack"], lambda r: r["controls"]["toggle_shunting"]["cl_acc"], "#4dac26"),
        ("PAULA\nNo Ref\n(c=0)", "PAULA_Unified_CL", lambda r: r["c_sweep"]["0"]["cross_hijack"], lambda r: r["c_sweep"]["0"]["cl_acc"], C_PAULA_LT),
        ("BP\nNative\n(c=0)", "BP_Joint_Sparse", lambda r: r["c_sweep"]["0"]["cross_hijack"], lambda r: r["c_sweep"]["0"]["cl_acc"], C_BP),
        ("BP\n+Shunt", "BP_Joint_Sparse", lambda r: r["controls"]["toggle_shunting"]["cross_hijack"], lambda r: r["controls"]["toggle_shunting"]["cl_acc"], "#de77ae"),
        ("BP\n+Ref\n(c=4)", "BP_Joint_Sparse", lambda r: r["c_sweep"]["4"]["cross_hijack"], lambda r: r["c_sweep"]["4"]["cl_acc"], C_BLUE),
    ]
    cx = np.arange(len(conds))
    h_means, h_stds, a_means, cols = [], [], [], []
    for _, fam, fh, fa, col in conds:
        hm, hs = _agg(fam, fh)
        am, _ = _agg(fam, fa)
        h_means.append(hm); h_stds.append(hs); a_means.append(am); cols.append(col)

    bars = ax.bar(cx, h_means, yerr=h_stds, width=0.62, color=cols, capsize=3.0, edgecolor="#222", linewidth=0.6, alpha=0.92)
    for b, hm, hs, am in zip(bars, h_means, h_stds, a_means):
        ax.text(b.get_x() + b.get_width() / 2.0, hm + hs + 2.0, f"{hm:.1f}%\n({am:.0f}%)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(cx)
    ax.set_xticklabels([c[0] for c in conds], fontsize=7.8)
    ax.set_ylabel("Mean 6σ Cross-Domain Hijack % (n=9)")
    ax.set_title("C. Mechanism Isolation (Label: Hijack% / Clean Acc%)")
    ax.set_ylim(0, 112)

    out_path = out_dir / "fig_i4a_refractory_scaling.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_i4b_figure(d: Dict[str, Any], out_dir: Path) -> Path:
    """3-panel Phase 4B figure: Causal Transformer transfer test (hijack vs acc, gain dose-response, Top-K SAE bridge)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = d["records"]
    widths = [int(w) for w in d["widths"]]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8), dpi=220)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.16, wspace=0.28)
    fig.suptitle(
        "Phase 4B (LLM Bonus Quest): PAULA Refractory Cooldown & Top-K SAE Transfer Inside 2-Layer Causal Transformers",
        fontsize=11.8, fontweight="bold", y=0.97,
    )

    # Panel A: 12-sigma Cross-Domain Hijack & Clean Accuracy across Trained & Post-Hoc Transformer Variants (pooled n=6)
    ax = axes[0]
    gk = f"{float(d.get('ref_gain', 12.0)):.1f}"
    def _pool(mode: str, fn):
        vals = [fn(r) for r in recs if r["mode"] == mode]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    items = [
        ("TF GELU\n(Native)", "gelu", lambda r: r["steering"]["curve"][gk]["cross_hijack"], lambda r: r["train_meta"]["cl_acc"], C_TF_GELU),
        ("TF GELU\n+PostTopK", "gelu", lambda r: r["posthoc"]["posthoc_topk_20"]["curve"][gk]["cross_hijack"], lambda r: r["posthoc"]["posthoc_topk_20"]["cl_acc"], "#9e9ac8"),
        ("TF GELU\n+Clamp\n(c=0)", "gelu", lambda r: r["posthoc"]["posthoc_relu_clamp_c0"]["curve"][gk]["cross_hijack"], lambda r: r["posthoc"]["posthoc_relu_clamp_c0"]["cl_acc"], "#fdb863"),
        ("TF GELU\n+PostRef\n(c=4)", "gelu", lambda r: r["posthoc"]["posthoc_refractory_c4"]["curve"][gk]["cross_hijack"], lambda r: r["posthoc"]["posthoc_refractory_c4"]["cl_acc"], "#66c2a5"),
        ("TF TopK\n(Trained)", "topk", lambda r: r["steering"]["curve"][gk]["cross_hijack"], lambda r: r["train_meta"]["cl_acc"], C_TF_TOPK),
        ("TF Ref4\n(Trained)", "refractory", lambda r: r["steering"]["curve"][gk]["cross_hijack"], lambda r: r["train_meta"]["cl_acc"], C_TF_REF),
        ("TF Ref4\n-Ref(c=0)", "refractory", lambda r: r["posthoc"]["ablate_ref_c0"]["curve"][gk]["cross_hijack"], lambda r: r["posthoc"]["ablate_ref_c0"]["cl_acc"], "#b2182b"),
    ]
    ix = np.arange(len(items))
    hm, hs, am, cols = [], [], [], []
    for _, md, fh, fa, col in items:
        m1, s1 = _pool(md, fh)
        m2, _ = _pool(md, fa)
        hm.append(m1); hs.append(s1); am.append(m2); cols.append(col)

    bars = ax.bar(ix, hm, yerr=hs, width=0.64, color=cols, capsize=2.8, edgecolor="#222", linewidth=0.55, alpha=0.92)
    ymax_a = max(35.0, max(m + s for m, s in zip(hm, hs)) * 1.32)
    for b, m1, s1, m2 in zip(bars, hm, hs, am):
        ax.text(b.get_x() + b.get_width() / 2.0, m1 + s1 + ymax_a * 0.025, f"{m1:.1f}%\n({m2:.0f}%)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(ix)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.1)
    ax.set_ylabel(f"{int(float(gk))}σ Cross-Domain Hijack % (n=6)")
    ax.set_title("A. Activation Hijacking & Clean Acc (%)")
    ax.set_ylim(0, ymax_a)

    # Panel B: Steering Dose-Response Curve (gain = 4, 8, 12, 16σ) for Within-Domain & Cross-Domain Hijacking
    ax = axes[1]
    gains = [float(g) for g in d.get("gains_native", [4.0, 8.0, 12.0, 16.0])]
    for md, col, lbl in [
        ("gelu", C_TF_GELU, "TF GELU"),
        ("topk", C_TF_TOPK, "TF TopK"),
        ("refractory", C_TF_REF, "TF Ref (c=4)"),
    ]:
        cr_m = [np.mean([r["steering"]["curve"][f"{g:.1f}"]["cross_hijack"] for r in recs if r["mode"] == md]) for g in gains]
        cr_s = [np.std([r["steering"]["curve"][f"{g:.1f}"]["cross_hijack"] for r in recs if r["mode"] == md], ddof=1) for g in gains]
        wi_m = [np.mean([r["steering"]["curve"][f"{g:.1f}"]["within_flip"] for r in recs if r["mode"] == md]) for g in gains]
        ax.errorbar(gains, cr_m, yerr=cr_s, marker="o", linestyle="-", color=col, linewidth=2.1, markersize=5.5, capsize=2.8, label=f"{lbl} Cross-Hijack")
        ax.plot(gains, wi_m, marker="s", linestyle="--", color=col, linewidth=1.4, markersize=4.5, alpha=0.65, label=f"{lbl} Within-Flip")
    # Norm-matched random floor (pooled across modes)
    rnd_m = [np.mean([r["steering"]["curve"][f"{g:.1f}"]["random_flip"] for r in recs]) for g in gains]
    ax.plot(gains, rnd_m, marker="x", linestyle=":", color=C_SLATE, linewidth=1.5, label="Norm-Matched Random")
    ax.set_xticks(gains)
    ax.set_xticklabels([f"{int(g)}σ" for g in gains])
    ax.set_xlabel("Mid-Stream L1+L2 MLP Injection Gain")
    ax.set_ylabel("Target Flip / Cross-Hijack Rate (%)")
    ax.set_title("B. Mid-Stream Steering Dose–Response (n=6)")
    ax.set_ylim(-2, 102)
    ax.legend(loc="upper left", fontsize=7.2, ncol=2, frameon=True, framealpha=0.92, columnspacing=0.7)

    # Panel C: Top-K SAE Bridge on Causal Transformer 4-Window Residual Stream (Raw vs SAE 2x vs SAE 4x Static SR_abs & SI)
    ax = axes[2]
    stages = ["Raw Static\nSR_abs", "SAE 2×\nStatic SR", "SAE 4×\nStatic SR"]
    sx = np.arange(len(stages))
    bw = 0.25
    mode_cfg = [
        ("gelu", C_TF_GELU, "TF GELU", -bw),
        ("topk", C_TF_TOPK, "TF TopK", 0.0),
        ("refractory", C_TF_REF, "TF Ref (c=4)", bw),
    ]
    ymax_c = 1.0
    for md, col, lbl, off in mode_cfg:
        m_vals = [
            _pool(md, lambda r: r["sae"]["raw_abl_static"]["sr_abs"]),
            _pool(md, lambda r: r["sae"]["sae"]["2x"]["ablation_eq_static"]["sr_abs"]),
            _pool(md, lambda r: r["sae"]["sae"]["4x"]["ablation_eq_static"]["sr_abs"]),
        ]
        si0, _ = _pool(md, lambda r: r["sae"]["raw_selectivity"]["si_mean"])
        si4, _ = _pool(md, lambda r: r["sae"]["sae"]["4x"]["selectivity"]["si_mean"])
        ms = [v[0] for v in m_vals]
        ss = [v[1] for v in m_vals]
        ymax_c = max(ymax_c, max(m + s for m, s in zip(ms, ss)))
        bars = ax.bar(sx + off, ms, width=bw * 0.90, yerr=ss, color=col, capsize=2.8, edgecolor="#222", linewidth=0.55, label=f"{lbl} (SI {si0:.2f}→{si4:.2f})")
        for b, m, s in zip(bars, ms, ss):
            ax.text(b.get_x() + b.get_width() / 2.0, m + s + max(1.0, ymax_c * 0.025), f"{m:.1f}×", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.axhline(1.0, color=C_SLATE, linestyle=":", linewidth=1.1, alpha=0.7)
    ax.set_xticks(sx)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Causal Selectivity Ratio SR_abs (Target / |Collateral|)")
    ax.set_title("C. Transformer Residual-Stream Top-K SAE Bridge")
    ax.set_ylim(0, ymax_c * 1.36)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.7)

    out_path = out_dir / "fig_i4b_transformer_transfer.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    interp = Path(__file__).resolve().parents[1]
    p_a = interp / "results" / "exp_i4a_refractory_scaling.json"
    p_b = interp / "results" / "exp_i4b_transformer_transfer.json"
    fig_dir = interp / "figures"
    if p_a.exists():
        out_a = generate_i4a_figure(json.loads(p_a.read_text()), fig_dir)
        print(f"Generated {out_a}")
    if p_b.exists():
        out_b = generate_i4b_figure(json.loads(p_b.read_text()), fig_dir)
        print(f"Generated {out_b}")
