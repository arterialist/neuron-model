"""Summary figure generator for Experiment 20 (DVS128 Gesture, SSC-35, Unified CL).

Reads gitignored JSON outputs under `frontier_lab/results/`:
  - `exp20a_dvs_gesture_paula.json` -> `exp20_dvs_gesture_summary.png`
  - `exp20b_ssc_full.json` + `exp20b_unified_cl.json` -> `exp20_ssc35_and_cl_summary.png`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#d0d7de",
        }
    )


def plot_dvs_gesture_summary() -> Path:
    path = RESULTS_DIR / "exp20a_dvs_gesture_paula.json"
    data = json.loads(path.read_text())
    rungs = data["rungs"]
    val_ladder = data["locked_val"]["ladder"]

    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Val & 3-seed Test Accuracy + Linear Separability Gate
    labels_a = [
        "D0 Raw\nOnline RO",
        "Top Aligned\n(512, 6Win)",
        "Top KP\n(512, cos=1.0)",
        "Strict B=1\nAligned",
        "Strict B=1\nKP",
    ]
    keys_a = [
        "D0_Raw_OnlinePAULAReadout",
        "Top_Aligned",
        "Top_KP",
        "B1_Streaming_Aligned",
        "B1_Streaming_KP",
    ]
    val_map = {
        "D0_Raw_OnlinePAULAReadout": val_ladder["D0_Raw_OnlinePAULAReadout"]["acc"],
        "Top_Aligned": data["locked_val"]["top_aligned_val_acc"],
        "Top_KP": data["locked_val"]["kp_val_acc"],
    }
    test_means = [rungs[k]["acc"]["mean"] for k in keys_a]
    test_stds = [rungs[k]["acc"]["std"] for k in keys_a]
    sep_hid = [rungs[k].get("sep_hidden", {}).get("mean", np.nan) for k in keys_a]

    x = np.arange(len(labels_a))
    w = 0.28

    val_vals = [val_map.get(k, np.nan) for k in keys_a]
    bars_val = ax1.bar(x - w, val_vals, width=w, color="#9ecae1", edgecolor="#3182bd", linewidth=0.9, label="Val (user 20..23, s=11)")
    bars_test = ax1.bar(
        x,
        test_means,
        yerr=test_stds,
        capsize=3.5,
        width=w,
        color="#1f77b4",
        edgecolor="#08306b",
        linewidth=0.9,
        label="Test (user 24..29, 3 seeds)",
    )
    bars_sep = ax1.bar(
        x + w,
        sep_hid,
        width=w,
        color="#2ca02c",
        alpha=0.82,
        edgecolor="#006d2c",
        linewidth=0.9,
        label="Hidden Linear Sep (Test)",
    )

    for b in bars_val:
        h = b.get_height()
        if np.isfinite(h):
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, color="#1f4e78")
    for b, sd in zip(bars_test, test_stds):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + sd + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#08306b")
    for b in bars_sep:
        h = b.get_height()
        if np.isfinite(h):
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, color="#006d2c")

    sep_raw_test = float(data["sep_raw_test"])
    ax1.axhline(sep_raw_test, color="#7f7f7f", linestyle=":", linewidth=1.3, label=f"Raw 4-win Linear Probe ({sep_raw_test:.1f}%)")
    ax1.axhline(95.5, color="#d62728", linestyle="--", linewidth=1.1, alpha=0.85, label="Published DECOLLE local / BPTT (~95.5–97%)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.8)
    ax1.set_ylabel("Accuracy / Linear Separability (%)")
    ax1.set_ylim(0, 122)
    ax1.set_title("A. IBM DVS128 Gesture (11 Classes, 0% Backprop, 0% Aug)")
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel B: Causal Lesions on Top_Aligned and Top_KP
    lesion_names = [
        "Clean\nTest",
        "Gain\n10x",
        "Gain\n0.1x",
        "Frozen\nHidden",
        "Shuffled\nDelays",
        "Time\nReversed",
    ]
    top_al = rungs["Top_Aligned"]
    top_kp = rungs["Top_KP"]
    frz = rungs["Lesion_FrozenHidden"]

    al_vals = [
        top_al["acc"]["mean"],
        top_al["gain_10x"]["mean"],
        top_al["gain_01x"]["mean"],
        frz["acc"]["mean"],
        top_al["shuffled_delays"]["mean"],
        top_al["time_reversed"]["mean"],
    ]
    al_errs = [
        top_al["acc"]["std"],
        top_al["gain_10x"]["std"],
        top_al["gain_01x"]["std"],
        frz["acc"]["std"],
        top_al["shuffled_delays"]["std"],
        top_al["time_reversed"]["std"],
    ]
    kp_vals = [
        top_kp["acc"]["mean"],
        top_kp["gain_10x"]["mean"],
        top_kp["gain_01x"]["mean"],
        np.nan,
        top_kp["shuffled_delays"]["mean"],
        top_kp["time_reversed"]["mean"],
    ]
    kp_errs = [
        top_kp["acc"]["std"],
        top_kp["gain_10x"]["std"],
        top_kp["gain_01x"]["std"],
        0.0,
        top_kp["shuffled_delays"]["std"],
        top_kp["time_reversed"]["std"],
    ]

    x2 = np.arange(len(lesion_names))
    w2 = 0.36
    b1 = ax2.bar(x2 - w2 / 2, al_vals, yerr=al_errs, capsize=3.5, width=w2, color="#1f77b4", edgecolor="#08306b", label="Top Aligned (512, 6Win)")
    b2 = ax2.bar(x2 + w2 / 2, kp_vals, yerr=kp_errs, capsize=3.5, width=w2, color="#ff7f0e", edgecolor="#8c2d04", label="Top KP (512, cos=1.00)")

    for bar, err in zip(b1, al_errs):
        h = bar.get_height()
        if np.isfinite(h):
            ax2.text(bar.get_x() + bar.get_width() / 2 - 0.02, h + err + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#08306b")
    for bar, err in zip(b2, kp_errs):
        h = bar.get_height()
        if np.isfinite(h):
            ax2.text(bar.get_x() + bar.get_width() / 2 + 0.02, h + err + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#8c2d04")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(lesion_names, fontsize=8.8)
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(0, 82)
    ax2.set_title("B. Causal Invariance & Spatiotemporal Lesions (3 Seeds)")
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(
        "Experiment 20A: Pure Binary-Spike PAULA on IBM DVS128 Gesture (All Spikes ∈ {0,1})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = RESULTS_DIR / "exp20_dvs_gesture_summary.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_ssc35_and_cl_summary() -> Path:
    ssc_data = json.loads((RESULTS_DIR / "exp20b_ssc_full.json").read_text())
    cl_data = json.loads((RESULTS_DIR / "exp20b_unified_cl.json").read_text())

    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Full 35-class SSC
    rungs = ssc_data["rungs"]
    s0 = rungs["S0_Ref_K0_384"]
    tkp = rungs["Top_KP"]
    n_seeds_ssc = len(ssc_data.get("per_seed", {}))
    top_name = ssc_data["locked_val"]["top_ssc_kp"]

    cats = [
        "Raw 4-Win\nProbe",
        "S0 Aligned\n(384, 4Win)",
        "Top KP+EI\n(768, 6Win)",
        "Hidden Lin.\nSep (TopKP)",
        "Gain\n10x",
        "Gain\n0.1x",
        "Time\nReversed",
        "Shuffled\nDelays",
    ]
    vals = [
        tkp["sep_raw"]["mean"],
        s0["acc"]["mean"],
        tkp["acc"]["mean"],
        tkp["sep_hidden"]["mean"],
        tkp["gain_10x"]["mean"],
        tkp["gain_01x"]["mean"],
        tkp["time_reversed"]["mean"],
        tkp["shuffled_delays"]["mean"],
    ]
    errs = [
        tkp["sep_raw"]["std"],
        s0["acc"]["std"],
        tkp["acc"]["std"],
        tkp["sep_hidden"]["std"],
        tkp["gain_10x"]["std"],
        tkp["gain_01x"]["std"],
        tkp["time_reversed"]["std"],
        tkp["shuffled_delays"]["std"],
    ]
    colors = [
        "#969696",
        "#6baed6",
        "#1f77b4",
        "#2ca02c",
        "#fd8d3c",
        "#fd8d3c",
        "#d62728",
        "#d62728",
    ]

    x1 = np.arange(len(cats))
    ax1.axhline(100.0 / 35.0, color="#555555", linestyle=":", linewidth=1.1, zorder=1, label=f"Chance ({100.0/35.0:.1f}%)")
    ax1.axhline(float(ssc_data["locked_val"]["top_ssc_val_acc"]), color="#1f77b4", linestyle="--", linewidth=1.1, alpha=0.75, zorder=1, label=f"Locked Val ({ssc_data['locked_val']['top_ssc_val_acc']:.2f}%)")
    bars = ax1.bar(x1, vals, yerr=errs, capsize=3.5, width=0.62, color=colors, edgecolor="#222222", linewidth=0.8, zorder=2)
    for b, sd in zip(bars, errs):
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2,
            h + sd + 0.9,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=4,
        )

    seed_lbl = "seed" if n_seeds_ssc == 1 else "seeds"
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=8.3)
    ax1.set_ylabel("Accuracy / Separability (%)")
    ax1.set_ylim(0, 64)
    ax1.set_title(f"A. Full 35-Class SSC ({top_name}, {n_seeds_ssc} {seed_lbl}, cos=1.00)")
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: Unified Single-Connectome Boundary-Free 0%-Replay CL
    bm_keys = [
        ("SHD_10task", "SHD Audio\n(10 tasks, 20 cls)"),
        ("SSC14_7task", "SSC-14 Audio\n(7 tasks, 14 cls)"),
        ("DVSGesture_5task", "DVS128 Gesture\n(5 tasks, 10 cls)"),
        ("CrossDomain_SHD_to_NMNIST_10task", "Cross-Domain\nSHD->N-MNIST (10t)"),
    ]
    bm_labels = [lbl for _, lbl in bm_keys]
    bm_data = cl_data["benchmarks"]

    regimes = [
        ("Unified_LCNE_STC", "Unified LC-NE + STC HLOP (Boundary-Free)", "#1f77b4"),
        ("Lesion_No_LCNE_STC", "Lesion: No LC-NE / STC HLOP", "#ff7f0e"),
        ("Lesion_Naive_Live", "Lesion: Naive Live PAULA", "#d62728"),
    ]
    x2 = np.arange(len(bm_keys))
    w2 = 0.25

    for idx_r, (rkey, rlabel, col) in enumerate(regimes):
        means = [bm_data[bk][rkey]["cl_acc"]["mean"] for bk, _ in bm_keys]
        stds = [bm_data[bk][rkey]["cl_acc"]["std"] for bk, _ in bm_keys]
        fgt = [bm_data[bk][rkey]["cl_forget"]["mean"] for bk, _ in bm_keys]
        offset = (idx_r - 1) * w2
        bars_cl = ax2.bar(
            x2 + offset,
            means,
            yerr=stds,
            capsize=3.0,
            width=w2,
            color=col,
            edgecolor="#222222",
            linewidth=0.8,
            label=rlabel,
        )
        for b, sd, fg in zip(bars_cl, stds, fgt):
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + sd + 1.0,
                f"{h:.1f}%\n(f={fg:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#111111",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(bm_labels, fontsize=8.8)
    ax2.set_ylabel("Final All-Task CL Accuracy (%)")
    ax2.set_ylim(0, 92)
    ax2.set_title("B. Unified Single-Connectome Boundary-Free CL (0% Replay, 0% Task IDs)")
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "Experiment 20B: 35-Class SSC Frontier & Cross-Domain Boundary-Free Continual Learning (0% Backprop)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = RESULTS_DIR / "exp20_ssc35_and_cl_summary.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main() -> None:
    p1 = plot_dvs_gesture_summary()
    print(f"Saved {p1}", flush=True)
    p2 = plot_ssc35_and_cl_summary()
    print(f"Saved {p2}", flush=True)


if __name__ == "__main__":
    main()
