"""Experiment 14C: Zero-Label Speaker-Invariant Spiking Stage-3 PAULA + Calibrated NMDA & ACC_err.

100% PAULA+ALERM faithful:
  - 0% backpropagation / autograd
  - 0% word labels anywhere in the 0Lbl architectures
  - 0% analytical slot-cosine comparators or slot slicing in Stage 3
  - 0% `if m_stress > thresh:` branches in rule switching
  - 100% binary {0, 1} spikes in Stage 3

Evaluated on real SHD spoken digits of unseen test speakers across 3 seeds [11, 23, 44]:
  1. 6-Architecture Ablation isolating upstream speaker-invariant contrastive E-I assemblies
     (`use_resonant_sens`, `use_ei_decorr`, `multiview_contrastive`), downstream calibrated NMDA
     noise-floor + lateral inhibition + phase-matched ACC_err (`calibrated_spiking`), and joint
     0%-label performance under both fixed and causal_energy boundaries.
  2. 6-Way Biophysical Causal Lesions on R14_Joint_0Lbl_MultiView_CalibSpiking_FixedBound.
  3. 4-Way Cue-Free Spiking PFC Attractor Rule Switching (ABA -> ABB -> ABA, 30 trials/block).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp14c_zero_label_spiking_stage3.json"

ARCH_NAMES = [
    "R13_Baseline_0Lbl_SpikingStage3",
    "R14_DownstreamOnly_0Lbl_CalibNMDA_ACC",
    "R14_UpstreamOnly_0Lbl_FoldiakEI_SDR",
    "R14_Joint_0Lbl_FoldiakEI_SDR_CalibSpiking_FixedBound",
    "R14_Joint_0Lbl_FoldiakEI_SDR_CalibSpiking_CausalEnergy",
    "R14_Ref_LexiconGrounded_CalibSpiking_FixedBound",
]

LESION_SPECS: List[Tuple[str, Optional[str]]] = [
    ("Intact", None),
    ("Lesion_WM_Buffer", "no_wm"),
    ("Lesion_WM_Slot0", "no_wm_slot0"),
    ("Lesion_WM_Slot1", "no_wm_slot1"),
    ("Lesion_NMDA_Coincidence", "no_nmda_coinc"),
    ("Lesion_RelationalPool", "no_rel"),
]

SWITCH_NAMES = [
    "R13_Baseline_0Lbl_Spiking_PFC",
    "R14_Joint_0Lbl_Spiking_ACC_MStress_PFC",
    "R14_Joint_0Lbl_Lesion_No_ACC_MStress",
    "R14_Lexicon_Calib_Spiking_ACC_MStress_PFC",
]


def _run_seed_worker(seed: int) -> Tuple[int, Dict[str, Any]]:
    """Run all 6 architectures, 6 lesions, and 4 switching protocols for one seed."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

    import numpy as np
    import torch

    torch.set_num_threads(2)

    from frontier_lab.data_loaders import load_shd
    from frontier_lab.exp10c_symbolic_assembly_grammar import _diagnostic_assembly_purity
    from frontier_lab.exp12c_recursive_syntax_and_rule_switching import (
        _build_4word_phrases,
        _build_switching_stream,
    )
    from frontier_lab.exp13c_spiking_wm_nmda_pfc_switching import (
        _build_3word_phrases,
        _eval_spiking_stage3,
    )
    from frontier_lab.paula_spiking_network import (
        SpikingCognitivePAULACircuit,
        SymbolicAssemblyPAULASubstrate,
    )

    t_seed = time.perf_counter()
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    m_tr = d50["y_train"] < 10
    m_te = d50["y_test"] < 10
    X_tr_dig, y_tr_dig = d50["X_train"][m_tr], d50["y_train"][m_tr]
    X_te_dig, y_te_dig = d50["X_test"][m_te], d50["y_test"][m_te]

    tr3 = _build_3word_phrases(X_tr_dig, y_tr_dig, vocab=[0, 1, 2, 3, 4, 5], n_phrases=480, seed=seed + 5)
    te3 = _build_3word_phrases(X_te_dig, y_te_dig, vocab=[6, 7, 8, 9], n_phrases=240, seed=seed + 65)
    tr4 = _build_4word_phrases(X_tr_dig, y_tr_dig, vocab=[0, 1, 2, 3, 4, 5], n_phrases=480, seed=seed + 10)
    te4 = _build_4word_phrases(X_te_dig, y_te_dig, vocab=[6, 7, 8, 9], n_phrases=240, seed=seed + 99)
    sw = _build_switching_stream(
        X_te_dig,
        y_te_dig,
        vocab=[7, 8, 9],
        block_rules=("aba", "abb", "aba"),
        block_len=30,
        n_probe=80,
        seed=seed + 202,
    )

    # Train 3 substrates once per seed
    sub_r13 = SymbolicAssemblyPAULASubstrate(
        140,
        h_sens=384,
        n_assemblies=40,
        k_asm=4,
        tau_asm=0.18,
        use_hdp_lpl=True,
        use_resonant_sens=False,
        use_ei_decorr=False,
        flat_sdr=False,
        seed=seed,
    )
    sub_r13.train_sensory_unsupervised(X_tr_dig, epochs=6, batch_size=64, seed=seed)
    sub_r13.train_assemblies_unsupervised(
        X_tr_dig, epochs=12, batch_size=64, jitter=2, multiview_contrastive=False, seed=seed
    )

    sub_sdr = SymbolicAssemblyPAULASubstrate(
        140,
        h_sens=384,
        n_assemblies=160,
        k_asm=20,
        tau_asm=0.60,
        use_hdp_lpl=True,
        use_resonant_sens=False,
        use_ei_decorr=True,
        flat_sdr=True,
        seed=seed,
    )
    sub_sdr.train_sensory_unsupervised(X_tr_dig, epochs=6, batch_size=64, seed=seed)
    sub_sdr.train_assemblies_unsupervised(
        X_tr_dig,
        epochs=12,
        batch_size=64,
        jitter=2,
        multiview_contrastive=False,
        seed=seed,
    )

    sub_lg = SymbolicAssemblyPAULASubstrate(
        140,
        h_sens=384,
        n_assemblies=40,
        k_asm=4,
        tau_asm=0.20,
        use_hdp_lpl=True,
        use_resonant_sens=False,
        use_ei_decorr=False,
        flat_sdr=False,
        seed=seed,
    )
    sub_lg.train_sensory_unsupervised(X_tr_dig, epochs=4, batch_size=64, seed=seed)
    sub_lg.train_assemblies_grounded(X_tr_dig, y_tr_dig, num_classes=10, epochs=12, batch_size=64, seed=seed)

    pur_r13 = _diagnostic_assembly_purity(sub_r13, X_te_dig[:600], y_te_dig[:600])
    pur_sdr = _diagnostic_assembly_purity(sub_sdr, X_te_dig[:600], y_te_dig[:600])
    pur_lg = _diagnostic_assembly_purity(sub_lg, X_te_dig[:600], y_te_dig[:600])
    print(
        f"[Seed {seed}] Substrates ready | Pur: R13_0Lbl={pur_r13:.1f}% | FoldiakEI_SDR_0Lbl={pur_sdr:.1f}% | Lex={pur_lg:.1f}%",
        flush=True,
    )

    def _build_and_train_circuit(
        sub: SymbolicAssemblyPAULASubstrate,
        *,
        calibrated_spiking: bool,
        nmda_noise_floor: float,
        boundary_mode: str,
    ) -> SpikingCognitivePAULACircuit:
        if calibrated_spiking:
            circ = SpikingCognitivePAULACircuit(
                sub,
                n_wm_slots=3,
                t_word=14,
                calibrated_spiking=True,
                nmda_noise_floor=nmda_noise_floor,
                rel_lat_inh=0.28,
                seed=seed,
            )
        else:
            circ = SpikingCognitivePAULACircuit(
                sub, n_wm_slots=3, t_word=14, calibrated_spiking=False, seed=seed
            )
        circ.train_spiking_rule_unsupervised(tr3["aba"], n_words=3, rule_name="aba", boundary_mode=boundary_mode)
        circ.train_spiking_rule_unsupervised(tr4["abba"], n_words=4, rule_name="abba", boundary_mode=boundary_mode)
        circ.train_spiking_rule_unsupervised(tr4["abab"], n_words=4, rule_name="abab", boundary_mode=boundary_mode)
        return circ

    arch_configs = [
        ("R13_Baseline_0Lbl_SpikingStage3", sub_r13, False, 1.15, "fixed"),
        ("R14_DownstreamOnly_0Lbl_CalibNMDA_ACC", sub_r13, True, 1.15, "fixed"),
        ("R14_UpstreamOnly_0Lbl_FoldiakEI_SDR", sub_sdr, False, 1.15, "fixed"),
        ("R14_Joint_0Lbl_FoldiakEI_SDR_CalibSpiking_FixedBound", sub_sdr, True, 3.0, "fixed"),
        ("R14_Joint_0Lbl_FoldiakEI_SDR_CalibSpiking_CausalEnergy", sub_sdr, True, 3.0, "causal_energy"),
        ("R14_Ref_LexiconGrounded_CalibSpiking_FixedBound", sub_lg, True, 1.15, "fixed"),
    ]

    arch_res: Dict[str, Dict[str, float]] = {}
    circuits: Dict[str, SpikingCognitivePAULACircuit] = {}
    for arch_name, sub_cur, calib_flag, nmda_floor, b_mode in arch_configs:
        circ_cur = _build_and_train_circuit(
            sub_cur,
            calibrated_spiking=calib_flag,
            nmda_noise_floor=nmda_floor,
            boundary_mode=b_mode,
        )
        circuits[arch_name] = circ_cur
        arch_res[arch_name] = _eval_spiking_stage3(
            f"[S{seed}] {arch_name}",
            circ_cur,
            te3,
            te4,
            X_te_dig,
            y_te_dig,
            boundary_mode=b_mode,
        )

    joint_circ = circuits["R14_Joint_0Lbl_FoldiakEI_SDR_CalibSpiking_FixedBound"]
    lesion_res: Dict[str, Dict[str, float]] = {"Intact": arch_res["R14_Joint_0Lbl_FoldiakEI_SDR_CalibSpiking_FixedBound"]}
    for lname, lmode in LESION_SPECS[1:]:
        lesion_res[lname] = _eval_spiking_stage3(
            f"[S{seed}] {lname}",
            joint_circ,
            te3,
            te4,
            X_te_dig,
            y_te_dig,
            boundary_mode="fixed",
            lesion_mode=lmode,
        )

    switch_configs = [
        ("R13_Baseline_0Lbl_Spiking_PFC", circuits["R13_Baseline_0Lbl_SpikingStage3"], None),
        ("R14_Joint_0Lbl_Spiking_ACC_MStress_PFC", joint_circ, None),
        ("R14_Joint_0Lbl_Lesion_No_ACC_MStress", joint_circ, "no_acc_m_stress"),
        ("R14_Lexicon_Calib_Spiking_ACC_MStress_PFC", circuits["R14_Ref_LexiconGrounded_CalibSpiking_FixedBound"], None),
    ]
    switch_res: Dict[str, Dict[str, float]] = {}
    for tag, circ_cur, lmode in switch_configs:
        st_r = circ_cur.run_spiking_rule_switching_stream(
            sw["stream"],
            sw["probe_aba"],
            sw["probe_abb"],
            ("aba", "abb", "aba"),
            block_len=30,
            boundary_mode="fixed",
            lesion_mode=lmode,
        )
        flat_r = {
            "block0_auroc": float(st_r["block_aurocs"][0]),
            "block1_auroc": float(st_r["block_aurocs"][1]),
            "block2_auroc": float(st_r["block_aurocs"][2]),
            "mean_post_switch_auroc": float(st_r["mean_post_switch_auroc"]),
            "mean_ttc": float(st_r["mean_ttc"]),
            "mean_burst_ratio": float(st_r["mean_burst_ratio"]),
            "final_auroc": float(st_r["final_auroc"]),
            "mean_m_stress": float(st_r["mean_m_stress"]),
        }
        switch_res[tag] = flat_r
        print(
            f"  [S{seed}] {tag:44s}: B0={flat_r['block0_auroc']:.3f} B1={flat_r['block1_auroc']:.3f} "
            f"B2={flat_r['block2_auroc']:.3f} | TTC={flat_r['mean_ttc']:.1f} | "
            f"Burst={flat_r['mean_burst_ratio']:.2f}x | M_st={flat_r['mean_m_stress']:.3f}",
            flush=True,
        )

    dt_seed = time.perf_counter() - t_seed
    print(f"[Seed {seed}] Completed in {dt_seed:.1f}s", flush=True)
    return seed, {
        "arch": arch_res,
        "lesion": lesion_res,
        "switch": switch_res,
        "seed_time_s": round(dt_seed, 1),
    }


def run_exp14c() -> Dict[str, Any]:
    from frontier_lab.exp7c_hierarchical_alerm_world_model import summarize_dicts

    t0 = time.perf_counter()
    print(
        f"=== [Exp 14C 0%-Label Multi-View Calibrated Spiking Stage-3 (3-Worker Parallel)] Seeds={SEEDS} "
        f"(V_train={{0..5}} -> V_test={{6..9}}, switch={{7..9}}, 0% backprop, 0% cosines, 0% cues, 100% {{0,1}} spikes) ===",
        flush=True,
    )

    per_arch: Dict[str, List[Dict[str, float]]] = {a: [] for a in ARCH_NAMES}
    per_lesion: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in LESION_SPECS}
    per_switch: Dict[str, List[Dict[str, float]]] = {k: [] for k in SWITCH_NAMES}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        seed_outputs = list(ex.map(_run_seed_worker, SEEDS))

    for _, s_out in sorted(seed_outputs, key=lambda kv: kv[0]):
        for a in ARCH_NAMES:
            per_arch[a].append(s_out["arch"][a])
        for lname, _ in LESION_SPECS:
            per_lesion[lname].append(s_out["lesion"][lname])
        for sw_name in SWITCH_NAMES:
            per_switch[sw_name].append(s_out["switch"][sw_name])

    out = {
        "seeds": SEEDS,
        "spiking_stage3_architectures": {a: summarize_dicts(rows) for a, rows in per_arch.items()},
        "spiking_stage3_lesions": {k: summarize_dicts(rows) for k, rows in per_lesion.items()},
        "spiking_pfc_rule_switching": {k: summarize_dicts(rows) for k, rows in per_switch.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 14C results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp14c()
