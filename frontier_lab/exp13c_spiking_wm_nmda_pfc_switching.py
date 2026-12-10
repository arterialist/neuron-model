"""Experiment 13C: 100% Spiking Stage-3 PAULA Working Memory + NMDA Coincidence + M_stress Rule Switching.

100% PAULA+ALERM faithful:
  - 0% backpropagation / autograd
  - 0% analytical slot-cosine comparators in Stage 3
  - 0% explicit Python word-slot slicing in Stage 3 (continuous {0,1} assembly + onset spike streams only)
  - 0% `if m_stress > thresh:` rule-switching branches (smooth PAULA M_stress + spiking PFC attractors)
  - 0% grammar labels & 0% external rule-switch cues

Evaluated on real SHD spoken digits of unseen test speakers across 3 seeds [11, 23, 44]:
  Part 1: Zero-Shot 3-Word (ABA vs ABB) & 4-Word Recursive (ABBA vs ABAB vs ABCD)
    - Stage-3 training vocabulary: V_train = {0, 1, 2, 3, 4, 5}.
    - Zero-shot test vocabulary: V_test  = {6, 7, 8, 9} with distinct utterances for repeated words.
    - Architectures: SpikingStage3_0Lbl_HDP_LPL_Unimodal (0% labels anywhere),
      SpikingStage3_LexiconGrounded_FixedBound, SpikingStage3_LexiconGrounded_CausalEnergy.
    - 6-Way Spiking Biophysical Lesions: Intact, Lesion_WM_Buffer (no_wm), Lesion_WM_Slot0,
      Lesion_WM_Slot1, Lesion_NMDA_Coincidence (no_nmda_coinc), Lesion_RelationalPool (no_rel).
  Part 2: Cue-Free Spiking PFC Attractor Rule-Switching (ABA -> ABB -> ABA, 30 trials/block, {7, 8, 9}):
    - Compares Intact Spiking ACC->M_stress->PFC vs Lesion_No_ACC_M_Stress on both 0Lbl and Lexicon.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from frontier_lab.data_loaders import load_shd
from frontier_lab.exp10c_symbolic_assembly_grammar import _diagnostic_assembly_purity
from frontier_lab.exp12c_recursive_syntax_and_rule_switching import (
    _build_4word_phrases,
    _build_switching_stream,
)
from frontier_lab.exp7c_hierarchical_alerm_world_model import summarize_dicts
from frontier_lab.paula_spiking_network import (
    SpikingCognitivePAULACircuit,
    SymbolicAssemblyPAULASubstrate,
)

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp13c_spiking_wm_nmda_pfc_switching.json"


def _build_3word_phrases(
    X: np.ndarray,
    y: np.ndarray,
    *,
    vocab: List[int],
    n_phrases: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    by_digit = [np.flatnonzero(y == d) for d in range(10)]
    T1, C = int(X.shape[1]), int(X.shape[2])

    def _pick_two(d: int) -> tuple[np.ndarray, np.ndarray]:
        pool = by_digit[d]
        if len(pool) >= 2:
            i1, i2 = rng.choice(pool, size=2, replace=False)
            return X[int(i1)], X[int(i2)]
        return X[int(pool[0])], X[int(pool[0])]

    def _pick(d: int) -> np.ndarray:
        return X[int(rng.choice(by_digit[d]))]

    aba = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    abb = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    v = np.asarray(vocab, dtype=np.int64)
    for i in range(n_phrases):
        a, b = [int(x) for x in rng.choice(v, size=2, replace=False)]
        a1, a2 = _pick_two(a)
        b1, b2 = _pick_two(b)
        aba[i, :T1] = a1
        aba[i, T1 : 2 * T1] = _pick(b)
        aba[i, 2 * T1 :] = a2

        abb[i, :T1] = _pick(a)
        abb[i, T1 : 2 * T1] = b1
        abb[i, 2 * T1 :] = b2
    return {"aba": aba, "abb": abb}


def _eval_spiking_stage3(
    label: str,
    circ: SpikingCognitivePAULACircuit,
    te3: Dict[str, np.ndarray],
    te4: Dict[str, np.ndarray],
    X_te_dig: np.ndarray,
    y_te_dig: np.ndarray,
    *,
    boundary_mode: str = "fixed",
    lesion_mode: str | None = None,
) -> Dict[str, float]:
    r3 = circ.evaluate_spiking_rule_mmn(
        te3["aba"], te3["abb"], n_words=3, rule_name="aba", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    r4_cmp = circ.evaluate_spiking_rule_mmn(
        te4["abba"], te4["abab"], n_words=4, rule_name="abba", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    r4_abba_d = circ.evaluate_spiking_rule_mmn(
        te4["abba"], te4["abcd"], n_words=4, rule_name="abba", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    r4_abab_d = circ.evaluate_spiking_rule_mmn(
        te4["abab"], te4["abcd"], n_words=4, rule_name="abab", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    pur = _diagnostic_assembly_purity(circ.substrate, X_te_dig[:600], y_te_dig[:600]) if lesion_mode is None else 0.0
    rec = {
        "zs_aba_vs_abb_auroc": r3["auroc"],
        "zs_abba_vs_abab_auroc": r4_cmp["auroc"],
        "zs_abba_vs_abcd_auroc": r4_abba_d["auroc"],
        "zs_abab_vs_abcd_auroc": r4_abab_d["auroc"],
        "acc_spikes_abba": r4_cmp["mean_acc_spikes_gram"],
        "acc_spikes_abab": r4_cmp["mean_acc_spikes_odd"],
        "r03_abba": r4_cmp.get("r03_gram", 0.0),
        "r03_abab": r4_cmp.get("r03_odd", 0.0),
        "r12_abba": r4_cmp["r12_gram"],
        "r13_abab": r4_cmp.get("r13_odd", 0.0),
        "assembly_purity_pct": pur,
    }
    print(
        f"  {label:40s}: ABA_vs_ABB={rec['zs_aba_vs_abb_auroc']:.3f} | "
        f"ABBA_vs_ABAB={rec['zs_abba_vs_abab_auroc']:.3f} | "
        f"ABBA_vs_ABCD={rec['zs_abba_vs_abcd_auroc']:.3f} | "
        f"ABAB_vs_ABCD={rec['zs_abab_vs_abcd_auroc']:.3f} | "
        f"ACCsp={rec['acc_spikes_abba']:.1f}/{rec['acc_spikes_abab']:.1f} | Pur={pur:.1f}%",
        flush=True,
    )
    return rec


def run_exp13c() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    m_tr = d50["y_train"] < 10
    m_te = d50["y_test"] < 10
    X_tr_dig, y_tr_dig = d50["X_train"][m_tr], d50["y_train"][m_tr]
    X_te_dig, y_te_dig = d50["X_test"][m_te], d50["y_test"][m_te]

    archs = [
        "SpikingStage3_0Lbl_HDP_LPL_Unimodal",
        "SpikingStage3_LexiconGrounded_FixedBound",
        "SpikingStage3_LexiconGrounded_CausalEnergy",
    ]
    lesion_names = [
        "Intact",
        "Lesion_WM_Buffer",
        "Lesion_WM_Slot0",
        "Lesion_WM_Slot1",
        "Lesion_NMDA_Coincidence",
        "Lesion_RelationalPool",
    ]
    per_arch: Dict[str, List[Dict[str, float]]] = {a: [] for a in archs}
    per_lesion: Dict[str, List[Dict[str, float]]] = {k: [] for k in lesion_names}
    per_switch: Dict[str, List[Dict[str, float]]] = {
        "0Lbl_Spiking_ACC_MStress_PFC": [],
        "0Lbl_Lesion_No_ACC_MStress": [],
        "Lexicon_Spiking_ACC_MStress_PFC": [],
        "Lexicon_Lesion_No_ACC_MStress": [],
    }

    print(
        f"=== [Exp 13C 100% Spiking Stage-3 WM + NMDA + M_stress Rule Switching] "
        f"Seeds={SEEDS} (V_train={{0..5}} -> V_test={{6..9}}, switch_vocab={{7..9}}, 0% backprop, 0% cosines, 0% cues) ===",
        flush=True,
    )
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        tr3 = _build_3word_phrases(X_tr_dig, y_tr_dig, vocab=[0, 1, 2, 3, 4, 5], n_phrases=480, seed=s + 5)
        te3 = _build_3word_phrases(X_te_dig, y_te_dig, vocab=[6, 7, 8, 9], n_phrases=240, seed=s + 65)
        tr4 = _build_4word_phrases(X_tr_dig, y_tr_dig, vocab=[0, 1, 2, 3, 4, 5], n_phrases=480, seed=s + 10)
        te4 = _build_4word_phrases(X_te_dig, y_te_dig, vocab=[6, 7, 8, 9], n_phrases=240, seed=s + 99)
        sw = _build_switching_stream(
            X_te_dig,
            y_te_dig,
            vocab=[7, 8, 9],
            block_rules=("aba", "abb", "aba"),
            block_len=30,
            n_probe=80,
            seed=s + 202,
        )

        # 1. Pure 0%-label HDP-LPL Unimodal SymPAULA -> Spiking Stage 3
        sub_u = SymbolicAssemblyPAULASubstrate(140, h_sens=384, n_assemblies=40, k_asm=4, tau_asm=0.18, use_hdp_lpl=True, seed=s)
        sub_u.train_sensory_unsupervised(X_tr_dig, epochs=6, batch_size=64, seed=s)
        sub_u.train_assemblies_unsupervised(X_tr_dig, epochs=12, batch_size=64, jitter=2, seed=s)
        circ_u = SpikingCognitivePAULACircuit(sub_u, n_wm_slots=3, t_word=14, seed=s)
        circ_u.train_spiking_rule_unsupervised(tr3["aba"], n_words=3, rule_name="aba", boundary_mode="fixed")
        circ_u.train_spiking_rule_unsupervised(tr4["abba"], n_words=4, rule_name="abba", boundary_mode="fixed")
        circ_u.train_spiking_rule_unsupervised(tr4["abab"], n_words=4, rule_name="abab", boundary_mode="fixed")
        per_arch["SpikingStage3_0Lbl_HDP_LPL_Unimodal"].append(
            _eval_spiking_stage3("SpikingStage3_0Lbl_HDP_LPL_Unimodal", circ_u, te3, te4, X_te_dig, y_te_dig, boundary_mode="fixed")
        )

        # 2. Lexicon-Grounded Fixed Boundary -> Spiking Stage 3
        sub_lg = SymbolicAssemblyPAULASubstrate(140, h_sens=384, n_assemblies=40, k_asm=4, tau_asm=0.20, use_hdp_lpl=True, seed=s)
        sub_lg.train_sensory_unsupervised(X_tr_dig, epochs=4, batch_size=64, seed=s)
        sub_lg.train_assemblies_grounded(X_tr_dig, y_tr_dig, num_classes=10, epochs=12, batch_size=64, seed=s)
        circ_lg = SpikingCognitivePAULACircuit(sub_lg, n_wm_slots=3, t_word=14, seed=s)
        circ_lg.train_spiking_rule_unsupervised(tr3["aba"], n_words=3, rule_name="aba", boundary_mode="fixed")
        circ_lg.train_spiking_rule_unsupervised(tr4["abba"], n_words=4, rule_name="abba", boundary_mode="fixed")
        circ_lg.train_spiking_rule_unsupervised(tr4["abab"], n_words=4, rule_name="abab", boundary_mode="fixed")
        rec_lg = _eval_spiking_stage3(
            "SpikingStage3_LexiconGrounded_FixedBound", circ_lg, te3, te4, X_te_dig, y_te_dig, boundary_mode="fixed"
        )
        per_arch["SpikingStage3_LexiconGrounded_FixedBound"].append(rec_lg)
        per_lesion["Intact"].append(rec_lg)
        for lname, lmode in (
            ("Lesion_WM_Buffer", "no_wm"),
            ("Lesion_WM_Slot0", "no_wm_slot0"),
            ("Lesion_WM_Slot1", "no_wm_slot1"),
            ("Lesion_NMDA_Coincidence", "no_nmda_coinc"),
            ("Lesion_RelationalPool", "no_rel"),
        ):
            per_lesion[lname].append(
                _eval_spiking_stage3(f"  {lname}", circ_lg, te3, te4, X_te_dig, y_te_dig, boundary_mode="fixed", lesion_mode=lmode)
            )

        # 3. Lexicon-Grounded Causal Energy Boundaries -> Spiking Stage 3
        circ_ce = SpikingCognitivePAULACircuit(sub_lg, n_wm_slots=3, t_word=14, seed=s)
        circ_ce.train_spiking_rule_unsupervised(tr3["aba"], n_words=3, rule_name="aba", boundary_mode="causal_energy")
        circ_ce.train_spiking_rule_unsupervised(tr4["abba"], n_words=4, rule_name="abba", boundary_mode="causal_energy")
        circ_ce.train_spiking_rule_unsupervised(tr4["abab"], n_words=4, rule_name="abab", boundary_mode="causal_energy")
        per_arch["SpikingStage3_LexiconGrounded_CausalEnergy"].append(
            _eval_spiking_stage3(
                "SpikingStage3_LexiconGrounded_CausalEnergy", circ_ce, te3, te4, X_te_dig, y_te_dig, boundary_mode="causal_energy"
            )
        )

        # Part 2: 100% Spiking Cue-Free PFC Rule Switching (ABA -> ABB -> ABA)
        for tag, circ_cur, lmode in (
            ("0Lbl_Spiking_ACC_MStress_PFC", circ_u, None),
            ("0Lbl_Lesion_No_ACC_MStress", circ_u, "no_acc_m_stress"),
            ("Lexicon_Spiking_ACC_MStress_PFC", circ_lg, None),
            ("Lexicon_Lesion_No_ACC_MStress", circ_lg, "no_acc_m_stress"),
        ):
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
            per_switch[tag].append(flat_r)
            print(
                f"  {tag:40s}: B0={flat_r['block0_auroc']:.3f} B1={flat_r['block1_auroc']:.3f} B2={flat_r['block2_auroc']:.3f} | "
                f"TTC={flat_r['mean_ttc']:.1f} | Burst={flat_r['mean_burst_ratio']:.2f}x | M_st={flat_r['mean_m_stress']:.3f}",
                flush=True,
            )

    out = {
        "seeds": SEEDS,
        "spiking_stage3_architectures": {a: summarize_dicts(rows) for a, rows in per_arch.items()},
        "spiking_stage3_lesions": {k: summarize_dicts(rows) for k, rows in per_lesion.items()},
        "spiking_pfc_rule_switching": {k: summarize_dicts(rows) for k, rows in per_switch.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 13C Spiking Stage-3 results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp13c()
