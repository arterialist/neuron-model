"""Experiment 12C: Zero-Shot 4-Word Recursive Syntax (ABBA vs ABAB) & Cue-Free Online PFC Rule-Switching.

100% PAULA+ALERM faithful (0% backprop, 0% external classifiers as model, 0% grammar labels).
Evaluated on 100% UNSEEN SHD test speakers across 3 seeds [11, 23, 44]:

Part 1 — Zero-Shot 4-Word Recursive Center-Embedding (ABBA) vs Cross-Serial (ABAB) vs ABCD:
  - Stage-3 training vocabulary: strictly V_train = {0, 1, 2, 3, 4, 5}.
  - Zero-shot test vocabulary: strictly V_test = {6, 7, 8, 9} with distinct utterances for repeated tokens.
  - Architectures: SymPAULA_0Lbl_HDP_LPL_Unimodal (0% labels anywhere),
    SymPAULA_LexiconGrounded_FixedBound (0% grammar labels), SymPAULA_LexiconGrounded_CausalEnergy (0% oracle boundaries).
  - 6-Way Recursive WM Lesions on LexiconGrounded_FixedBound:
    Intact, Lesion_Discretization, Lesion_WM_Buffer, Lesion_WM_Slot0, Lesion_WM_Slot1, Lesion_IdentityComparator.

Part 2 — Cue-Free Online Streaming PFC Rule-Switching (ABA -> ABB -> ABA, 3 blocks x 40 = 120 trials, 0% switch cues):
  - Stream & held-out probes constructed strictly from unseen held-out digits {7, 8, 9} of unseen speakers.
  - Compares SurpriseGated_PFC (surprise_gated=True) vs Lesion_ACC_SurpriseGate_Rigid (surprise_gated=False)
    on both SymPAULA_0Lbl_HDP_LPL_Unimodal and SymPAULA_LexiconGrounded_FixedBound.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from frontier_lab.data_loaders import load_shd
from frontier_lab.exp10c_symbolic_assembly_grammar import _diagnostic_assembly_purity
from frontier_lab.exp7c_hierarchical_alerm_world_model import summarize_dicts
from frontier_lab.paula_spiking_network import SymbolicAssemblyPAULASubstrate

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp12c_recursive_syntax_and_rule_switching.json"


def _build_4word_phrases(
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

    abba = np.zeros((n_phrases, 4 * T1, C), dtype=np.float32)
    abab = np.zeros((n_phrases, 4 * T1, C), dtype=np.float32)
    abcd = np.zeros((n_phrases, 4 * T1, C), dtype=np.float32)
    v = np.asarray(vocab, dtype=np.int64)
    for i in range(n_phrases):
        if len(v) >= 4:
            a, b, c, d = [int(x) for x in rng.choice(v, size=4, replace=False)]
        else:
            a, b = [int(x) for x in rng.choice(v, size=2, replace=False)]
            c, d = a, b
        a1, a2 = _pick_two(a)
        b1, b2 = _pick_two(b)
        abba[i, :T1] = a1
        abba[i, T1 : 2 * T1] = b1
        abba[i, 2 * T1 : 3 * T1] = b2
        abba[i, 3 * T1 :] = a2

        a3, a4 = _pick_two(a)
        b3, b4 = _pick_two(b)
        abab[i, :T1] = a3
        abab[i, T1 : 2 * T1] = b3
        abab[i, 2 * T1 : 3 * T1] = a4
        abab[i, 3 * T1 :] = b4

        abcd[i, :T1] = _pick(a)
        abcd[i, T1 : 2 * T1] = _pick(b)
        abcd[i, 2 * T1 : 3 * T1] = _pick(c)
        abcd[i, 3 * T1 :] = _pick(d)

    return {"abba": abba, "abab": abab, "abcd": abcd}


def _build_switching_stream(
    X: np.ndarray,
    y: np.ndarray,
    *,
    vocab: List[int],
    block_rules: tuple[str, ...],
    block_len: int,
    n_probe: int,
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

    v = np.asarray(vocab, dtype=np.int64)
    stream = np.zeros((len(block_rules) * block_len, 3 * T1, C), dtype=np.float32)
    t_idx = 0
    for rule in block_rules:
        for _ in range(block_len):
            a, b = [int(x) for x in rng.choice(v, size=2, replace=False)]
            if rule == "aba":
                a1, a2 = _pick_two(a)
                stream[t_idx, :T1] = a1
                stream[t_idx, T1 : 2 * T1] = _pick(b)
                stream[t_idx, 2 * T1 :] = a2
            else:
                b1, b2 = _pick_two(b)
                stream[t_idx, :T1] = _pick(a)
                stream[t_idx, T1 : 2 * T1] = b1
                stream[t_idx, 2 * T1 :] = b2
            t_idx += 1

    p_aba = np.zeros((n_probe, 3 * T1, C), dtype=np.float32)
    p_abb = np.zeros((n_probe, 3 * T1, C), dtype=np.float32)
    for i in range(n_probe):
        a, b = [int(x) for x in rng.choice(v, size=2, replace=False)]
        a1, a2 = _pick_two(a)
        b1, b2 = _pick_two(b)
        p_aba[i, :T1] = a1
        p_aba[i, T1 : 2 * T1] = _pick(b)
        p_aba[i, 2 * T1 :] = a2

        p_abb[i, :T1] = _pick(a)
        p_abb[i, T1 : 2 * T1] = b1
        p_abb[i, 2 * T1 :] = b2

    return {"stream": stream, "probe_aba": p_aba, "probe_abb": p_abb}


def _eval_rec4(
    label: str,
    sub: SymbolicAssemblyPAULASubstrate,
    te4: Dict[str, np.ndarray],
    X_te_dig: np.ndarray,
    y_te_dig: np.ndarray,
    *,
    boundary_mode: str = "fixed",
    lesion_mode: str | None = None,
) -> Dict[str, float]:
    r_cmp = sub.evaluate_recursive_rule_mmn(
        te4["abba"], te4["abab"], rule_name="abba", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    r_abba_d = sub.evaluate_recursive_rule_mmn(
        te4["abba"], te4["abcd"], rule_name="abba", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    r_abab_d = sub.evaluate_recursive_rule_mmn(
        te4["abab"], te4["abcd"], rule_name="abab", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    pur = _diagnostic_assembly_purity(sub, X_te_dig[:600], y_te_dig[:600]) if lesion_mode is None else 0.0
    rec = {
        "zs_abba_vs_abab_auroc": r_cmp["auroc"],
        "zs_abba_vs_abcd_auroc": r_abba_d["auroc"],
        "zs_abab_vs_abcd_auroc": r_abab_d["auroc"],
        "r03_abba": r_cmp["mean_r03_gram"],
        "r03_abab": r_cmp["mean_r03_odd"],
        "r12_abba": r_cmp["mean_r12_gram"],
        "r13_abab": r_cmp["mean_r13_odd"],
        "assembly_purity_pct": pur,
    }
    print(
        f"  {label:38s}: ABBA_vs_ABAB={rec['zs_abba_vs_abab_auroc']:.3f} | "
        f"ABBA_vs_ABCD={rec['zs_abba_vs_abcd_auroc']:.3f} | "
        f"ABAB_vs_ABCD={rec['zs_abab_vs_abcd_auroc']:.3f} | "
        f"r03={rec['r03_abba']:.2f}/{rec['r03_abab']:.2f} r12={rec['r12_abba']:.2f} | Pur={pur:.1f}%",
        flush=True,
    )
    return rec


def run_exp12c() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    m_tr = d50["y_train"] < 10
    m_te = d50["y_test"] < 10
    X_tr_dig, y_tr_dig = d50["X_train"][m_tr], d50["y_train"][m_tr]
    X_te_dig, y_te_dig = d50["X_test"][m_te], d50["y_test"][m_te]

    archs = [
        "SymPAULA_0Lbl_HDP_LPL_Unimodal",
        "SymPAULA_LexiconGrounded_FixedBound",
        "SymPAULA_LexiconGrounded_CausalEnergy",
    ]
    lesion_names = [
        "Intact",
        "Lesion_Discretization",
        "Lesion_WM_Buffer",
        "Lesion_WM_Slot0",
        "Lesion_WM_Slot1",
        "Lesion_IdentityComparator",
    ]
    per_arch: Dict[str, List[Dict[str, float]]] = {a: [] for a in archs}
    per_lesion: Dict[str, List[Dict[str, float]]] = {k: [] for k in lesion_names}
    per_switch: Dict[str, List[Dict[str, float]]] = {
        "0Lbl_SurpriseGated_PFC": [],
        "0Lbl_Lesion_ACC_Rigid": [],
        "Lexicon_SurpriseGated_PFC": [],
        "Lexicon_Lesion_ACC_Rigid": [],
    }

    print(
        f"=== [Exp 12C Zero-Shot 4-Word Recursive Syntax & Online PFC Rule-Switching] "
        f"Seeds={SEEDS} (V_train={{0..5}} -> V_test={{6..9}}, switch_vocab={{7..9}}, 0% backprop, 0% cues) ===",
        flush=True,
    )
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        tr4 = _build_4word_phrases(X_tr_dig, y_tr_dig, vocab=[0, 1, 2, 3, 4, 5], n_phrases=1200, seed=s + 10)
        te4 = _build_4word_phrases(X_te_dig, y_te_dig, vocab=[6, 7, 8, 9], n_phrases=450, seed=s + 99)
        sw = _build_switching_stream(
            X_te_dig,
            y_te_dig,
            vocab=[7, 8, 9],
            block_rules=("aba", "abb", "aba"),
            block_len=40,
            n_probe=180,
            seed=s + 202,
        )

        # 1. Pure 0%-label HDP-LPL Unimodal SymPAULA
        sub_u = SymbolicAssemblyPAULASubstrate(140, h_sens=384, n_assemblies=40, k_asm=4, tau_asm=0.18, use_hdp_lpl=True, seed=s)
        sub_u.train_sensory_unsupervised(X_tr_dig, epochs=6, batch_size=64, seed=s)
        sub_u.train_assemblies_unsupervised(X_tr_dig, epochs=12, batch_size=64, jitter=2, seed=s)
        sub_u.train_recursive_rule_unsupervised(tr4["abba"], rule_name="abba", boundary_mode="fixed")
        sub_u.train_recursive_rule_unsupervised(tr4["abab"], rule_name="abab", boundary_mode="fixed")
        per_arch["SymPAULA_0Lbl_HDP_LPL_Unimodal"].append(
            _eval_rec4("SymPAULA_0Lbl_HDP_LPL_Unimodal", sub_u, te4, X_te_dig, y_te_dig, boundary_mode="fixed")
        )

        # 2. Lexicon-Grounded Fixed Boundary SymPAULA (0% grammar labels)
        sub_lg = SymbolicAssemblyPAULASubstrate(140, h_sens=384, n_assemblies=40, k_asm=4, tau_asm=0.20, use_hdp_lpl=True, seed=s)
        sub_lg.train_sensory_unsupervised(X_tr_dig, epochs=4, batch_size=64, seed=s)
        sub_lg.train_assemblies_grounded(X_tr_dig, y_tr_dig, num_classes=10, epochs=12, batch_size=64, seed=s)
        sub_lg.train_recursive_rule_unsupervised(tr4["abba"], rule_name="abba", boundary_mode="fixed")
        sub_lg.train_recursive_rule_unsupervised(tr4["abab"], rule_name="abab", boundary_mode="fixed")
        rec_lg = _eval_rec4("SymPAULA_LexiconGrounded_FixedBound", sub_lg, te4, X_te_dig, y_te_dig, boundary_mode="fixed")
        per_arch["SymPAULA_LexiconGrounded_FixedBound"].append(rec_lg)
        per_lesion["Intact"].append(rec_lg)
        for lname, lmode in (
            ("Lesion_Discretization", "no_discretize"),
            ("Lesion_WM_Buffer", "no_wm"),
            ("Lesion_WM_Slot0", "no_wm_slot0"),
            ("Lesion_WM_Slot1", "no_wm_slot1"),
            ("Lesion_IdentityComparator", "no_rel"),
        ):
            per_lesion[lname].append(
                _eval_rec4(f"  {lname}", sub_lg, te4, X_te_dig, y_te_dig, boundary_mode="fixed", lesion_mode=lmode)
            )

        # 3. Lexicon-Grounded Causal Energy Boundaries (0% oracle word boundaries)
        sub_lg.train_recursive_rule_unsupervised(tr4["abba"], rule_name="abba", boundary_mode="causal_energy")
        sub_lg.train_recursive_rule_unsupervised(tr4["abab"], rule_name="abab", boundary_mode="causal_energy")
        per_arch["SymPAULA_LexiconGrounded_CausalEnergy"].append(
            _eval_rec4("SymPAULA_LexiconGrounded_CausalEnergy", sub_lg, te4, X_te_dig, y_te_dig, boundary_mode="causal_energy")
        )

        # Part 2: Online Cue-Free PFC Rule-Switching (ABA -> ABB -> ABA)
        for tag, mod, gated in (
            ("0Lbl_SurpriseGated_PFC", sub_u, True),
            ("0Lbl_Lesion_ACC_Rigid", sub_u, False),
            ("Lexicon_SurpriseGated_PFC", sub_lg, True),
            ("Lexicon_Lesion_ACC_Rigid", sub_lg, False),
        ):
            st_r = mod.run_online_rule_switching_stream(
                sw["stream"],
                sw["probe_aba"],
                sw["probe_abb"],
                ("aba", "abb", "aba"),
                block_len=40,
                surprise_gated=gated,
                alpha_slow=0.03,
                alpha_fast=0.40,
                stress_thresh=0.18 if mod is sub_u else 0.22,
                boundary_mode="fixed",
            )
            flat_r = {
                "block0_auroc": float(st_r["block_aurocs"][0]),
                "block1_auroc": float(st_r["block_aurocs"][1]),
                "block2_auroc": float(st_r["block_aurocs"][2]),
                "mean_post_switch_auroc": float(st_r["mean_post_switch_auroc"]),
                "mean_ttc": float(st_r["mean_ttc"]),
                "mean_burst_ratio": float(st_r["mean_burst_ratio"]),
                "final_auroc": float(st_r["final_auroc"]),
            }
            per_switch[tag].append(flat_r)
            print(
                f"  {tag:38s}: B0={flat_r['block0_auroc']:.3f} B1={flat_r['block1_auroc']:.3f} B2={flat_r['block2_auroc']:.3f} | "
                f"TTC={flat_r['mean_ttc']:.1f} | Burst={flat_r['mean_burst_ratio']:.2f}x",
                flush=True,
            )

    out = {
        "seeds": SEEDS,
        "recursive_4word_architectures": {a: summarize_dicts(rows) for a, rows in per_arch.items()},
        "recursive_4word_lesions": {k: summarize_dicts(rows) for k, rows in per_lesion.items()},
        "online_pfc_rule_switching": {k: summarize_dicts(rows) for k, rows in per_switch.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 12C results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp12c()
