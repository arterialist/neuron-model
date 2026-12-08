"""Experiment 10C: Macro-Architectural 3-Stage Symbolic Assembly Grammar & 4-Way Double Dissociation.

100% PAULA+ALERM faithful (0% backprop, 0% external classifiers as model, 0% grammar labels).
Tests whether collapsing continuous speaker-varying acoustics into sparse discrete cell-assembly
attractors (`L_sym`) + a dual-slot persistent Working-Memory & Conjunctive Merge circuit (`L_wm`, `L_merge`)
breaks through Round 9's ~0.50 AUROC ceiling on unseen-speaker compositional grammar:

4 Tasks on UNSEEN SHD Test Speakers (3 seeds [11, 23, 44]):
  1. Sensory Deviant MMN (T=50): local mid-utterance time-reversed segment (std vs dev).
  2. Bigram Grammar (T=100, 2 words): A -> B=(A+1)%10 vs oddball A' -> C (diffcue).
  3. Non-Adjacent Working-Memory (T=150, 3 words): A -> D -> B=(A+1)%10 vs oddball A' -> D' -> C.
  4. Conjunctive Trigram Merge (T=150, 3 words): A -> B -> C=(A+B)%10 vs oddball A' -> B' -> C'.

5 Architectures + Full Causal Circuit Lesions:
  - Round9_Continuous_ApicalPC (continuous trajectory baseline)
  - SymPAULA_0Lbl_Unimodal_kWTA (0% digit labels, 0% visual)
  - SymPAULA_0Lbl_CrossModalGrounded (0% digit labels; paired A+V hub -> audio-only Stage 2/3)
  - SymPAULA_LexiconGrounded_FixedBound (isolated word lexicon, 0% grammar labels)
  - SymPAULA_LexiconGrounded_CausalEnergy (causal acoustic envelope boundary detection)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from frontier_lab.data_loaders import load_av_digits, load_shd
from frontier_lab.exp7c_hierarchical_alerm_world_model import _train_substrate, compute_auroc, summarize_dicts
from frontier_lab.exp7d_crossmodal_alerm_binding import _train_crossmodal
from frontier_lab.exp9c_apical_pc_double_dissociation import _build_sensory_deviants
from frontier_lab.paula_spiking_network import (
    CrossModalPAULASubstrate,
    DeepPAULAPredictiveSubstrate,
    SymbolicAssemblyPAULASubstrate,
)

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp10c_symbolic_assembly_grammar.json"


def _build_3task_phrases(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_gram: int,
    seed: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Construct unseen-speaker Bigram, Non-Adjacent WM, and Conjunctive Merge test phrases (digits 0..9)."""
    rng = np.random.default_rng(seed)
    by_digit = [np.flatnonzero(y == d) for d in range(10)]
    T1 = X.shape[1]
    C = X.shape[2]

    def _pick(d: int) -> np.ndarray:
        return X[int(rng.choice(by_digit[d]))]

    # 1. Bigram: A -> (A+1)%10
    bi_g = np.zeros((n_gram, 2 * T1, C), dtype=np.float32)
    bi_o = np.zeros((n_gram, 2 * T1, C), dtype=np.float32)
    # 2. Non-Adjacent WM: A -> D -> (A+1)%10
    na_g = np.zeros((n_gram, 3 * T1, C), dtype=np.float32)
    na_o = np.zeros((n_gram, 3 * T1, C), dtype=np.float32)
    # 3. Conjunctive Merge: A -> B -> (A+B)%10
    mg_g = np.zeros((n_gram, 3 * T1, C), dtype=np.float32)
    mg_o = np.zeros((n_gram, 3 * T1, C), dtype=np.float32)

    for i in range(n_gram):
        a = i % 10
        b = (a + 1) % 10
        c_odd = (a + int(rng.integers(2, 10))) % 10
        a2 = int(rng.integers(0, 10))
        d1 = int(rng.integers(0, 10))
        d2 = int(rng.integers(0, 10))
        b_mg = (i // 10) % 10
        c_mg = (a + b_mg) % 10
        c_mg_odd = (a + b_mg + int(rng.integers(1, 10))) % 10

        bi_g[i, :T1] = _pick(a)
        bi_g[i, T1:] = _pick(b)
        bi_o[i, :T1] = _pick(a2)
        bi_o[i, T1:] = _pick((a2 + int(rng.integers(2, 10))) % 10)

        na_g[i, :T1] = _pick(a)
        na_g[i, T1 : 2 * T1] = _pick(d1)
        na_g[i, 2 * T1 :] = _pick(b)
        na_o[i, :T1] = _pick(a2)
        na_o[i, T1 : 2 * T1] = _pick(d2)
        na_o[i, 2 * T1 :] = _pick(c_odd)

        mg_g[i, :T1] = _pick(a)
        mg_g[i, T1 : 2 * T1] = _pick(b_mg)
        mg_g[i, 2 * T1 :] = _pick(c_mg)
        a_m2 = int(rng.integers(0, 10))
        b_m2 = int(rng.integers(0, 10))
        c_m2_odd = (a_m2 + b_m2 + int(rng.integers(1, 10))) % 10
        mg_o[i, :T1] = _pick(a_m2)
        mg_o[i, T1 : 2 * T1] = _pick(b_m2)
        mg_o[i, 2 * T1 :] = _pick(c_m2_odd)

    p = rng.permutation(n_gram)
    return {
        "bigram": {"gram": bi_g[p], "odd": bi_o[p]},
        "nonadj": {"gram": na_g[p], "odd": na_o[p]},
        "merge": {"gram": mg_g[p], "odd": mg_o[p]},
    }


def _diagnostic_assembly_purity(sub: SymbolicAssemblyPAULASubstrate, X_te: np.ndarray, y_te: np.ndarray) -> float:
    """Diagnostic-only check: fraction of unseen test words matching each winning assembly's dominant digit."""
    S_te = sub.encode_sequence_assemblies(X_te, n_words=1, batch_size=64)[0].cpu().numpy()
    top_u = S_te.argmax(axis=1)
    correct = 0
    for u in range(sub.n_assemblies):
        idx = np.flatnonzero(top_u == u)
        if len(idx) == 0:
            continue
        counts = np.bincount(y_te[idx], minlength=10)
        correct += int(counts.max())
    return float(correct / max(1, len(y_te)) * 100.0)


def _eval_symbolic_suite(
    label: str,
    sub: SymbolicAssemblyPAULASubstrate,
    sens_te: Dict[str, np.ndarray],
    ph_te: Dict[str, Dict[str, np.ndarray]],
    X_te_dig: np.ndarray,
    y_te_dig: np.ndarray,
    *,
    boundary_mode: str = "fixed",
    lesion_mode: str | None = None,
) -> Dict[str, float]:
    sens_auroc = sub.evaluate_sensory_deviant_mmn(sens_te["std"], sens_te["dev"], lesion_mode=lesion_mode)
    r_bi = sub.evaluate_grammar_mmn(
        ph_te["bigram"]["gram"], ph_te["bigram"]["odd"], n_words=2, task_type="bigram", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    r_na = sub.evaluate_grammar_mmn(
        ph_te["nonadj"]["gram"], ph_te["nonadj"]["odd"], n_words=3, task_type="nonadj", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    r_mg = sub.evaluate_grammar_mmn(
        ph_te["merge"]["gram"], ph_te["merge"]["odd"], n_words=3, task_type="merge", boundary_mode=boundary_mode, lesion_mode=lesion_mode
    )
    purity = _diagnostic_assembly_purity(sub, X_te_dig[:600], y_te_dig[:600]) if lesion_mode is None else 0.0
    rec = {
        "sens_deviant_auroc": sens_auroc,
        "bigram_auroc": r_bi["auroc"],
        "bigram_cos_gram": r_bi["mean_cos_gram"],
        "bigram_cos_odd": r_bi["mean_cos_odd"],
        "nonadj_auroc": r_na["auroc"],
        "nonadj_cos_gram": r_na["mean_cos_gram"],
        "nonadj_cos_odd": r_na["mean_cos_odd"],
        "merge_auroc": r_mg["auroc"],
        "merge_cos_gram": r_mg["mean_cos_gram"],
        "merge_cos_odd": r_mg["mean_cos_odd"],
        "assembly_purity_pct": purity,
    }
    print(
        f"  {label:38s}: Sens={sens_auroc:.3f} | Bigram={r_bi['auroc']:.3f} | "
        f"NonAdj={r_na['auroc']:.3f} | Merge={r_mg['auroc']:.3f} | Pur={purity:.1f}%",
        flush=True,
    )
    return rec


def run_exp10c() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    m_tr = d50["y_train"] < 10
    m_te = d50["y_test"] < 10
    X_tr_dig, y_tr_dig = d50["X_train"][m_tr], d50["y_train"][m_tr]
    X_te_dig, y_te_dig = d50["X_test"][m_te], d50["y_test"][m_te]

    d_av = load_av_digits(n_bins=50, n_audio_channels=140, mnist_pool=2, seed=11)

    archs = [
        "Round9_Continuous_ApicalPC",
        "SymPAULA_0Lbl_Unimodal_kWTA",
        "SymPAULA_0Lbl_CrossModalGrounded",
        "SymPAULA_LexiconGrounded_FixedBound",
        "SymPAULA_LexiconGrounded_CausalEnergy",
    ]
    lesion_names = [
        "Intact",
        "Lesion_Discretization",
        "Lesion_WM_Buffer",
        "Lesion_WM_CtxSlot",
        "Lesion_Merge",
        "Lesion_TransPlasticity",
    ]
    per_arch: Dict[str, List[Dict[str, float]]] = {a: [] for a in archs}
    per_lesion: Dict[str, List[Dict[str, float]]] = {k: [] for k in lesion_names}
    per_cm_lesion: Dict[str, List[Dict[str, float]]] = {"Intact": [], "Lesion_WM_Buffer": []}

    print(
        f"=== [Exp 10C Macro-Symbolic Grammar & 4-Way Double Dissociation] Seeds={SEEDS} "
        f"(test_digits={len(X_te_dig)} unseen speakers, 0% backprop, 0% grammar labels) ===",
        flush=True,
    )
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        sens_te = _build_sensory_deviants(X_te_dig[:400])
        ph_tr = _build_3task_phrases(X_tr_dig, y_tr_dig, n_gram=1600, seed=s + 10)
        ph_te = _build_3task_phrases(X_te_dig, y_te_dig, n_gram=500, seed=s + 99)

        # 1. Round 9 Continuous Baseline
        sub_r9 = DeepPAULAPredictiveSubstrate(
            140,
            h1_dim=256,
            h2_dim=192,
            horizons=(1, 3, 5),
            eta_pred=0.025,
            z1_decay=0.45,
            z2_decay=0.90,
            top_down_enabled=True,
            td_feedback_gain=0.35,
            use_hierarchy=True,
            n_branches=2,
            dendritic_nonlin="bipolar_nmda",
            dendritic_decay=0.30,
            apical_pc_mode=True,
            gram_lag=44,
            apical_burst_gain=0.25,
            td_imag_gain=0.45,
            seed=s,
        )
        _train_substrate(sub_r9, ph_tr["bigram"]["gram"][:1200], epochs=6, batch_size=32, seed=s)
        _train_substrate(sub_r9, ph_tr["nonadj"]["gram"][:900], epochs=4, batch_size=32, seed=s + 1)
        st_s0 = sub_r9.compute_surprise_trace(sens_te["std"], batch_size=32)
        st_s1 = sub_r9.compute_surprise_trace(sens_te["dev"], batch_size=32)
        sens_r9 = compute_auroc(st_s1["apical_mmn_mse"][:, 21:42].mean(axis=1), st_s0["apical_mmn_mse"][:, 21:42].mean(axis=1))
        t_bi_g = sub_r9.compute_surprise_trace(ph_te["bigram"]["gram"], batch_size=32)
        t_bi_o = sub_r9.compute_surprise_trace(ph_te["bigram"]["odd"], batch_size=32)
        bi_r9 = compute_auroc(t_bi_o["apical_mmn_cos"][:, 55:90].mean(axis=1), t_bi_g["apical_mmn_cos"][:, 55:90].mean(axis=1))
        t_na_g = sub_r9.compute_surprise_trace(ph_te["nonadj"]["gram"], batch_size=32)
        t_na_o = sub_r9.compute_surprise_trace(ph_te["nonadj"]["odd"], batch_size=32)
        na_r9 = compute_auroc(t_na_o["l2_gram_mmn_cos"][:, 105:142].mean(axis=1), t_na_g["l2_gram_mmn_cos"][:, 105:142].mean(axis=1))
        t_mg_g = sub_r9.compute_surprise_trace(ph_te["merge"]["gram"], batch_size=32)
        t_mg_o = sub_r9.compute_surprise_trace(ph_te["merge"]["odd"], batch_size=32)
        mg_r9 = compute_auroc(t_mg_o["l2_gram_mmn_cos"][:, 105:142].mean(axis=1), t_mg_g["l2_gram_mmn_cos"][:, 105:142].mean(axis=1))
        rec_r9 = {
            "sens_deviant_auroc": sens_r9,
            "bigram_auroc": bi_r9,
            "nonadj_auroc": na_r9,
            "merge_auroc": mg_r9,
            "assembly_purity_pct": 0.0,
        }
        per_arch["Round9_Continuous_ApicalPC"].append(rec_r9)
        print(f"  {'Round9_Continuous_ApicalPC':38s}: Sens={sens_r9:.3f} | Bigram={bi_r9:.3f} | NonAdj={na_r9:.3f} | Merge={mg_r9:.3f}", flush=True)

        # 2. Pure 0%-label Unimodal SymPAULA
        sub_u = SymbolicAssemblyPAULASubstrate(140, h_sens=384, n_assemblies=40, k_asm=4, tau_asm=0.18, seed=s)
        sub_u.train_sensory_unsupervised(X_tr_dig, epochs=5, batch_size=64, seed=s)
        sub_u.train_assemblies_unsupervised(X_tr_dig, epochs=10, batch_size=64, jitter=2, seed=s)
        sub_u.train_grammar_sequence_unsupervised(ph_tr["bigram"]["gram"], n_words=2, epochs=12, batch_size=32, update_branches=("adj",), seed=s)
        sub_u.train_grammar_sequence_unsupervised(ph_tr["nonadj"]["gram"], n_words=3, epochs=12, batch_size=32, update_branches=("ctx",), seed=s)
        sub_u.train_grammar_sequence_unsupervised(ph_tr["merge"]["gram"], n_words=3, epochs=16, batch_size=32, update_branches=("merge",), seed=s)
        per_arch["SymPAULA_0Lbl_Unimodal_kWTA"].append(
            _eval_symbolic_suite("SymPAULA_0Lbl_Unimodal_kWTA", sub_u, sens_te, ph_te, X_te_dig, y_te_dig)
        )

        # 3. Pure 0%-label Cross-Modal Grounded SymPAULA (audio-only at test & grammar!)
        cm_hub = CrossModalPAULASubstrate(
            140,
            int(d_av["Xv_train"].shape[2]),
            enc_dim=256,
            hub_dim=384,
            eta_pred=0.025,
            p_drop_mod=0.35,
            use_hub=True,
            n_branches=2,
            balanced_v2=True,
            contrastive_lpl_v3=False,
            dendritic_nonlin="bipolar_nmda",
            seed=s,
        )
        _train_crossmodal(cm_hub, d_av["Xa_train"], d_av["Xv_train"], epochs=10, batch_size=64, seed=s)
        sub_cm = SymbolicAssemblyPAULASubstrate(140, crossmodal_hub=cm_hub, n_assemblies=40, k_asm=4, tau_asm=0.18, seed=s)
        sub_cm.train_assemblies_unsupervised(X_tr_dig, epochs=10, batch_size=64, jitter=2, seed=s)
        sub_cm.train_grammar_sequence_unsupervised(ph_tr["bigram"]["gram"], n_words=2, epochs=14, batch_size=32, update_branches=("adj",), seed=s)
        sub_cm.train_grammar_sequence_unsupervised(ph_tr["nonadj"]["gram"], n_words=3, epochs=14, batch_size=32, update_branches=("ctx",), seed=s)
        sub_cm.train_grammar_sequence_unsupervised(ph_tr["merge"]["gram"], n_words=3, epochs=18, batch_size=32, update_branches=("merge",), seed=s)
        rec_cm = _eval_symbolic_suite("SymPAULA_0Lbl_CrossModalGrounded", sub_cm, sens_te, ph_te, X_te_dig, y_te_dig)
        per_arch["SymPAULA_0Lbl_CrossModalGrounded"].append(rec_cm)
        per_cm_lesion["Intact"].append(rec_cm)
        per_cm_lesion["Lesion_WM_Buffer"].append(
            _eval_symbolic_suite("CrossModal_Lesion_WM_Buffer", sub_cm, sens_te, ph_te, X_te_dig, y_te_dig, lesion_mode="no_wm")
        )

        # 4. Lexicon-Grounded Fixed Boundary SymPAULA (0% grammar labels!)
        sub_lg = SymbolicAssemblyPAULASubstrate(140, h_sens=384, n_assemblies=40, k_asm=4, tau_asm=0.20, seed=s)
        sub_lg.train_sensory_unsupervised(X_tr_dig, epochs=3, batch_size=64, seed=s)
        sub_lg.train_assemblies_grounded(X_tr_dig, y_tr_dig, num_classes=10, epochs=12, batch_size=64, seed=s)
        sub_lg.train_grammar_sequence_unsupervised(ph_tr["bigram"]["gram"], n_words=2, epochs=12, batch_size=32, boundary_mode="fixed", update_branches=("adj",), seed=s)
        sub_lg.train_grammar_sequence_unsupervised(ph_tr["nonadj"]["gram"], n_words=3, epochs=12, batch_size=32, boundary_mode="fixed", update_branches=("ctx",), seed=s)
        sub_lg.train_grammar_sequence_unsupervised(ph_tr["merge"]["gram"], n_words=3, epochs=18, batch_size=32, boundary_mode="fixed", update_branches=("merge",), seed=s)
        rec_lg = _eval_symbolic_suite("SymPAULA_LexiconGrounded_FixedBound", sub_lg, sens_te, ph_te, X_te_dig, y_te_dig, boundary_mode="fixed")
        per_arch["SymPAULA_LexiconGrounded_FixedBound"].append(rec_lg)
        per_lesion["Intact"].append(rec_lg)
        for lname, lmode in (
            ("Lesion_Discretization", "no_discretize"),
            ("Lesion_WM_Buffer", "no_wm"),
            ("Lesion_WM_CtxSlot", "no_wm_ctx"),
            ("Lesion_Merge", "no_merge"),
            ("Lesion_TransPlasticity", "no_trans_plasticity"),
        ):
            per_lesion[lname].append(
                _eval_symbolic_suite(f"  {lname}", sub_lg, sens_te, ph_te, X_te_dig, y_te_dig, boundary_mode="fixed", lesion_mode=lmode)
            )

        # 5. Lexicon-Grounded Causal Energy Boundary Segmentation (reset transition weights cleanly on same Stage 1/2)
        sub_lg.W_trans_adj.zero_(); sub_lg.v_trans_adj.zero_()
        sub_lg.W_trans_ctx.zero_(); sub_lg.v_trans_ctx.zero_()
        sub_lg.W_trans_merge.zero_(); sub_lg.v_trans_merge.zero_()
        sub_lg.train_grammar_sequence_unsupervised(ph_tr["bigram"]["gram"], n_words=2, epochs=12, batch_size=32, boundary_mode="causal_energy", update_branches=("adj",), seed=s)
        sub_lg.train_grammar_sequence_unsupervised(ph_tr["nonadj"]["gram"], n_words=3, epochs=12, batch_size=32, boundary_mode="causal_energy", update_branches=("ctx",), seed=s)
        sub_lg.train_grammar_sequence_unsupervised(ph_tr["merge"]["gram"], n_words=3, epochs=18, batch_size=32, boundary_mode="causal_energy", update_branches=("merge",), seed=s)
        per_arch["SymPAULA_LexiconGrounded_CausalEnergy"].append(
            _eval_symbolic_suite("SymPAULA_LexiconGrounded_CausalEnergy", sub_lg, sens_te, ph_te, X_te_dig, y_te_dig, boundary_mode="causal_energy")
        )

    out = {
        "seeds": SEEDS,
        "architectures": {a: summarize_dicts(rows) for a, rows in per_arch.items()},
        "lexicon_circuit_lesions": {k: summarize_dicts(rows) for k, rows in per_lesion.items()},
        "crossmodal_0lbl_lesions": {k: summarize_dicts(rows) for k, rows in per_cm_lesion.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 10C results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp10c()
