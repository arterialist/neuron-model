"""Experiment 11C: Zero-Shot Systematic Variable Binding (ABA vs ABB) & 0%-Label HDP-LPL SymPAULA.

100% PAULA+ALERM faithful (0% backprop, 0% external classifiers as model, 0% grammar labels).
Evaluates true systematic compositional generalization to HELD-OUT UNSEEN SPOKEN DIGITS {7, 8, 9}
from 100% unseen SHD test speakers after Stage-3 relational/grammar training ONLY on {0..6}:

  1. Sensory Deviant MMN (T=50): local mid-utterance acoustic deviant.
  2. Zero-Shot ABA vs ABC (T=150, unseen digits {7,8,9}, distinct utterances A1 != A2).
  3. Zero-Shot ABA vs Mixed (ABB + ABC) (T=150, unseen digits {7,8,9}).
  4. Zero-Shot ABB vs ABC (T=150, unseen digits {7,8,9}, distinct utterances B1 != B2).
  5. Seen-Vocab Non-Adjacent WM (T=150, digits {0..6} unseen speakers): A -> D -> (A+1)%7.
  6. Seen-Vocab Conjunctive Merge (T=150, digits {0..6} unseen speakers): A -> B -> (A+B)%7.

5 Architectures + 6-Way Causal Circuit Lesions + TransitionMatrix-Only Zero-Shot Control:
  - SymPAULA_0Lbl_Baseline_NoLPL
  - SymPAULA_0Lbl_HDP_LPL_Unimodal
  - SymPAULA_0Lbl_CrossModal_HDP
  - SymPAULA_LexiconGrounded_FixedBound
  - SymPAULA_LexiconGrounded_CausalEnergy
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from frontier_lab.data_loaders import load_av_digits, load_shd
from frontier_lab.exp10c_symbolic_assembly_grammar import _diagnostic_assembly_purity
from frontier_lab.exp7c_hierarchical_alerm_world_model import summarize_dicts
from frontier_lab.exp7d_crossmodal_alerm_binding import _train_crossmodal
from frontier_lab.exp9c_apical_pc_double_dissociation import _build_sensory_deviants
from frontier_lab.paula_spiking_network import CrossModalPAULASubstrate, SymbolicAssemblyPAULASubstrate

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp11c_systematic_rule_generalization.json"


def _build_zeroshot_and_seen_phrases(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_phrases: int,
    seed: int,
) -> Dict[str, Any]:
    """Build seen-vocab {0..6} grammar phrases AND held-out unseen-vocab {7,8,9} ABA/ABB/ABC phrases."""
    rng = np.random.default_rng(seed)
    by_digit = [np.flatnonzero(y == d) for d in range(10)]
    T1 = int(X.shape[1])
    C = int(X.shape[2])

    def _pick(d: int) -> np.ndarray:
        return X[int(rng.choice(by_digit[d]))]

    def _pick_two(d: int) -> tuple[np.ndarray, np.ndarray]:
        pool = by_digit[d]
        if len(pool) >= 2:
            i1, i2 = rng.choice(pool, size=2, replace=False)
            return X[int(i1)], X[int(i2)]
        return X[int(pool[0])], X[int(pool[0])]

    # Stage-3 training/eval seen-vocab {0..6} (NEVER includes 7, 8, or 9!)
    tr_aba = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    tr_abb = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    na_g = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    na_o = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    mg_g = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    mg_o = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)

    for i in range(n_phrases):
        a = i % 7
        b = (a + 1 + int(rng.integers(0, 6))) % 7
        a1, a2 = _pick_two(a)
        b1, b2 = _pick_two(b)
        tr_aba[i, :T1] = a1
        tr_aba[i, T1 : 2 * T1] = _pick(b)
        tr_aba[i, 2 * T1 :] = a2

        tr_abb[i, :T1] = _pick(a)
        tr_abb[i, T1 : 2 * T1] = b1
        tr_abb[i, 2 * T1 :] = b2

        b_na = (a + 1) % 7
        d1 = int(rng.integers(0, 7))
        c_odd = (a + int(rng.integers(2, 7))) % 7
        a2_o = int(rng.integers(0, 7))
        d2 = int(rng.integers(0, 7))
        na_g[i, :T1] = _pick(a)
        na_g[i, T1 : 2 * T1] = _pick(d1)
        na_g[i, 2 * T1 :] = _pick(b_na)
        na_o[i, :T1] = _pick(a2_o)
        na_o[i, T1 : 2 * T1] = _pick(d2)
        na_o[i, 2 * T1 :] = _pick((a2_o + int(rng.integers(2, 7))) % 7)

        b_mg = (i // 7) % 7
        c_mg = (a + b_mg) % 7
        a_m2 = int(rng.integers(0, 7))
        b_m2 = int(rng.integers(0, 7))
        c_m2_odd = (a_m2 + b_m2 + int(rng.integers(1, 7))) % 7
        mg_g[i, :T1] = _pick(a)
        mg_g[i, T1 : 2 * T1] = _pick(b_mg)
        mg_g[i, 2 * T1 :] = _pick(c_mg)
        mg_o[i, :T1] = _pick(a_m2)
        mg_o[i, T1 : 2 * T1] = _pick(b_m2)
        mg_o[i, 2 * T1 :] = _pick(c_m2_odd)

    # Strict zero-shot held-out vocabulary {7, 8, 9} with distinct repeated utterances
    zs_aba = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    zs_abb = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    zs_abc = np.zeros((n_phrases, 3 * T1, C), dtype=np.float32)
    zs_perms = [(7, 8, 9), (7, 9, 8), (8, 7, 9), (8, 9, 7), (9, 7, 8), (9, 8, 7)]
    for i in range(n_phrases):
        a, b, c = zs_perms[i % len(zs_perms)]
        a1, a2 = _pick_two(a)
        b1, b2 = _pick_two(b)
        zs_aba[i, :T1] = a1
        zs_aba[i, T1 : 2 * T1] = _pick(b)
        zs_aba[i, 2 * T1 :] = a2

        zs_abb[i, :T1] = _pick(a)
        zs_abb[i, T1 : 2 * T1] = b1
        zs_abb[i, 2 * T1 :] = b2

        zs_abc[i, :T1] = _pick(a)
        zs_abc[i, T1 : 2 * T1] = _pick(b)
        zs_abc[i, 2 * T1 :] = _pick(c)

    half = n_phrases // 2
    zs_mixed = np.concatenate([zs_abb[:half], zs_abc[half:]], axis=0)
    p = rng.permutation(n_phrases)
    pm = rng.permutation(len(zs_mixed))

    return {
        "train_aba_06": tr_aba[p],
        "train_abb_06": tr_abb[p],
        "zs_aba_789": zs_aba[p],
        "zs_abb_789": zs_abb[p],
        "zs_abc_789": zs_abc[p],
        "zs_mixed_789": zs_mixed[pm],
        "seen_nonadj_06": {"gram": na_g[p], "odd": na_o[p]},
        "seen_merge_06": {"gram": mg_g[p], "odd": mg_o[p]},
    }


def _train_stage3_all(
    sub: SymbolicAssemblyPAULASubstrate,
    ph_tr: Dict[str, Any],
    *,
    boundary_mode: str,
    seed: int,
) -> None:
    sub.train_relational_rule_unsupervised(
        ph_tr["train_aba_06"], n_words=3, boundary_mode=boundary_mode, batch_size=32, rule_name="aba"
    )
    sub.train_relational_rule_unsupervised(
        ph_tr["train_abb_06"], n_words=3, boundary_mode=boundary_mode, batch_size=32, rule_name="abb"
    )
    sub.train_grammar_sequence_unsupervised(
        ph_tr["seen_nonadj_06"]["gram"],
        n_words=3,
        epochs=12,
        batch_size=32,
        boundary_mode=boundary_mode,
        update_branches=("ctx",),
        seed=seed,
    )
    sub.train_grammar_sequence_unsupervised(
        ph_tr["seen_merge_06"]["gram"],
        n_words=3,
        epochs=18,
        batch_size=32,
        boundary_mode=boundary_mode,
        update_branches=("merge",),
        seed=seed,
    )


def _eval_suite(
    label: str,
    sub: SymbolicAssemblyPAULASubstrate,
    sens_te: Dict[str, np.ndarray],
    ph_te: Dict[str, Any],
    X_te_dig: np.ndarray,
    y_te_dig: np.ndarray,
    *,
    boundary_mode: str = "fixed",
    lesion_mode: str | None = None,
) -> Dict[str, float]:
    sens_auroc = sub.evaluate_sensory_deviant_mmn(sens_te["std"], sens_te["dev"], lesion_mode=lesion_mode)
    r_zs_aba = sub.evaluate_relational_rule_mmn(
        ph_te["zs_aba_789"], ph_te["zs_abc_789"], n_words=3, boundary_mode=boundary_mode, lesion_mode=lesion_mode, rule_name="aba"
    )
    r_zs_mix = sub.evaluate_relational_rule_mmn(
        ph_te["zs_aba_789"], ph_te["zs_mixed_789"], n_words=3, boundary_mode=boundary_mode, lesion_mode=lesion_mode, rule_name="aba"
    )
    r_zs_abb = sub.evaluate_relational_rule_mmn(
        ph_te["zs_abb_789"], ph_te["zs_abc_789"], n_words=3, boundary_mode=boundary_mode, lesion_mode=lesion_mode, rule_name="abb"
    )
    r_na = sub.evaluate_grammar_mmn(
        ph_te["seen_nonadj_06"]["gram"],
        ph_te["seen_nonadj_06"]["odd"],
        n_words=3,
        task_type="nonadj",
        boundary_mode=boundary_mode,
        lesion_mode=lesion_mode,
    )
    r_mg = sub.evaluate_grammar_mmn(
        ph_te["seen_merge_06"]["gram"],
        ph_te["seen_merge_06"]["odd"],
        n_words=3,
        task_type="merge",
        boundary_mode=boundary_mode,
        lesion_mode=lesion_mode,
    )
    purity = _diagnostic_assembly_purity(sub, X_te_dig[:600], y_te_dig[:600]) if lesion_mode is None else 0.0
    rec = {
        "sens_deviant_auroc": sens_auroc,
        "zs_aba_abc_auroc": r_zs_aba["auroc"],
        "zs_aba_mixed_auroc": r_zs_mix["auroc"],
        "zs_abb_abc_auroc": r_zs_abb["auroc"],
        "zs_r_ctx_aba": r_zs_aba["mean_r_ctx_gram"],
        "zs_r_ctx_abc": r_zs_aba["mean_r_ctx_odd"],
        "seen_nonadj_auroc": r_na["auroc"],
        "seen_merge_auroc": r_mg["auroc"],
        "assembly_purity_pct": purity,
    }
    print(
        f"  {label:38s}: Sens={sens_auroc:.3f} | ZS_ABA={r_zs_aba['auroc']:.3f} | "
        f"ZS_Mix={r_zs_mix['auroc']:.3f} | ZS_ABB={r_zs_abb['auroc']:.3f} | "
        f"NonAdj={r_na['auroc']:.3f} | Merge={r_mg['auroc']:.3f} | Pur={purity:.1f}%",
        flush=True,
    )
    return rec


def run_exp11c() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    m_tr = d50["y_train"] < 10
    m_te = d50["y_test"] < 10
    X_tr_dig, y_tr_dig = d50["X_train"][m_tr], d50["y_train"][m_tr]
    X_te_dig, y_te_dig = d50["X_test"][m_te], d50["y_test"][m_te]

    d_av = load_av_digits(n_bins=50, n_audio_channels=140, mnist_pool=2, seed=11)

    archs = [
        "SymPAULA_0Lbl_Baseline_NoLPL",
        "SymPAULA_0Lbl_HDP_LPL_Unimodal",
        "SymPAULA_0Lbl_CrossModal_HDP",
        "SymPAULA_LexiconGrounded_FixedBound",
        "SymPAULA_LexiconGrounded_CausalEnergy",
    ]
    lesion_names = [
        "Intact",
        "Lesion_Discretization",
        "Lesion_WM_Buffer",
        "Lesion_WM_CtxSlot",
        "Lesion_IdentityComparator",
        "Lesion_Merge",
    ]
    per_arch: Dict[str, List[Dict[str, float]]] = {a: [] for a in archs}
    per_lesion: Dict[str, List[Dict[str, float]]] = {k: [] for k in lesion_names}
    per_trans_ctrl: List[Dict[str, float]] = []

    print(
        f"=== [Exp 11C Zero-Shot Systematic Variable Binding ({len(X_te_dig)} unseen test speakers, "
        f"V_train={{0..6}} -> V_test={{7,8,9}}, 0% backprop, 0% grammar labels)] ===",
        flush=True,
    )
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        sens_te = _build_sensory_deviants(X_te_dig[:400])
        ph_tr = _build_zeroshot_and_seen_phrases(X_tr_dig, y_tr_dig, n_phrases=1400, seed=s + 10)
        ph_te = _build_zeroshot_and_seen_phrases(X_te_dig, y_te_dig, n_phrases=450, seed=s + 99)

        # 1. 0%-label baseline (no HDP-LPL)
        sub_b = SymbolicAssemblyPAULASubstrate(140, h_sens=384, n_assemblies=40, k_asm=4, tau_asm=0.18, use_hdp_lpl=False, seed=s)
        sub_b.train_sensory_unsupervised(X_tr_dig, epochs=5, batch_size=64, seed=s)
        sub_b.train_assemblies_unsupervised(X_tr_dig, epochs=10, batch_size=64, jitter=2, seed=s)
        _train_stage3_all(sub_b, ph_tr, boundary_mode="fixed", seed=s)
        per_arch["SymPAULA_0Lbl_Baseline_NoLPL"].append(
            _eval_suite("SymPAULA_0Lbl_Baseline_NoLPL", sub_b, sens_te, ph_te, X_te_dig, y_te_dig)
        )

        # 2. 0%-label HDP-LPL Unimodal
        sub_u = SymbolicAssemblyPAULASubstrate(140, h_sens=384, n_assemblies=40, k_asm=4, tau_asm=0.18, use_hdp_lpl=True, seed=s)
        sub_u.train_sensory_unsupervised(X_tr_dig, epochs=6, batch_size=64, seed=s)
        sub_u.train_assemblies_unsupervised(X_tr_dig, epochs=12, batch_size=64, jitter=2, seed=s)
        _train_stage3_all(sub_u, ph_tr, boundary_mode="fixed", seed=s)
        per_arch["SymPAULA_0Lbl_HDP_LPL_Unimodal"].append(
            _eval_suite("SymPAULA_0Lbl_HDP_LPL_Unimodal", sub_u, sens_te, ph_te, X_te_dig, y_te_dig)
        )

        # 3. 0%-label Cross-Modal Contrastive HDP Hub (audio-only at Stage 2/3)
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
        sub_cm.train_assemblies_unsupervised(X_tr_dig, epochs=12, batch_size=64, jitter=2, seed=s)
        _train_stage3_all(sub_cm, ph_tr, boundary_mode="fixed", seed=s)
        per_arch["SymPAULA_0Lbl_CrossModal_HDP"].append(
            _eval_suite("SymPAULA_0Lbl_CrossModal_HDP", sub_cm, sens_te, ph_te, X_te_dig, y_te_dig)
        )

        # 4. Lexicon-Grounded Fixed Boundary (0% grammar labels!)
        sub_lg = SymbolicAssemblyPAULASubstrate(140, h_sens=384, n_assemblies=40, k_asm=4, tau_asm=0.20, use_hdp_lpl=True, seed=s)
        sub_lg.train_sensory_unsupervised(X_tr_dig, epochs=4, batch_size=64, seed=s)
        sub_lg.train_assemblies_grounded(X_tr_dig, y_tr_dig, num_classes=10, epochs=12, batch_size=64, seed=s)

        # Associative TransitionMatrix-Only Control on ABA {0..6} -> Zero-Shot {7,8,9}
        sub_lg.train_grammar_sequence_unsupervised(
            ph_tr["train_aba_06"], n_words=3, epochs=12, batch_size=32, boundary_mode="fixed", update_branches=("ctx",), seed=s
        )
        ctrl_aba = sub_lg.evaluate_grammar_mmn(
            ph_te["zs_aba_789"], ph_te["zs_abc_789"], n_words=3, task_type="nonadj", boundary_mode="fixed"
        )["auroc"]
        ctrl_mix = sub_lg.evaluate_grammar_mmn(
            ph_te["zs_aba_789"], ph_te["zs_mixed_789"], n_words=3, task_type="nonadj", boundary_mode="fixed"
        )["auroc"]
        per_trans_ctrl.append({"zs_aba_abc_auroc": ctrl_aba, "zs_aba_mixed_auroc": ctrl_mix})
        print(f"  {'TransitionMatrix_Only_Control':38s}: ZS_ABA={ctrl_aba:.3f} | ZS_Mix={ctrl_mix:.3f}", flush=True)

        # Reset transition matrices cleanly before Seen-Vocab + Relational L_rel training
        sub_lg.W_trans_adj.zero_(); sub_lg.v_trans_adj.zero_()
        sub_lg.W_trans_ctx.zero_(); sub_lg.v_trans_ctx.zero_()
        sub_lg.W_trans_merge.zero_(); sub_lg.v_trans_merge.zero_()

        _train_stage3_all(sub_lg, ph_tr, boundary_mode="fixed", seed=s)
        rec_lg = _eval_suite("SymPAULA_LexiconGrounded_FixedBound", sub_lg, sens_te, ph_te, X_te_dig, y_te_dig, boundary_mode="fixed")
        per_arch["SymPAULA_LexiconGrounded_FixedBound"].append(rec_lg)
        per_lesion["Intact"].append(rec_lg)
        for lname, lmode in (
            ("Lesion_Discretization", "no_discretize"),
            ("Lesion_WM_Buffer", "no_wm"),
            ("Lesion_WM_CtxSlot", "no_wm_ctx"),
            ("Lesion_IdentityComparator", "no_rel"),
            ("Lesion_Merge", "no_merge"),
        ):
            per_lesion[lname].append(
                _eval_suite(f"  {lname}", sub_lg, sens_te, ph_te, X_te_dig, y_te_dig, boundary_mode="fixed", lesion_mode=lmode)
            )

        # 5. Lexicon-Grounded Causal Energy Boundary Segmentation (0% oracle word boundaries)
        sub_lg.W_trans_adj.zero_(); sub_lg.v_trans_adj.zero_()
        sub_lg.W_trans_ctx.zero_(); sub_lg.v_trans_ctx.zero_()
        sub_lg.W_trans_merge.zero_(); sub_lg.v_trans_merge.zero_()
        _train_stage3_all(sub_lg, ph_tr, boundary_mode="causal_energy", seed=s)
        per_arch["SymPAULA_LexiconGrounded_CausalEnergy"].append(
            _eval_suite("SymPAULA_LexiconGrounded_CausalEnergy", sub_lg, sens_te, ph_te, X_te_dig, y_te_dig, boundary_mode="causal_energy")
        )

    out = {
        "seeds": SEEDS,
        "architectures": {a: summarize_dicts(rows) for a, rows in per_arch.items()},
        "lexicon_circuit_lesions": {k: summarize_dicts(rows) for k, rows in per_lesion.items()},
        "transition_matrix_zeroshot_control": summarize_dicts(per_trans_ctrl),
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 11C results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp11c()
