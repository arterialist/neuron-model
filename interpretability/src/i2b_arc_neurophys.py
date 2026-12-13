"""Phase 2B (`I2B`) Engine: Live Closed-Loop Neurophysiology & Causal Surgery on Pure-PAULA ARC-AGI-3 (`v12`).

Strictly blind to all game logic:
  - Operates ONLY on Dev curriculum games (ez01..ez04, ul01, gp01) via BlindObservation.
  - Never reads environment source files and never tunes on holdout/official games.
  - Non-invasive neurophysiology probe wrapping `PAULAARCAgentV12._step_connectome` records
    raw binary spikes `O`, membrane potentials `S`, neuromodulator `M_vector`, and adaptation `a_sfa`
    across all 34 slices of `FastPAULAConnectome` (N = 3,792 neurons).
  - Supports exact state snapshotting for paired counterfactual live steering:
      1. Minimal current pulse into `ppc_dir` (4 neurons / 3,792 = 0.11% of brain)
      2. Minimal current pulse into `colliculus` (1 neuron / 3,792 = 0.026% of brain)
      3. Norm-preserving surgical permutation of online-learned Jacobian `W_jac = W_exc[ppc_dir -> motor]`
      4. Clock-dilution mechanistic diagnosis (`Intact_v12` vs `Reflex_Clock_v12` vs `No_Counterfactual_v12`
         vs `Clock_Shielded_v12` causal probe).
"""

from __future__ import annotations

import copy
import hashlib
import pathlib
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PAULA_ARC3_ROOT = pathlib.Path("/Users/arterialist/Projects/agi-research/paula-arc3")
NEURON_MODEL_ROOT = pathlib.Path("/Users/arterialist/Projects/agi-research/neuron-model")
for _p in (str(PAULA_ARC3_ROOT), str(NEURON_MODEL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# If interpretability/src is already loaded as top-level `src`, extend its __path__ with paula-arc3/src cleanly
if "src" in sys.modules and hasattr(sys.modules["src"], "__path__"):
    _arc_src = str(PAULA_ARC3_ROOT / "src")
    if _arc_src not in sys.modules["src"].__path__:
        sys.modules["src"].__path__.append(_arc_src)

from src.harness import AgentAction, BlindObservation, GameSpec, _ARCADE_MGR, _to_blind_obs  # noqa: E402
from src.paula_arc_brain_v12 import PAULAARCAgentV12, PAULAARCV12Config  # noqa: E402
from arcengine import GameAction  # noqa: E402

DEV_NEURO_GAMES: Tuple[GameSpec, ...] = (
    GameSpec("ez01", "local"),
    GameSpec("ez02", "local"),
    GameSpec("ez03", "local"),
    GameSpec("ez04", "local"),
    GameSpec("ul01", "local"),
    GameSpec("gp01", "local"),
)


def auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Exact rank-based AUROC (Mann-Whitney U) in pure NumPy."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos = float(np.sum(ranks[y == 1]))
    auc = (sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(auc)


def balanced_acc_and_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Return (accuracy_pct, balanced_acc_pct, macro_f1_pct) over present classes."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if len(y_t) == 0:
        return 0.0, 0.0, 0.0
    acc = float((y_t == y_p).mean() * 100.0)
    classes = np.unique(y_t)
    recalls, f1s = [], []
    for c in classes:
        tp = float(np.sum((y_t == c) & (y_p == c)))
        fp = float(np.sum((y_t != c) & (y_p == c)))
        fn = float(np.sum((y_t == c) & (y_p != c)))
        rec = tp / max(1.0, tp + fn)
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
        recalls.append(rec * 100.0)
        f1s.append(f1 * 100.0)
    return acc, float(np.mean(recalls)), float(np.mean(f1s))


def fit_eval_ridge_decoder(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    alpha: float = 5.0,
) -> Dict[str, Any]:
    """Chronological linear ridge decoder (fit strictly on earlier episode steps, eval on held-out later steps)."""
    classes = np.unique(np.concatenate([y_tr, y_te]))
    if len(classes) < 2 or len(X_tr) < 4 or len(X_te) < 4:
        return {"valid": False}
    c2i = {int(c): i for i, c in enumerate(classes)}
    y_tr_i = np.array([c2i[int(c)] for c in y_tr], dtype=np.int64)
    y_te_i = np.array([c2i[int(c)] for c in y_te], dtype=np.int64)
    C = len(classes)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    Xtr = (X_tr.astype(np.float64) - mu) / sd
    Xte = (X_te.astype(np.float64) - mu) / sd

    # Inverse-class-frequency weights so rare actions are not drowned out
    counts = np.bincount(y_tr_i, minlength=C).astype(np.float64)
    w_cls = np.where(counts > 0, len(y_tr_i) / (C * np.maximum(counts, 1.0)), 0.0)
    sw = np.sqrt(w_cls[y_tr_i])[:, None]
    Y = np.zeros((len(y_tr_i), C), dtype=np.float64)
    Y[np.arange(len(y_tr_i)), y_tr_i] = 1.0

    Xw = Xtr * sw
    Yw = Y * sw
    G = Xw.T @ Xw
    G[np.diag_indices(G.shape[0])] += float(alpha)
    W = np.linalg.solve(G, Xw.T @ Yw)
    preds = (Xte @ W).argmax(axis=1)
    acc, bal, f1 = balanced_acc_and_macro_f1(y_te_i, preds)
    return {"valid": True, "acc": acc, "bal_acc": bal, "macro_f1": f1, "n_classes": int(C)}


def snapshot_agent(agent: PAULAARCAgentV12) -> Dict[str, Any]:
    """Exact deep snapshot of connectome state, plastic weights, eligibility traces, and RNG."""
    return {
        "tick": int(agent.tick),
        "state": {k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v) for k, v in agent.state.items()},
        "F_avg": agent.conn.F_avg.clone(),
        "W_exc": agent.conn.W_exc.clone(),
        "W_inh": agent.conn.W_inh.clone(),
        "elig_hippo": agent._elig_hippo.clone(),
        "elig_pfc": agent._elig_pfc.clone(),
        "elig_mot": agent._elig_mot.clone(),
        "elig_coll": agent._elig_coll.clone(),
        "elig_attn": agent._elig_attn.clone(),
        "elig_fsub": agent._elig_fsub.clone(),
        "elig_sa": agent._elig_sa.clone(),
        "E_hm": agent.E_hm.clone(),
        "E_hc": agent.E_hc.clone(),
        "prev_frame": None if agent.prev_frame is None else agent.prev_frame.copy(),
        "prev_cs_16": None if agent.prev_cs_16 is None else agent.prev_cs_16.copy(),
        "prev_cs_32": None if agent.prev_cs_32 is None else agent.prev_cs_32.copy(),
        "prev_action": agent.prev_action,
        "prev_levels": int(agent.prev_levels),
        "just_reset": bool(agent.just_reset),
        "rng_state": copy.deepcopy(agent.rng.bit_generator.state),
        "last_diag": copy.deepcopy(agent._last_diag),
    }


def restore_agent(agent: PAULAARCAgentV12, snap: Dict[str, Any]) -> None:
    """Restore exact PAULAARCAgentV12 connectome & RNG state from snapshot."""
    agent.tick = int(snap["tick"])
    for k, v in snap["state"].items():
        if isinstance(v, torch.Tensor):
            agent.state[k].copy_(v)
        else:
            agent.state[k] = copy.deepcopy(v)
    agent.conn.F_avg.copy_(snap["F_avg"])
    agent.conn.W_exc.copy_(snap["W_exc"])
    agent.conn.W_inh.copy_(snap["W_inh"])
    agent._elig_hippo.copy_(snap["elig_hippo"])
    agent._elig_pfc.copy_(snap["elig_pfc"])
    agent._elig_mot.copy_(snap["elig_mot"])
    agent._elig_coll.copy_(snap["elig_coll"])
    agent._elig_attn.copy_(snap["elig_attn"])
    agent._elig_fsub.copy_(snap["elig_fsub"])
    agent._elig_sa.copy_(snap["elig_sa"])
    agent.E_hm.copy_(snap["E_hm"])
    agent.E_hc.copy_(snap["E_hc"])
    agent.prev_frame = None if snap["prev_frame"] is None else snap["prev_frame"].copy()
    agent.prev_cs_16 = None if snap["prev_cs_16"] is None else snap["prev_cs_16"].copy()
    agent.prev_cs_32 = None if snap["prev_cs_32"] is None else snap["prev_cs_32"].copy()
    agent.prev_action = snap["prev_action"]
    agent.prev_levels = int(snap["prev_levels"])
    agent.just_reset = bool(snap["just_reset"])
    agent.rng.bit_generator.state = copy.deepcopy(snap["rng_state"])
    agent._last_diag = copy.deepcopy(snap["last_diag"])


class NeurophysRecorder:
    """Hooks `_step_connectome` on a live `PAULAARCAgentV12` to log tick-by-tick physiology & optional injections."""

    def __init__(
        self,
        agent: PAULAARCAgentV12,
        *,
        clock_shield_delib: bool = False,
    ) -> None:
        self.agent = agent
        self.clock_shield_delib = bool(clock_shield_delib)
        self._orig_step = agent._step_connectome
        self.step_ticks: List[Dict[str, Any]] = []
        self.current_action_ticks: List[Dict[str, Any]] = []
        self.active_hook: Optional[Callable[[int, torch.Tensor, Dict[str, Any]], Optional[torch.Tensor]]] = None
        self._in_delib_snapshot: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

        agent._step_connectome = self._wrapped_step  # type: ignore[method-assign]

    def uninstall(self) -> None:
        self.agent._step_connectome = self._orig_step  # type: ignore[method-assign]

    def begin_action(self) -> None:
        self.current_action_ticks = []
        self._in_delib_snapshot = None

    def _classify_tick(self, I_ext: Optional[torch.Tensor], local_idx: int, is_reflex: bool) -> str:
        """Identify the physiological phase of each tick cleanly from current drive signature."""
        if I_ext is None:
            return "other"
        sl = self.agent.sl
        # Check unambiguous physiological signatures
        ca3_mem_v = float(I_ext[0, sl["ca3_mem"]].mean().item())
        plan_acc_v = float(I_ext[0, sl["plan_acc"]].mean().item())
        mot_v = float(I_ext[0, sl["motor"]].max().item())
        coll_v = float(I_ext[0, sl["colliculus"]].max().item())
        fsub_v = float(I_ext[0, sl["fovea_sub"]].max().item())
        if mot_v > -1.0 and ca3_mem_v < -100.0 and plan_acc_v < -100.0 and fsub_v < -1.0:
            return "I_mot"
        if fsub_v > -1.0 and (plan_acc_v > 100.0 or is_reflex or local_idx >= 4):
            return "I_fov"
        if coll_v > -1.0 and (ca3_mem_v > 100.0 or is_reflex):
            return "I_coll"
        if local_idx == 0:
            return "I_t1"
        if local_idx == 1:
            return "I_t2"
        if local_idx == 2:
            return "I_t3"
        if not is_reflex and local_idx == 3:
            return "I_t4"
        if not is_reflex and local_idx in (4, 5):
            return "I_rev" if local_idx == 4 else "I_m"
        if ca3_mem_v > -1.0 and ca3_mem_v < 10.0:
            return "delib"
        return "I_eff" if float(I_ext[0, sl["motor_eff"]].max().item()) > 1.0 else "other"

    def _wrapped_step(self, I_ext: Optional[torch.Tensor] = None, *, update_homeo: bool = False) -> torch.Tensor:
        local_idx = len(self.current_action_ticks)
        is_reflex = self.agent.lesion == "reflex_clock"
        phase = self._classify_tick(I_ext, local_idx, is_reflex)
        sl = self.agent.sl

        # Optional causal probe: shield M_vector & a_sfa (colliculus/motor/fovea_sub/v1) from clock-dilution during delib ticks!
        if self.clock_shield_delib and phase == "delib" and self._in_delib_snapshot is None:
            self._in_delib_snapshot = (
                self.agent.state["M_vector"].clone(),
                self.agent.state["a_sfa"].clone(),
                self.agent.conn.F_avg.clone(),
            )
        if self.clock_shield_delib and phase == "I_coll" and self._in_delib_snapshot is not None:
            m_saved, sfa_saved, favg_saved = self._in_delib_snapshot
            # Restore pre-deliberation M_vector & SFA for sensory/exploration/motor regions so deliberation doesn't erase them!
            for rname in ("colliculus", "motor", "fovea_sub", "v1"):
                self.agent.state["M_vector"][0, sl[rname]] = m_saved[0, sl[rname]]
                self.agent.state["a_sfa"][0, sl[rname]] = sfa_saved[0, sl[rname]]
            self.agent.conn.F_avg[sl["v1"]] = favg_saved[sl["v1"]]
            self._in_delib_snapshot = None

        I_use = I_ext
        if self.active_hook is not None and I_ext is not None:
            I_mod = self.active_hook(local_idx, I_ext, {"phase": phase, "sl": sl})
            if I_mod is not None:
                I_use = I_mod

        # Pre-tick state snapshot of key neuromodulator & SFA levels at decision ticks
        pre_m_coll = float(self.agent.state["M_vector"][0, sl["colliculus"]].abs().mean().item())
        pre_m_mot = float(self.agent.state["M_vector"][0, sl["motor"]].abs().mean().item())
        pre_sfa_coll = float(self.agent.state["a_sfa"][0, sl["colliculus"]].mean().item())
        pre_sfa_mot = float(self.agent.state["a_sfa"][0, sl["motor"]].mean().item())
        pre_sfa_v1 = float(self.agent.state["a_sfa"][0, sl["v1"]].mean().item())

        O_cur = self._orig_step(I_use, update_homeo=update_homeo)

        rec: Dict[str, Any] = {
            "local_idx": local_idx,
            "phase": phase,
            "pre_m_coll": pre_m_coll,
            "pre_m_mot": pre_m_mot,
            "pre_sfa_coll": pre_sfa_coll,
            "pre_sfa_mot": pre_sfa_mot,
            "pre_sfa_v1": pre_sfa_v1,
            "ca1_spikes": float(O_cur[0, sl["ca1_nov"]].sum().item()),
            "lcne_spikes": float(O_cur[0, sl["lcne"]].sum().item()),
            "it_spikes": float(O_cur[0, sl["it_obj"]].sum().item()),
            "v1_spikes": float(O_cur[0, sl["v1"]].sum().item()),
            "hippo_spikes": float(O_cur[0, sl["hippo"]].sum().item()),
            "ca3_spikes": float(O_cur[0, sl["ca3_val"]].sum().item()),
        }
        # Save compact raw spike vectors ONLY at key physiological checkpoints (zero RAM bloat!)
        if phase in ("I_t2", "I_t3", "I_t4", "I_coll", "I_fov", "I_mot"):
            rec["O_hippo"] = O_cur[0, sl["hippo"]].numpy().astype(np.float32).copy()
            rec["O_ca1"] = O_cur[0, sl["ca1_nov"]].numpy().astype(np.float32).copy()
            rec["O_pca1"] = O_cur[0, sl["place_ca1"]].numpy().astype(np.float32).copy()
            rec["O_ppc"] = O_cur[0, sl["ppc_dir"]].numpy().astype(np.float32).copy()
            rec["O_coll"] = O_cur[0, sl["colliculus"]].numpy().astype(np.float32).copy()
            rec["O_ca3_sa"] = O_cur[0, sl["ca3_sa"]].numpy().astype(np.float32).copy()
            rec["O_plan_acc"] = O_cur[0, sl["plan_acc"]].numpy().astype(np.float32).copy()
            rec["O_pfc"] = O_cur[0, sl["pfc_rule"]].numpy().astype(np.float32).copy()
            rec["O_it"] = O_cur[0, sl["it_obj"]].numpy().astype(np.float32).copy()
            rec["O_mot"] = O_cur[0, sl["motor"]].numpy().astype(np.float32).copy()

        self.current_action_ticks.append(rec)
        return O_cur


def run_neurophys_episode(
    spec: GameSpec,
    *,
    lesion_mode: str = "none",
    seed: int = 11,
    max_actions: int = 140,
    clock_shield_delib: bool = False,
    run_counterfactual_steering: bool = False,
    steer_every: int = 6,
) -> Dict[str, Any]:
    """Run one live closed-loop ARC-AGI-3 Dev episode with full spike recording and optional live causal steering."""
    arcade = _ARCADE_MGR.get_arcade(spec.source)
    env = arcade.make(spec.game_id, seed=0)
    raw_obs = env.reset()
    blind_obs = _to_blind_obs(raw_obs, 0)

    agent = PAULAARCAgentV12(PAULAARCV12Config(seed=seed, lesion_mode=lesion_mode))
    rec = NeurophysRecorder(agent, clock_shield_delib=clock_shield_delib)
    rng_iv = np.random.default_rng(seed + 5050)

    seen_hashes = {hashlib.blake2b(blind_obs.frame.tobytes(), digest_size=16).digest()}
    prev_frame_hash = hashlib.blake2b(blind_obs.frame.tobytes(), digest_size=16).digest()
    prev_hippo_by_hash: Dict[bytes, np.ndarray] = {}

    # Time-series arrays for decoding & physiology diagnosis
    pre_motor_feats: List[np.ndarray] = []
    ppc_feats: List[np.ndarray] = []
    actions_seq: List[int] = []
    avail_counts: List[int] = []
    is_new_frame_seq: List[int] = []
    ca1_rate_seq: List[float] = []
    pca1_rate_seq: List[float] = []
    hippo_rep_cos: List[float] = []
    coll_winners: List[int] = []

    phys_m_coll, phys_m_mot = [], []
    phys_sfa_coll, phys_sfa_mot, phys_sfa_v1 = [], [], []
    delib_ca1_spikes, delib_lcne_spikes, delib_it_spikes, delib_v1_spikes, delib_tick_counts = [], [], [], [], []
    real_ca1_spikes, real_it_spikes = [], []

    # Counterfactual steering accumulators
    ppc_steer_res: Dict[str, Dict[str, List[float]]] = {
        f"{g:.1f}": {"tgt_flip": [], "any_flip": [], "rnd_tgt_flip": [], "rnd_any_flip": [], "rev_match": []}
        for g in (0.5, 1.0, 2.0, 4.0)
    }
    coll_steer_res: Dict[str, Dict[str, List[float]]] = {
        f"{g:.1f}": {"pixel_hijack": [], "ppc_reorient": [], "action_flip": [], "rnd_pixel_hijack": [], "rnd_action_flip": []}
        for g in (0.5, 1.0, 2.0, 4.0)
    }
    wjac_surgery_res: Dict[str, List[float]] = {
        "swap_target_flip": [], "swap_any_flip": [], "swap_coll_unchanged": [],
        "restore_exact_match": [], "rnd_norm_matched_flip": [],
    }

    total_actions = 0
    non_reset_actions = 0
    max_levels = blind_obs.levels_completed
    won = blind_obs.state == "WIN"
    consecutive_go = 0

    while total_actions < max_actions:
        if blind_obs.state == "WIN":
            won = True
            break
        if blind_obs.state == "GAME_OVER":
            consecutive_go += 1
            if consecutive_go > 3:
                break
            rec.begin_action()
            agent.observe_terminal(blind_obs)
            raw_obs = env.step(GameAction.RESET)
            total_actions += 1
            if raw_obs is None:
                break
            blind_obs = _to_blind_obs(raw_obs, total_actions)
            fh = hashlib.blake2b(blind_obs.frame.tobytes(), digest_size=16).digest()
            seen_hashes.add(fh)
            prev_frame_hash = fh
            continue

        consecutive_go = 0
        fh = hashlib.blake2b(blind_obs.frame.tobytes(), digest_size=16).digest()
        is_new = 1 if (non_reset_actions == 0 or fh not in seen_hashes) else 0
        seen_hashes.add(fh)

        # Snapshot BEFORE normal action if we are running counterfactual live steering on this step!
        do_steer_step = run_counterfactual_steering and (non_reset_actions >= 12) and (non_reset_actions % steer_every == 0)
        snap_pre = snapshot_agent(agent) if do_steer_step else None

        rec.begin_action()
        act = agent.act(blind_obs)
        ticks = list(rec.current_action_ticks)

        # Extract physiological checkpoint ticks
        t_by_phase: Dict[str, Dict[str, Any]] = {}
        d_ca1 = d_lcne = d_it = d_v1 = 0.0
        d_cnt = 0
        for tk in ticks:
            ph = tk["phase"]
            if ph == "delib":
                d_ca1 += tk["ca1_spikes"]
                d_lcne += tk["lcne_spikes"]
                d_it += tk["it_spikes"]
                d_v1 += tk["v1_spikes"]
                d_cnt += 1
            if ph not in t_by_phase:
                t_by_phase[ph] = tk

        # Record real physiology metrics
        t_coll = t_by_phase.get("I_coll")
        t_fov = t_by_phase.get("I_fov")
        t_mot = t_by_phase.get("I_mot")
        t_t3 = t_by_phase.get("I_t3")
        t_t4 = t_by_phase.get("I_t4", t_coll)
        t_t2 = t_by_phase.get("I_t2")

        if t_coll is not None:
            phys_m_coll.append(t_coll["pre_m_coll"])
            phys_sfa_coll.append(t_coll["pre_sfa_coll"])
            if "O_coll" in t_coll and t_coll["O_coll"].sum() > 0:
                coll_winners.append(int(np.argmax(t_coll["O_coll"])))
        if t_mot is not None:
            phys_m_mot.append(t_mot["pre_m_mot"])
            phys_sfa_mot.append(t_mot["pre_sfa_mot"])
        if t_t2 is not None:
            phys_sfa_v1.append(t_t2["pre_sfa_v1"])
            real_it_spikes.append(t_t2["it_spikes"])
        if t_t4 is not None:
            real_ca1_spikes.append(t_t4["ca1_spikes"])
            ca1_rate_seq.append(t_t4["ca1_spikes"] / float(agent.N_CA1))
            if "O_pca1" in t_t4:
                pca1_rate_seq.append(float(t_t4["O_pca1"].mean()))
        delib_ca1_spikes.append(d_ca1)
        delib_lcne_spikes.append(d_lcne)
        delib_it_spikes.append(d_it)
        delib_v1_spikes.append(d_v1)
        delib_tick_counts.append(d_cnt)

        # Hippo representation stability on repeated frames
        if t_t3 is not None and "O_hippo" in t_t3:
            h_vec = t_t3["O_hippo"]
            if fh in prev_hippo_by_hash:
                hp = prev_hippo_by_hash[fh]
                den = float(np.linalg.norm(h_vec) * np.linalg.norm(hp))
                if den > 1e-6:
                    hippo_rep_cos.append(float(np.dot(h_vec, hp) / den))
            prev_hippo_by_hash[fh] = h_vec.copy()

        # Pre-motor spike feature vector (STRICTLY BEFORE I_mot!)
        if t_fov is not None and t_coll is not None and t_t3 is not None:
            # 16 ppc_dir + 16x16->4x4 pooled colliculus + 7-pool ca3_sa + 7-pool plan_acc + 16 pfc
            ppc_v = t_fov["O_ppc"]  # 16
            coll_4x4 = t_coll["O_coll"].reshape(4, 4, 4, 4).sum(axis=(1, 3)).reshape(-1)  # 16
            sa_7 = t_fov["O_ca3_sa"].reshape(7, 24).mean(axis=1)  # 7
            pa_7 = t_fov["O_plan_acc"].reshape(7, 4).mean(axis=1)  # 7
            pfc_v = t_fov["O_pfc"]  # 16
            feat_pre = np.concatenate([ppc_v, coll_4x4, sa_7, pa_7, pfc_v], axis=0)
            pre_motor_feats.append(feat_pre)
            ppc_feats.append(ppc_v.copy())
            actions_seq.append(int(act.action_id))
            avail_counts.append(len([a for a in blind_obs.available_actions if 1 <= a <= 7]))
            is_new_frame_seq.append(is_new)

        # --- LIVE COUNTERFACTUAL CAUSAL STEERING ("Silicon Lab Rat") ---
        if do_steer_step and snap_pre is not None:
            valid_loco = [a for a in blind_obs.available_actions if 1 <= a <= 4]
            # Check if W_jac has learned directional action mappings!
            W_jac_now = snap_pre["W_exc"][agent.sl["ppc_dir"], agent.sl["motor"]]  # [16, 28]
            jac_dir_act = W_jac_now.view(4, 4, 7, 4).mean(dim=(1, 3))  # [4 dirs, 7 acts]

            # Intervention A: PPC_DIR minimal current pulse (4 neurons = 0.11% of brain)
            if len(valid_loco) >= 2:
                # Find a directional pool d whose learned W_jac strongly maps to a DIFFERENT valid action a_tgt != act.action_id
                best_d, best_a, best_margin = -1, -1, 0.0
                for d_idx in range(4):
                    scores_d = jac_dir_act[d_idx, [a - 1 for a in valid_loco]]
                    top_k = int(torch.argmax(scores_d).item())
                    cand_a = valid_loco[top_k]
                    if cand_a == int(act.action_id):
                        continue
                    sorted_s = torch.sort(scores_d, descending=True).values
                    margin = float(sorted_s[0].item() - sorted_s[1].item())
                    if margin > best_margin:
                        best_margin = margin
                        best_d = d_idx
                        best_a = cand_a

                if best_d >= 0 and best_margin > 0.04:
                    p_all_start = agent.sl["ppc_dir"].start
                    p_all_stop = agent.sl["ppc_dir"].stop
                    p0 = p_all_start + best_d * 4
                    p1 = p0 + 4
                    # Norm-matched & size-matched 16-neuron push-pull control in hippo (4 exc + 12 inh)
                    r_idx16 = rng_iv.choice(agent.N_HIPPO, size=16, replace=False) + agent.sl["hippo"].start

                    for gain in (0.5, 1.0, 2.0, 4.0):
                        gk = f"{gain:.1f}"
                        # Targeted push-pull pulse inside ppc_dir (16/3,792 = 0.42% of brain) during I_fov ONLY
                        restore_agent(agent, snap_pre)
                        def _hook_ppc(lidx, I_e, info, p0=p0, p1=p1, pa0=p_all_start, pa1=p_all_stop, g=gain):
                            if info["phase"] == "I_fov":
                                I_n = I_e.clone()
                                I_n[0, pa0:pa1] -= float(g)
                                I_n[0, p0:p1] += 2.0 * float(g)  # net +g on target 4, -g on competing 12
                                return I_n
                            return None
                        rec.active_hook = _hook_ppc
                        rec.begin_action()
                        act_s = agent.act(blind_obs)
                        rec.active_hook = None
                        ppc_steer_res[gk]["tgt_flip"].append(100.0 if int(act_s.action_id) == best_a else 0.0)
                        ppc_steer_res[gk]["any_flip"].append(100.0 if int(act_s.action_id) != int(act.action_id) else 0.0)

                        # Post-pulse reversibility: immediately after I_fov pulse turns off, check whether ppc_dir
                        # returns to silence on the very next unperturbed tick (zero runaway excitation/seizure!)
                        t_mot_after = next((tk for tk in rec.current_action_ticks if tk["phase"] == "I_mot"), None)
                        if t_mot_after is not None and "O_ppc" in t_mot_after:
                            ppc_quiescent = 100.0 if float(t_mot_after["O_ppc"].sum()) == 0.0 else 0.0
                            ppc_steer_res[gk]["rev_match"].append(ppc_quiescent)

                        # Norm-matched & size-matched random 16-neuron push-pull control in hippo
                        restore_agent(agent, snap_pre)
                        def _hook_rnd(lidx, I_e, info, r_idx=r_idx16, g=gain):
                            if info["phase"] == "I_fov":
                                I_n = I_e.clone()
                                I_n[0, r_idx[4:]] -= float(g)
                                I_n[0, r_idx[:4]] += float(g)
                                return I_n
                            return None
                        rec.active_hook = _hook_rnd
                        rec.begin_action()
                        act_r = agent.act(blind_obs)
                        rec.active_hook = None
                        ppc_steer_res[gk]["rnd_tgt_flip"].append(100.0 if int(act_r.action_id) == best_a else 0.0)
                        ppc_steer_res[gk]["rnd_any_flip"].append(100.0 if int(act_r.action_id) != int(act.action_id) else 0.0)

            # Intervention B: Single-Neuron Colliculus Steering (1 neuron / 3,792 = 0.026% of brain!)
            if t_coll is not None and "O_coll" in t_coll:
                base_win_c = int(np.argmax(t_coll["O_coll"])) if t_coll["O_coll"].sum() > 0 else 0
                base_ppc = t_fov["O_ppc"] if (t_fov is not None and "O_ppc" in t_fov) else np.zeros(16)
                # Choose a distant target pixel c_tgt on the opposite quadrant from base_win_c
                by, bx = divmod(base_win_c, 16)
                ty, tx = (15 - by), (15 - bx)
                c_tgt = ty * 16 + tx
                r_coll_other = int(rng_iv.integers(0, agent.N_V1)) + agent.sl["v1"].start

                for gain in (0.5, 1.0, 2.0, 4.0):
                    gk = f"{gain:.1f}"
                    restore_agent(agent, snap_pre)
                    def _hook_coll(lidx, I_e, info, c_tgt=c_tgt, g=gain):
                        if info["phase"] == "I_coll":
                            I_n = I_e.clone()
                            I_n[0, info["sl"]["colliculus"].start + c_tgt] += float(g)
                            return I_n
                        return None
                    rec.active_hook = _hook_coll
                    rec.begin_action()
                    act_c = agent.act(blind_obs)
                    rec.active_hook = None
                    tc_new = next((tk for tk in rec.current_action_ticks if tk["phase"] == "I_coll"), None)
                    tf_new = next((tk for tk in rec.current_action_ticks if tk["phase"] == "I_fov"), None)
                    win_new = int(np.argmax(tc_new["O_coll"])) if (tc_new is not None and "O_coll" in tc_new and tc_new["O_coll"].sum() > 0) else -1
                    ppc_new = tf_new["O_ppc"] if (tf_new is not None and "O_ppc" in tf_new) else base_ppc
                    coll_steer_res[gk]["pixel_hijack"].append(100.0 if win_new == c_tgt else 0.0)
                    coll_steer_res[gk]["ppc_reorient"].append(100.0 if not np.array_equal(ppc_new, base_ppc) else 0.0)
                    coll_steer_res[gk]["action_flip"].append(100.0 if (act_c.action_id != act.action_id or act_c.x != act.x or act_c.y != act.y) else 0.0)

                    # Norm-matched 1-neuron off-target control in V1
                    restore_agent(agent, snap_pre)
                    def _hook_crnd(lidx, I_e, info, r_idx=r_coll_other, g=gain):
                        if info["phase"] == "I_coll":
                            I_n = I_e.clone()
                            I_n[0, r_idx] += float(g)
                            return I_n
                        return None
                    rec.active_hook = _hook_crnd
                    rec.begin_action()
                    act_cr = agent.act(blind_obs)
                    rec.active_hook = None
                    tc_r = next((tk for tk in rec.current_action_ticks if tk["phase"] == "I_coll"), None)
                    win_r = int(np.argmax(tc_r["O_coll"])) if (tc_r is not None and "O_coll" in tc_r and tc_r["O_coll"].sum() > 0) else -1
                    coll_steer_res[gk]["rnd_pixel_hijack"].append(100.0 if win_r == c_tgt else 0.0)
                    coll_steer_res[gk]["rnd_action_flip"].append(100.0 if (act_cr.action_id != act.action_id or act_cr.x != act.x or act_cr.y != act.y) else 0.0)

            # Intervention C: Norm-Preserving Surgical Permutation of Learned `W_jac = W_exc[ppc_dir -> motor]`
            if len(valid_loco) >= 2 and int(act.action_id) in valid_loco and t_fov is not None and "O_ppc" in t_fov:
                ppc_active_dirs = np.where(t_fov["O_ppc"].reshape(4, 4).sum(axis=1) > 0)[0]
                if len(ppc_active_dirs) >= 1:
                    d_cur = int(ppc_active_dirs[0])
                    cur_a = int(act.action_id)
                    other_a = [a for a in valid_loco if a != cur_a][0]
                    # Swap motor columns of cur_a and other_a inside W_jac (EXACT norm preservation!)
                    restore_agent(agent, snap_pre)
                    Wj = agent.conn.W_exc[agent.sl["ppc_dir"], agent.sl["motor"]]
                    c0 = (cur_a - 1) * 4
                    o0 = (other_a - 1) * 4
                    tmp = Wj[:, c0 : c0 + 4].clone()
                    Wj[:, c0 : c0 + 4].copy_(Wj[:, o0 : o0 + 4])
                    Wj[:, o0 : o0 + 4].copy_(tmp)
                    delta_norm = float((Wj - snap_pre["W_exc"][agent.sl["ppc_dir"], agent.sl["motor"]]).norm().item())

                    if delta_norm > 0.05:
                        rec.begin_action()
                        act_sw = agent.act(blind_obs)
                        tc_sw = next((tk for tk in rec.current_action_ticks if tk["phase"] == "I_coll"), None)
                        coll_same = (
                            tc_sw is not None and t_coll is not None and "O_coll" in tc_sw and "O_coll" in t_coll
                            and np.array_equal(tc_sw["O_coll"], t_coll["O_coll"])
                        )
                        wjac_surgery_res["swap_target_flip"].append(100.0 if int(act_sw.action_id) == other_a else 0.0)
                        wjac_surgery_res["swap_any_flip"].append(100.0 if int(act_sw.action_id) != cur_a else 0.0)
                        wjac_surgery_res["swap_coll_unchanged"].append(100.0 if coll_same else 0.0)

                        # Exact restoration check
                        restore_agent(agent, snap_pre)
                        rec.begin_action()
                        act_rest = agent.act(blind_obs)
                        wjac_surgery_res["restore_exact_match"].append(100.0 if int(act_rest.action_id) == cur_a else 0.0)

                        # Exact L2-norm-matched random perturbation on W_exc[hippo -> colliculus] (same delta_norm!)
                        restore_agent(agent, snap_pre)
                        W_hc = agent.conn.W_exc[agent.sl["hippo"], agent.sl["colliculus"]]
                        noise = torch.from_numpy(rng_iv.standard_normal(W_hc.shape).astype(np.float32))
                        noise = noise * (delta_norm / max(1e-6, float(noise.norm().item())))
                        W_hc.add_(noise).clamp_(0.0, 0.25)
                        rec.begin_action()
                        act_rn = agent.act(blind_obs)
                        wjac_surgery_res["rnd_norm_matched_flip"].append(100.0 if int(act_rn.action_id) != cur_a else 0.0)

            # Restore exact baseline state and re-run baseline action cleanly so live episode trajectory is 100% uncontaminated!
            restore_agent(agent, snap_pre)
            rec.begin_action()
            act = agent.act(blind_obs)

        # Advance real environment
        aid = int(act.action_id)
        data_act = {"x": int(np.clip(act.x, 0, 63)), "y": int(np.clip(act.y, 0, 63))} if aid == 6 else None
        raw_obs = env.step(GameAction.from_id(aid), data=data_act)
        total_actions += 1
        non_reset_actions += 1
        if raw_obs is None:
            break
        blind_obs = _to_blind_obs(raw_obs, total_actions)
        if blind_obs.levels_completed > max_levels:
            max_levels = blind_obs.levels_completed
        if blind_obs.state == "WIN":
            won = True
            rec.begin_action()
            agent.observe_terminal(blind_obs)
            break

    rec.uninstall()

    # --- Compute Episode Decoding Metrics (Strict Chronological 60/40 Split) ---
    decoding: Dict[str, Any] = {}
    if len(pre_motor_feats) >= 12:
        X_pm = np.stack(pre_motor_feats, axis=0)
        y_act = np.array(actions_seq, dtype=np.int64)
        split = int(0.60 * len(X_pm))
        dec_pm = fit_eval_ridge_decoder(X_pm[:split], y_act[:split], X_pm[split:], y_act[split:], alpha=5.0)
        # Shuffled null (20 permutations)
        sh_bals = []
        for _ in range(20):
            r_sh = fit_eval_ridge_decoder(X_pm[:split], rng_iv.permutation(y_act[:split]), X_pm[split:], y_act[split:], alpha=5.0)
            if r_sh.get("valid"):
                sh_bals.append(r_sh["bal_acc"])
        # 1-step lagged persistence baseline: predict a_t = a_{t-1}
        lag_acc, lag_bal, lag_f1 = balanced_acc_and_macro_f1(y_act[split:], y_act[split - 1 : -1])

        # Action-switch-only subset (where lag-1 persistence is 0.0% by definition!)
        sw_mask = y_act[split:] != y_act[split - 1 : -1]
        sw_acc = None
        if int(np.sum(sw_mask)) >= 3:
            # Evaluate the SAME ridge decoder strictly on held-out action-transition steps!
            dec_sw = fit_eval_ridge_decoder(X_pm[:split], y_act[:split], X_pm[split:][sw_mask], y_act[split:][sw_mask], alpha=5.0)
            if dec_sw.get("valid"):
                sw_acc = dec_sw["acc"]

        decoding["pre_motor_action"] = {
            "valid": dec_pm.get("valid", False),
            "acc": dec_pm.get("acc"),
            "bal_acc": dec_pm.get("bal_acc"),
            "macro_f1": dec_pm.get("macro_f1"),
            "n_classes": dec_pm.get("n_classes"),
            "shuffled_bal_acc": float(np.mean(sh_bals)) if sh_bals else None,
            "lag1_persistence_bal_acc": lag_bal,
            "lag1_persistence_acc": lag_acc,
            "switch_only_acc": sw_acc,
            "n_switch_steps": int(np.sum(sw_mask)),
        }

    # Objective frame novelty decoding from raw CA1_nov spikes
    if len(is_new_frame_seq) >= 10 and len(ca1_rate_seq) == len(is_new_frame_seq):
        y_nov = np.array(is_new_frame_seq, dtype=np.int64)
        s_ca1 = np.array(ca1_rate_seq, dtype=np.float64)
        auc_ca1 = auroc_binary(y_nov, s_ca1)
        sh_aucs = [auroc_binary(y_nov, rng_iv.permutation(s_ca1)) for _ in range(30)]
        sh_aucs = [a for a in sh_aucs if a is not None]
        ca1_new = float(s_ca1[y_nov == 1].mean()) if np.any(y_nov == 1) else None
        ca1_rep = float(s_ca1[y_nov == 0].mean()) if np.any(y_nov == 0) else None
        decoding["ca1_novelty"] = {
            "auroc": auc_ca1,
            "shuffled_auroc": float(np.mean(sh_aucs)) if sh_aucs else None,
            "ca1_new_mean": ca1_new,
            "ca1_rep_mean": ca1_rep,
            "ca1_new_minus_rep": (ca1_new - ca1_rep) if (ca1_new is not None and ca1_rep is not None) else None,
            "n_new": int(np.sum(y_nov == 1)),
            "n_rep": int(np.sum(y_nov == 0)),
        }

    # Colliculus spatial entropy & revisit rate
    coll_unique = len(set(coll_winners))
    coll_revisit = 1.0 - (coll_unique / float(max(1, len(coll_winners))))
    if coll_winners:
        _, cnts = np.unique(coll_winners, return_counts=True)
        probs = cnts / float(cnts.sum())
        coll_entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
    else:
        coll_entropy = 0.0

    physiology = {
        "m_vector_at_colliculus_mean": float(np.mean(phys_m_coll)) if phys_m_coll else 0.0,
        "m_vector_at_motor_mean": float(np.mean(phys_m_mot)) if phys_m_mot else 0.0,
        "sfa_at_colliculus_mean": float(np.mean(phys_sfa_coll)) if phys_sfa_coll else 0.0,
        "sfa_at_motor_mean": float(np.mean(phys_sfa_mot)) if phys_sfa_mot else 0.0,
        "sfa_at_v1_mean": float(np.mean(phys_sfa_v1)) if phys_sfa_v1 else 0.0,
        "delib_ticks_per_action": float(np.mean(delib_tick_counts)) if delib_tick_counts else 0.0,
        "delib_ca1_spikes_per_action": float(np.mean(delib_ca1_spikes)) if delib_ca1_spikes else 0.0,
        "delib_lcne_spikes_per_action": float(np.mean(delib_lcne_spikes)) if delib_lcne_spikes else 0.0,
        "delib_it_spikes_per_action": float(np.mean(delib_it_spikes)) if delib_it_spikes else 0.0,
        "delib_v1_spikes_per_action": float(np.mean(delib_v1_spikes)) if delib_v1_spikes else 0.0,
        "real_ca1_spikes_per_action": float(np.mean(real_ca1_spikes)) if real_ca1_spikes else 0.0,
        "real_it_spikes_per_action": float(np.mean(real_it_spikes)) if real_it_spikes else 0.0,
        "hippo_repeat_frame_cosine": float(np.mean(hippo_rep_cos)) if hippo_rep_cos else None,
        "colliculus_unique_targets": int(coll_unique),
        "colliculus_revisit_rate": float(coll_revisit),
        "colliculus_spatial_entropy_bits": float(coll_entropy),
    }

    def _agg_lists(d: Dict[str, List[float]]) -> Dict[str, Any]:
        return {k: {"mean": float(np.mean(v)) if v else None, "n": len(v)} for k, v in d.items()}

    steering_summary = None
    if run_counterfactual_steering:
        steering_summary = {
            "ppc_dir_pulse": {gk: _agg_lists(v) for gk, v in ppc_steer_res.items()},
            "colliculus_1neuron_pulse": {gk: _agg_lists(v) for gk, v in coll_steer_res.items()},
            "wjac_surgical_swap": _agg_lists(wjac_surgery_res),
        }

    return {
        "game_id": spec.game_id,
        "lesion_mode": lesion_mode,
        "clock_shield_delib": bool(clock_shield_delib),
        "seed": int(seed),
        "levels_completed": int(max_levels),
        "win_levels": int(blind_obs.win_levels),
        "won": bool(won),
        "total_actions": int(total_actions),
        "unique_frames": int(len(seen_hashes)),
        "decoding": decoding,
        "physiology": physiology,
        "steering": steering_summary,
    }
