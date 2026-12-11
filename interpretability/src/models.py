"""Genuine PAULA and matched Backprop Recurrent SNN builders + checkpoint I/O."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEURON_MODEL_ROOT = Path(os.environ.get("NEURON_MODEL_ROOT", str(Path(__file__).resolve().parents[2])))
if str(NEURON_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(NEURON_MODEL_ROOT))

from frontier_lab.data_loaders import load_shd  # noqa: E402
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingLayer, PAULASpikingNetwork  # noqa: E402


def set_thread_caps() -> None:
    """Enforce CPU thread limits so shared host remains responsive."""
    torch.set_num_threads(2)


def load_shd_cached(n_bins: int = 80, n_channels: int = 140, max_time: float = 1.0) -> Dict[str, np.ndarray]:
    """Load official cached SHD dataset (read-only from neuron-model cache)."""
    return load_shd(n_bins=n_bins, n_channels=n_channels, max_time=max_time, use_cache=True)


def make_paula_shd_config(max_delay: int = 20, *, sfa_resonant: bool = False) -> PAULASpikingConfig:
    """Return canonical Rust-accelerated 2-branch NMDA PAULA config (width-normalized)."""
    return PAULASpikingConfig(
        delta_decay=0.95,
        heterogeneous_decay=True,
        decay_min=0.80,
        decay_max=0.97,
        gamma_e=0.85,
        lambda_param=10.0,
        r_base=0.35,
        b_base=0.80,
        c=4,
        max_delay=max_delay,
        homeostatic_r=True,
        f_target=0.10,
        k_homeo=1.6,
        ei_shunting=True,
        g_shunt=1.6,
        beta_inh=0.55,
        w_lat_inh=0.15,
        sfa_enabled=True,
        sfa_inc=0.25,
        sfa_decay=0.90,
        sfa_resonant=sfa_resonant,
        sfa_res_a=0.35,
        psi_width=0.70,
        psi_spike_boost=1.0,
        eligibility_traces=True,
        delay_elig_mode="spike_age",
        retrograde_credit="aligned_retro",
        plastic_delays=True,
        local_rms_norm=True,
        rms_eps=1e-3,
        heterogeneous_lambda=True,
        recurrent_ei=True,
        rec_density=0.25,
        rec_radius=0.75,
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        dendritic_decay_vec=(0.0, 0.45),
        nmda_bipolar_kappa=0.55,
        lpl_aux_weight=0.25,
        lpl_decorr_weight=0.20,
        lpl_mode="homeostatic_decorr",
        lpl_unsup_only=True,
        retro_rms_norm=True,
        retro_target_rms=0.08,
        ro_scale_norm=True,
        eta_post=0.015,
        eta_delay=0.05,
        eta_rec=0.010,
        eta_ro=0.025,
        wd_ro=0.02,
        rh_decay=0.05,
        n_ro_windows=4,
        use_rust_kernel=True,
    )


def train_paula_shd(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    width: int,
    seed: int,
    *,
    unsup_epochs: int = 5,
    sup_epochs: int = 16,
    batch_size: int = 64,
    max_delay: int = 32,
) -> Tuple[PAULASpikingNetwork, Dict[str, Any]]:
    """Train genuine PAULASpikingNetwork on SHD with zero backprop."""
    set_thread_caps()
    t0 = time.perf_counter()
    cfg = make_paula_shd_config(max_delay=max_delay)
    net = PAULASpikingNetwork(
        in_dim=X_tr.shape[2],
        hidden_dims=[int(width)],
        num_classes=20,
        cfg=cfg,
        learn_hidden=True,
        hid_init_scale=4.2,
        seed=seed,
    )
    if unsup_epochs > 0:
        net.pretrain_predictive_unsupervised(
            X_tr, epochs=unsup_epochs, batch_size=batch_size, lr_scale=0.6, seed=seed
        )

    rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    sp_last, m_last = 0.0, 0.0
    for ep in range(sup_epochs):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, sup_epochs))))
        perm = rng.permutation(len(X_t))
        ep_sp, ep_m = [], []
        for s0 in range(0, len(X_t), batch_size):
            idx = perm[s0 : s0 + batch_size]
            st = net.train_step_online(X_t[idx], y_t[idx], lr_scale=lrs)
            ep_sp.append(st["spikes"])
            ep_m.append(st["hidden_m"])
        sp_last = float(np.mean(ep_sp))
        m_last = float(np.mean(ep_m))
        if (ep + 1) % 4 == 0 or (ep + 1) == sup_epochs:
            print(
                f"  [PAULA N={width} S={seed}] ep {ep+1}/{sup_epochs} sp={sp_last:.2f} M={m_last:.4f}",
                flush=True,
            )

    dt = time.perf_counter() - t0
    meta = {
        "width": int(width),
        "seed": int(seed),
        "train_time_s": round(dt, 2),
        "train_last_spikes": sp_last,
        "train_last_m": m_last,
        "unsup_epochs": int(unsup_epochs),
        "sup_epochs": int(sup_epochs),
    }
    return net, meta


def _layer_state(layer: PAULASpikingLayer) -> Dict[str, Any]:
    tensors = {}
    for k, v in layer.__dict__.items():
        if isinstance(v, torch.Tensor):
            tensors[k] = v.detach().cpu().clone()
    return tensors


def save_paula_checkpoint(net: PAULASpikingNetwork, meta: Dict[str, Any], path: Path) -> None:
    """Save complete PAULASpikingNetwork weights, delays, and state tensors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "in_dim": net.in_dim,
        "hidden_dims": net.hidden_dims,
        "num_classes": net.num_classes,
        "seed": net.seed,
        "cfg_vars": vars(net.cfg),
        "hidden_layers": [_layer_state(l) for l in net.hidden_layers],
        "readout_layer": _layer_state(net.readout_layer),
        "meta": meta,
    }
    torch.save(payload, path)


def load_paula_checkpoint(path: Path) -> Tuple[PAULASpikingNetwork, Dict[str, Any]]:
    """Restore PAULASpikingNetwork exactly from saved checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = PAULASpikingConfig(**ckpt["cfg_vars"])
    net = PAULASpikingNetwork(
        in_dim=ckpt["in_dim"],
        hidden_dims=ckpt["hidden_dims"],
        num_classes=ckpt["num_classes"],
        cfg=cfg,
        learn_hidden=True,
        hid_init_scale=4.2,
        seed=ckpt["seed"],
    )
    for layer, state in zip(net.hidden_layers, ckpt["hidden_layers"]):
        for k, v in state.items():
            setattr(layer, k, v.clone())
        layer._dirty_bins = True
    for k, v in ckpt["readout_layer"].items():
        setattr(net.readout_layer, k, v.clone())
    net.readout_layer._dirty_bins = True
    return net, ckpt.get("meta", {})


class _FastSigmoidSurrogate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, slope: float = 15.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.slope = float(slope)
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        denom = 1.0 + ctx.slope * x.abs()
        grad = grad_output / (denom * denom)
        return grad, None


def fast_sigmoid_spike(x: torch.Tensor, slope: float = 15.0) -> torch.Tensor:
    return _FastSigmoidSurrogate.apply(x, slope)


class BackpropRecurrentSNN(nn.Module):
    """Matched-width Surrogate-Gradient Recurrent LIF SNN with identical 4-window readout."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int = 20,
        *,
        n_ro_windows: int = 4,
        seed: int = 11,
        decay_min: float = 0.80,
        decay_max: float = 0.97,
        surr_slope: float = 15.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.n_ro_windows = int(n_ro_windows)
        self.surr_slope = float(surr_slope)

        g = torch.Generator(device="cpu").manual_seed(seed)
        self.fc_in = nn.Linear(self.in_dim, self.hidden_dim, bias=True)
        nn.init.kaiming_normal_(self.fc_in.weight, generator=g, nonlinearity="linear")
        nn.init.zeros_(self.fc_in.bias)

        # Zero-diagonal recurrent matrix scaled to spectral radius 0.75 (matching PAULA rec_radius)
        w_rec = torch.randn((self.hidden_dim, self.hidden_dim), generator=g, dtype=torch.float32)
        w_rec.fill_diagonal_(0.0)
        max_sv = float(torch.linalg.svdvals(w_rec)[0].item())
        if max_sv > 1e-6:
            w_rec = w_rec * (0.75 / max_sv)
        self.W_rec = nn.Parameter(w_rec)
        self.register_buffer("rec_diag_mask", 1.0 - torch.eye(self.hidden_dim, dtype=torch.float32))

        decays = torch.linspace(decay_min, decay_max, self.hidden_dim, dtype=torch.float32)
        beta_logits = torch.log(decays / (1.0 - decays))
        self.beta_logit = nn.Parameter(beta_logits)

        self.ro = nn.Linear(self.hidden_dim * self.n_ro_windows, self.num_classes, bias=True)
        nn.init.xavier_uniform_(self.ro.weight, generator=g)
        nn.init.zeros_(self.ro.bias)

    def forward_with_spikes(
        self,
        x: torch.Tensor,
        *,
        ablate_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run T-tick recurrent LIF rollout. Optionally silence neurons where ablate_mask is True."""
        B, T, _ = x.shape
        H = self.hidden_dim
        mem = torch.zeros((B, H), dtype=x.dtype, device=x.device)
        spk = torch.zeros((B, H), dtype=x.dtype, device=x.device)
        beta = torch.sigmoid(self.beta_logit).unsqueeze(0)
        w_rec = self.W_rec * self.rec_diag_mask
        in_cur = self.fc_in(x)  # [B, T, H]

        keep_mask = None
        if ablate_mask is not None:
            keep_mask = (~ablate_mask.to(device=x.device, dtype=torch.bool)).to(x.dtype).unsqueeze(0)

        spk_list: List[torch.Tensor] = []
        for t in range(T):
            cur_t = in_cur[:, t, :] + spk @ w_rec
            mem = beta * mem + (1.0 - beta) * cur_t
            if keep_mask is not None:
                mem = mem * keep_mask
            spk = fast_sigmoid_spike(mem - 1.0, self.surr_slope)
            if keep_mask is not None:
                spk = spk * keep_mask
            mem = mem * (1.0 - spk.detach())
            spk_list.append(spk)

        O_seq = torch.stack(spk_list, dim=1)  # [B, T, H]
        chunks = torch.chunk(O_seq, self.n_ro_windows, dim=1)
        feat = torch.cat([c.mean(dim=1) for c in chunks], dim=1)  # [B, 4*H]
        logits = self.ro(feat)
        return logits, O_seq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_spikes(x)
        return logits


def train_backprop_rsnn_shd(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    width: int,
    seed: int,
    *,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    l1_spike_weight: float = 0.0,
    target_mean_spikes: float = 7.0,
    label: str = "BP_Std",
    device: Optional[torch.device] = None,
) -> Tuple[BackpropRecurrentSNN, Dict[str, Any]]:
    """Train matched-width Backprop Recurrent SNN with optional spike-rate matching."""
    set_thread_caps()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    dev = device if device is not None else torch.device("cpu")

    model = BackpropRecurrentSNN(
        in_dim=X_tr.shape[2],
        hidden_dim=int(width),
        num_classes=20,
        n_ro_windows=4,
        seed=seed,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.08)

    X_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(dev)
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64)).to(dev)
    T_len = X_t.shape[1]
    target_rate = float(target_mean_spikes) / float(T_len)

    sp_last = 0.0
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(len(X_t))
        ep_sp = []
        for s0 in range(0, len(X_t), batch_size):
            idx = perm[s0 : s0 + batch_size]
            opt.zero_grad()
            logits, O_seq = model.forward_with_spikes(X_t[idx])
            loss_ce = F.cross_entropy(logits, y_t[idx])
            if l1_spike_weight > 0.0:
                # Penalize excess firing above target_rate and per-neuron spike L1 to match PAULA sparsity
                mean_r = O_seq.mean()
                rate_excess = F.relu(mean_r - target_rate)
                loss = loss_ce + l1_spike_weight * (mean_r + 4.0 * rate_excess)
            else:
                loss = loss_ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_sp.append(float(O_seq.detach().sum(dim=1).mean().item()))
        sched.step()
        sp_last = float(np.mean(ep_sp))
        if (ep + 1) % 6 == 0 or (ep + 1) == epochs:
            print(
                f"  [{label} N={width} S={seed}] ep {ep+1}/{epochs} sp={sp_last:.2f}",
                flush=True,
            )

    model.cpu()
    model.eval()
    dt = time.perf_counter() - t0
    meta = {
        "label": label,
        "width": int(width),
        "seed": int(seed),
        "train_time_s": round(dt, 2),
        "train_last_spikes": sp_last,
        "l1_spike_weight": float(l1_spike_weight),
        "epochs": int(epochs),
    }
    return model, meta


def save_bp_checkpoint(model: BackpropRecurrentSNN, meta: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "in_dim": model.in_dim,
            "hidden_dim": model.hidden_dim,
            "num_classes": model.num_classes,
            "n_ro_windows": model.n_ro_windows,
            "surr_slope": model.surr_slope,
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        path,
    )


def load_bp_checkpoint(path: Path) -> Tuple[BackpropRecurrentSNN, Dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = BackpropRecurrentSNN(
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_classes=ckpt["num_classes"],
        n_ro_windows=ckpt["n_ro_windows"],
        surr_slope=ckpt["surr_slope"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.cpu()
    model.eval()
    return model, ckpt.get("meta", {})
