"""PAULA-Cortex v3: Exact Anti-Hebbian Divisive Soft-WTA + Pitch-Equivariant Delay Cortex.

Zero backpropagation (torch.no_grad() used strictly as fast tensor array engine),
zero weight transport, zero replay buffers, exact 10x / 0.1x scale invariance via
local receptive-field divisive dendritic shunting, streaming on-GPU unsupervised
layer training, and order-invariant zero-replay Continual Learning via
ColumnarBlockDecorrelatedReadout.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from frontier_lab.paula_delay_cortex import ColumnarBlockDecorrelatedReadout, PAULADelayCortexV2


def get_compute_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PAULADivisiveSoftWTALayer:
    """Single 2D cortical layer combining divisive patch shunting + exact Anti-Hebbian SoftHebb.

    Supports both 2D image patches (V1/V2/V3) and 2D time-frequency spectro-temporal
    receptive fields (A1/A2/A3 STRFs) with zero autograd and zero labels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int],
        padding: Tuple[int, int],
        *,
        shunting_enabled: bool = True,
        shunting_eps: float = 1e-4,
        center_patch: bool = False,
        bias_theta: float = 0.0,
        act_power: float = 1.0,
        dual_polarity: bool = False,
        device: Optional[torch.device] = None,
        seed: int = 11,
    ):
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        self.padding = (int(padding[0]), int(padding[1]))
        self.shunting_enabled = bool(shunting_enabled)
        self.shunting_eps = float(shunting_eps)
        self.center_patch = bool(center_patch)
        self.bias_theta = float(bias_theta)
        self.act_power = float(act_power)
        self.dual_polarity = bool(dual_polarity)
        self.effective_out_channels = self.out_channels * (2 if self.dual_polarity else 1)
        self.device = device if device is not None else get_compute_device()

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        kh, kw = self.kernel_size
        self.d_patch = self.in_channels * kh * kw
        w_init = torch.randn((self.out_channels, self.in_channels, kh, kw), generator=gen, dtype=torch.float32)
        if self.center_patch:
            w_init = w_init - w_init.mean(dim=(1, 2, 3), keepdim=True)
        w_flat = w_init.view(self.out_channels, -1)
        w_flat = w_flat / (w_flat.norm(dim=1, keepdim=True) + 1e-8)
        self.weight = w_flat.view(self.out_channels, self.in_channels, kh, kw).to(self.device)
        self.ones_kernel = torch.ones((1, self.in_channels, kh, kw), dtype=torch.float32, device=self.device)

        self.last_sparsity: float = 0.0
        self.last_active_units: int = self.out_channels

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dot = F.conv2d(x, self.weight, padding=self.padding)
        if self.center_patch:
            x_sum = F.conv2d(x, self.ones_kernel, padding=self.padding)
            x_mean = x_sum / float(self.d_patch)
            w_sum = self.weight.view(self.out_channels, -1).sum(dim=1).view(1, self.out_channels, 1, 1)
            dot = dot - w_sum * x_mean
            if self.shunting_enabled:
                x_sq = F.conv2d(x * x, self.ones_kernel, padding=self.padding) - float(self.d_patch) * (x_mean * x_mean)
                x_norm = torch.sqrt(torch.clamp(x_sq, min=0.0) + self.shunting_eps * self.shunting_eps)
                w_norm = self.weight.view(self.out_channels, -1).norm(dim=1).view(1, self.out_channels, 1, 1)
                u = dot / (w_norm * x_norm + 1e-8)
            else:
                u = dot
        elif self.shunting_enabled:
            x_sq = F.conv2d(x * x, self.ones_kernel, padding=self.padding)
            x_norm = torch.sqrt(torch.clamp(x_sq, min=0.0) + self.shunting_eps * self.shunting_eps)
            w_norm = self.weight.view(self.out_channels, -1).norm(dim=1).view(1, self.out_channels, 1, 1)
            u = dot / (w_norm * x_norm + 1e-8)
        else:
            u = dot

        u_centered = u - u.mean(dim=1, keepdim=True)
        if self.dual_polarity:
            pos = F.relu(u_centered - self.bias_theta)
            neg = F.relu(-u_centered - self.bias_theta)
            act = torch.cat([pos, neg], dim=1)
        else:
            act = F.relu(u_centered - self.bias_theta)

        if self.act_power != 1.0:
            act = torch.pow(act, self.act_power)

        self.last_sparsity = float((act <= 1e-6).float().mean().item())
        return act

    @torch.no_grad()
    def fit_unsupervised_stream(
        self,
        batch_provider: Callable[[int, int, np.ndarray], torch.Tensor],
        n_total: int,
        *,
        epochs: int = 2,
        batch_size: int = 128,
        patches_per_item: int = 24,
        lr: float = 0.08,
        temp: float = 0.25,
        anti_hebb: bool = True,
        seed: int = 11,
    ) -> Dict[str, float]:
        """Strictly local Anti-Hebbian SoftHebb learning streamed on device (zero multi-GB caches)."""
        rng = np.random.default_rng(int(seed))
        kh, kw = self.kernel_size
        n_batches = max(1, (int(n_total) + batch_size - 1) // batch_size)
        total_steps = max(1, int(epochs) * n_batches)
        step_idx = 0
        mean_cos = 0.0
        used_mask = torch.zeros(self.out_channels, dtype=torch.bool, device=self.device)

        w_flat = self.weight.view(self.out_channels, -1)
        if self.center_patch:
            w_flat.sub_(w_flat.mean(dim=1, keepdim=True))
        w_flat.div_(w_flat.norm(dim=1, keepdim=True) + 1e-8)

        for _ in range(int(epochs)):
            perm = rng.permutation(int(n_total))
            for start in range(0, int(n_total), batch_size):
                end = min(int(n_total), start + batch_size)
                xb = batch_provider(start, end, perm[start:end]).to(self.device)
                patches = F.unfold(xb, kernel_size=self.kernel_size, padding=self.padding)
                b_cur, d_patch, _ = patches.shape
                patches_t = patches.permute(0, 2, 1).reshape(-1, d_patch)

                max_p = min(patches_t.shape[0], b_cur * int(patches_per_item))
                if patches_t.shape[0] > max_p:
                    idx_sub = torch.randperm(patches_t.shape[0], device=self.device)[:max_p]
                    patches_t = patches_t[idx_sub]

                if self.center_patch:
                    patches_t = patches_t - patches_t.mean(dim=1, keepdim=True)

                p_norms = patches_t.norm(dim=1, keepdim=True)
                active = p_norms.squeeze(1) > max(1e-5, self.shunting_eps)
                if not torch.any(active):
                    step_idx += 1
                    continue

                patches_act = patches_t[active]
                x_hat = patches_act / (p_norms[active] + self.shunting_eps)

                # Divisive cosine + Soft-WTA competition
                u = x_hat @ w_flat.T  # [P, C_out]
                mean_cos = float(u.max(dim=1).values.mean().item())
                y = torch.softmax(u / float(temp), dim=1)
                winners = u.argmax(dim=1)
                used_mask[winners] = True

                lr_t = float(lr) * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * step_idx / total_steps)))

                if anti_hebb:
                    # Exact SoftHebb competition: winner attracts (+y_k*), losers repel (-y_k)
                    y_eff = -y
                    rows = torch.arange(len(winners), device=self.device)
                    y_eff[rows, winners] = y[rows, winners]
                else:
                    y_eff = y

                # Normalize per-neuron using positive mass sum(|y_k|) + eps so repulsion sign stays exact
                mass = y.sum(dim=0, keepdim=True).T + 1e-2  # [C_out, 1]
                pos_term = y_eff.T @ x_hat
                yu_sum = (y_eff * u).sum(dim=0, keepdim=True).T
                dw = (pos_term - yu_sum * w_flat) / mass

                w_flat.add_(lr_t * dw)
                if self.center_patch:
                    w_flat.sub_(w_flat.mean(dim=1, keepdim=True))
                w_flat.div_(w_flat.norm(dim=1, keepdim=True) + 1e-8)
                step_idx += 1

        self.weight = w_flat.view(self.out_channels, self.in_channels, kh, kw)
        self.last_active_units = int(used_mask.sum().item())
        return {
            "mean_winner_cos": mean_cos,
            "active_units": float(self.last_active_units),
        }

    @torch.no_grad()
    def fit_unsupervised(self, x_train: torch.Tensor, **kwargs) -> Dict[str, float]:
        return self.fit_unsupervised_stream(
            lambda _s, _e, idx: x_train[idx],
            n_total=len(x_train),
            **kwargs,
        )


class PitchEquivariantPAULAD:
    """Multi-scale resonant PAULA-D cortex with tonotopic pitch-shift equivariance.

    Evaluates shared resonant tonotopic cortical columns across cochlear frequency shifts
    `freq_shifts` (simulating pitch/formant translations of unseen speakers) and pools
    across shifts with ZERO extra trainable parameters and exact 10x/0.1x scale invariance.
    """

    def __init__(
        self,
        n_inputs: int,
        scales: Optional[Sequence[Dict]] = None,
        freq_shifts: Sequence[int] = (-4, 0, 4),
        pool_mode: str = "mean_max",
        n_phases: int = 4,
        shunting_enabled: bool = True,
        shunting_eps: float = 1e-4,
        seed: int = 11,
    ):
        self.n_inputs = int(n_inputs)
        self.freq_shifts = tuple(int(s) for s in freq_shifts)
        self.pool_mode = str(pool_mode)
        self.n_phases = int(n_phases)
        self.shunting_enabled = bool(shunting_enabled)

        if scales is None:
            scales = [
                # Fast onset / transient band-pass resonant scale
                dict(h_neurons=768, fan_in=14, max_in_delay=12, psp_decay=0.50, res_omega_max=2.6, lam_min=1.5, lam_max=6.0),
                # Slow syllable / vowel integrator resonant scale
                dict(h_neurons=768, fan_in=18, max_in_delay=28, psp_decay=0.78, res_omega_max=1.6, lam_min=3.0, lam_max=12.0),
            ]
        self.cortices: List[PAULADelayCortexV2] = []
        for idx, sc in enumerate(scales):
            cfg = dict(sc)
            self.cortices.append(
                PAULADelayCortexV2(
                    n_inputs=self.n_inputs,
                    n_phases=self.n_phases,
                    fan_rec=0,
                    rec_rho=0.0,
                    shunting_enabled=self.shunting_enabled,
                    shunting_eps=shunting_eps,
                    tonotopic_frac=0.80,
                    tonotopic_sigma=8.0,
                    seed=int(seed) + 100 * idx,
                    **cfg,
                )
            )
        mult = 2 if self.pool_mode == "mean_max" else 1
        self.base_dim = sum(c.feat_dim for c in self.cortices)
        self.feat_dim = self.base_dim * mult
        self.last_sparsity: float = 0.0
        self.last_synops_per_sample: float = 0.0

    @staticmethod
    def _shift_channels(X: np.ndarray, shift: int) -> np.ndarray:
        if shift == 0:
            return X
        out = np.zeros_like(X)
        if shift > 0:
            out[:, :, shift:] = X[:, :, :-shift]
        else:
            out[:, :, :shift] = X[:, :, -shift:]
        return out

    def forward(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        shift_feats = []
        sp_list, sy_list = [], []
        for sh in self.freq_shifts:
            Xs = self._shift_channels(X_arr, sh)
            parts = []
            sy_tot = 0.0
            sp_num, sp_den = 0.0, 0.0
            for ctx in self.cortices:
                f = ctx.forward(Xs)
                if self.shunting_enabled:
                    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
                parts.append(f)
                sp_num += ctx.h_neurons * ctx.last_sparsity
                sp_den += ctx.h_neurons
                sy_tot += ctx.last_synops_per_sample
            shift_feats.append(np.concatenate(parts, axis=1))
            sp_list.append(sp_num / max(1.0, sp_den))
            sy_list.append(sy_tot)

        stack = np.stack(shift_feats, axis=0)  # [S, N, D_base]
        self.last_sparsity = float(np.mean(sp_list))
        self.last_synops_per_sample = float(np.sum(sy_list))
        mean_f = stack.mean(axis=0)
        if self.pool_mode == "mean_max":
            max_f = stack.max(axis=0)
            out = np.concatenate([mean_f, max_f], axis=1)
        elif self.pool_mode == "max":
            out = stack.max(axis=0)
        else:
            out = mean_f
        if self.shunting_enabled:
            out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
        return out


class PAULAAuditorySTRFCortex:
    """3-Layer Anti-Hebbian SoftHebb Spectro-Temporal Delay-Patch Cortex for SHD Audio."""

    def __init__(
        self,
        psp_decay: float = 0.65,
        c1: int = 64,
        c2: int = 192,
        c3: int = 384,
        shunting_enabled: bool = True,
        shunting_eps: float = 1e-4,
        bias_theta: float = 0.0,
        act_power: float = 1.0,
        dual_polarity: bool = True,
        temp: float = 0.25,
        lr: float = 0.12,
        unsupervised_epochs: int = 3,
        freeze_random: bool = False,
        n_phases: int = 4,
        n_freq_bands: int = 10,
        include_l2: bool = False,
        seed: int = 11,
        device: Optional[str] = None,
    ):
        self.psp_decay = float(psp_decay)
        self.shunting_enabled = bool(shunting_enabled)
        self.temp = float(temp)
        self.lr = float(lr)
        self.unsupervised_epochs = int(unsupervised_epochs)
        self.freeze_random = bool(freeze_random)
        self.n_phases = int(n_phases)
        self.n_freq_bands = int(n_freq_bands)
        self.include_l2 = bool(include_l2)
        self.seed = int(seed)
        self.device = get_compute_device(device)

        self.l1 = PAULADivisiveSoftWTALayer(
            in_channels=1,
            out_channels=c1,
            kernel_size=(5, 7),
            padding=(2, 3),
            shunting_enabled=shunting_enabled,
            shunting_eps=shunting_eps,
            center_patch=True,
            bias_theta=bias_theta,
            act_power=act_power,
            dual_polarity=dual_polarity,
            device=self.device,
            seed=seed,
        )
        self.l2 = PAULADivisiveSoftWTALayer(
            in_channels=self.l1.effective_out_channels,
            out_channels=c2,
            kernel_size=(5, 5),
            padding=(2, 2),
            shunting_enabled=shunting_enabled,
            shunting_eps=shunting_eps,
            center_patch=False,
            bias_theta=bias_theta,
            act_power=act_power,
            dual_polarity=dual_polarity,
            device=self.device,
            seed=seed + 101,
        )
        self.l3 = PAULADivisiveSoftWTALayer(
            in_channels=self.l2.effective_out_channels,
            out_channels=c3,
            kernel_size=(3, 5),
            padding=(1, 2),
            shunting_enabled=shunting_enabled,
            shunting_eps=shunting_eps,
            center_patch=False,
            bias_theta=bias_theta,
            act_power=act_power,
            dual_polarity=False,
            device=self.device,
            seed=seed + 202,
        )
        self.feat_dim = self.l3.effective_out_channels * self.n_phases * self.n_freq_bands * 2
        if self.include_l2:
            self.feat_dim += self.l2.effective_out_channels * self.n_phases * self.n_freq_bands
        self.last_sparsity: float = 0.0
        self.fit_stats: Dict[str, Dict[str, float]] = {}

    @torch.no_grad()
    def _to_cochlear_sheet(self, X: np.ndarray) -> torch.Tensor:
        X_arr = np.maximum(np.asarray(X, dtype=np.float32), 0.0)
        t_tensor = torch.from_numpy(X_arr)
        if self.psp_decay > 0.0:
            out = torch.empty_like(t_tensor)
            cur = torch.zeros_like(t_tensor[:, 0, :])
            for t in range(t_tensor.shape[1]):
                cur = self.psp_decay * cur + t_tensor[:, t, :]
                out[:, t, :] = cur
            t_tensor = out
        return t_tensor.unsqueeze(1)

    @torch.no_grad()
    def fit_unsupervised(self, X_train: np.ndarray, batch_size: int = 128) -> Dict[str, Dict[str, float]]:
        x_sheet = self._to_cochlear_sheet(X_train)
        n = len(x_sheet)
        if not self.freeze_random and self.unsupervised_epochs > 0:
            self.fit_stats["l1"] = self.l1.fit_unsupervised_stream(
                lambda _s, _e, idx: x_sheet[idx], n,
                epochs=self.unsupervised_epochs, batch_size=batch_size,
                patches_per_item=24, lr=self.lr, temp=self.temp, anti_hebb=True, seed=self.seed,
            )
            self.fit_stats["l2"] = self.l2.fit_unsupervised_stream(
                lambda _s, _e, idx: F.max_pool2d(self.l1.forward(x_sheet[idx].to(self.device)), 2, 2),
                n, epochs=self.unsupervised_epochs, batch_size=batch_size,
                patches_per_item=20, lr=self.lr, temp=self.temp, anti_hebb=True, seed=self.seed + 101,
            )
            self.fit_stats["l3"] = self.l3.fit_unsupervised_stream(
                lambda _s, _e, idx: F.max_pool2d(
                    self.l2.forward(F.max_pool2d(self.l1.forward(x_sheet[idx].to(self.device)), 2, 2)), 2, 2
                ),
                n, epochs=self.unsupervised_epochs, batch_size=batch_size,
                patches_per_item=16, lr=self.lr, temp=self.temp, anti_hebb=True, seed=self.seed + 202,
            )
        return self.fit_stats

    @torch.no_grad()
    def extract_features(self, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
        x_sheet = self._to_cochlear_sheet(X)
        feats = []
        sp_vals = []
        for i in range(0, len(x_sheet), batch_size):
            xb = x_sheet[i : i + batch_size].to(self.device)
            a1 = F.max_pool2d(self.l1.forward(xb), kernel_size=2, stride=2)
            sp1 = self.l1.last_sparsity
            a2 = F.max_pool2d(self.l2.forward(a1), kernel_size=2, stride=2)
            sp2 = self.l2.last_sparsity
            a3 = self.l3.forward(a2)
            sp3 = self.l3.last_sparsity
            sp_vals.append((sp1 + sp2 + sp3) / 3.0)

            a3_cpu = a3.cpu()
            p3_max = F.adaptive_max_pool2d(a3_cpu, (self.n_phases, self.n_freq_bands)).flatten(1)
            p3_avg = F.adaptive_avg_pool2d(a3_cpu, (self.n_phases, self.n_freq_bands)).flatten(1)
            if self.include_l2:
                a2_cpu = a2.cpu()
                p2_max = F.adaptive_max_pool2d(a2_cpu, (self.n_phases, self.n_freq_bands)).flatten(1)
                vec = torch.cat([p3_max, p3_avg, p2_max], dim=1)
            else:
                vec = torch.cat([p3_max, p3_avg], dim=1)

            if self.shunting_enabled:
                vec = vec / (vec.norm(dim=1, keepdim=True) + 1e-8)
            feats.append(vec.numpy())

        self.last_sparsity = float(np.mean(sp_vals)) if sp_vals else 0.0
        return np.concatenate(feats, axis=0).astype(np.float64)


class PAULADivisiveVisionCortex:
    """3-Layer Anti-Hebbian Divisive Soft-WTA Visual Cortex (V1 -> V2 -> V3) with Streaming MPS."""

    def __init__(
        self,
        in_channels: int = 3,
        c1: int = 96,
        c2: int = 256,
        c3: int = 768,
        use_zca: bool = True,
        zca_eps: float = 0.1,
        shunting_enabled: bool = True,
        shunting_eps: float = 1e-4,
        bias_theta: float = 0.0,
        act_power: float = 1.0,
        dual_polarity: bool = True,
        temp: float = 0.25,
        lr: float = 0.10,
        unsupervised_epochs: int = 2,
        max_train_unsupervised: int = 12000,
        pool_grid: Tuple[int, int] = (3, 1),
        freeze_random: bool = False,
        seed: int = 11,
        device: Optional[str] = None,
    ):
        self.in_channels = int(in_channels)
        self.use_zca = bool(use_zca)
        self.zca_eps = float(zca_eps)
        self.shunting_enabled = bool(shunting_enabled)
        self.temp = float(temp)
        self.lr = float(lr)
        self.unsupervised_epochs = int(unsupervised_epochs)
        self.max_train_unsupervised = int(max_train_unsupervised)
        self.pool_grid = (int(pool_grid[0]), int(pool_grid[1]))
        self.freeze_random = bool(freeze_random)
        self.seed = int(seed)
        self.device = get_compute_device(device)

        self.zca_mean: Optional[torch.Tensor] = None
        self.zca_mat: Optional[torch.Tensor] = None

        self.v1 = PAULADivisiveSoftWTALayer(
            in_channels=self.in_channels,
            out_channels=c1,
            kernel_size=(5, 5),
            padding=(2, 2),
            shunting_enabled=shunting_enabled,
            shunting_eps=shunting_eps,
            center_patch=True,
            bias_theta=bias_theta,
            act_power=act_power,
            dual_polarity=dual_polarity,
            device=self.device,
            seed=seed,
        )
        self.v2 = PAULADivisiveSoftWTALayer(
            in_channels=self.v1.effective_out_channels,
            out_channels=c2,
            kernel_size=(3, 3),
            padding=(1, 1),
            shunting_enabled=shunting_enabled,
            shunting_eps=shunting_eps,
            center_patch=False,
            bias_theta=bias_theta,
            act_power=act_power,
            dual_polarity=dual_polarity,
            device=self.device,
            seed=seed + 101,
        )
        self.v3 = PAULADivisiveSoftWTALayer(
            in_channels=self.v2.effective_out_channels,
            out_channels=c3,
            kernel_size=(3, 3),
            padding=(1, 1),
            shunting_enabled=shunting_enabled,
            shunting_eps=shunting_eps,
            center_patch=False,
            bias_theta=bias_theta,
            act_power=act_power,
            dual_polarity=False,
            device=self.device,
            seed=seed + 202,
        )
        g_avg, g_max = self.pool_grid
        self.feat_dim = (
            self.v3.effective_out_channels * (g_avg * g_avg + g_max * g_max)
            + self.v2.effective_out_channels * 4
        )
        self.last_sparsity: float = 0.0
        self.fit_stats: Dict[str, Dict[str, float]] = {}

    @torch.no_grad()
    def _contrast_norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.shunting_enabled:
            mu = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True) + 1e-6
            return (x - mu) / std
        return x

    @torch.no_grad()
    def _fit_zca(self, x_normed: torch.Tensor) -> None:
        n = min(len(x_normed), 16000)
        flat = x_normed[:n].reshape(n, -1).to(torch.float64)
        mean = flat.mean(dim=0, keepdim=True)
        xc = flat - mean
        cov = (xc.T @ xc) / float(n)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        inv_sqrt = 1.0 / torch.sqrt(torch.clamp(eigvals, min=0.0) + float(self.zca_eps))
        zca = (eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.T
        self.zca_mean = mean.to(torch.float32).to(self.device)
        self.zca_mat = zca.to(torch.float32).to(self.device)

    @torch.no_grad()
    def _preprocess_batch(self, x_cpu: torch.Tensor) -> torch.Tensor:
        x_dev = x_cpu.to(self.device)
        xn = self._contrast_norm(x_dev)
        if self.use_zca and self.zca_mat is not None and self.zca_mean is not None:
            b, c, h, w = xn.shape
            xn = ((xn.reshape(b, -1) - self.zca_mean) @ self.zca_mat).reshape(b, c, h, w)
        return xn

    @torch.no_grad()
    def fit_unsupervised(self, X_train: np.ndarray, batch_size: int = 128) -> Dict[str, Dict[str, float]]:
        rng = np.random.default_rng(self.seed + 555)
        n_all = len(X_train)
        n_sub = min(n_all, self.max_train_unsupervised)
        sub_idx = rng.choice(n_all, size=n_sub, replace=False) if n_sub < n_all else np.arange(n_all)
        x_sub = torch.from_numpy(np.asarray(X_train[sub_idx], dtype=np.float32))

        if self.use_zca:
            norm_chunks = [self._contrast_norm(x_sub[i : i + 512]) for i in range(0, n_sub, 512)]
            self._fit_zca(torch.cat(norm_chunks, dim=0))

        if not self.freeze_random and self.unsupervised_epochs > 0:
            self.fit_stats["v1"] = self.v1.fit_unsupervised_stream(
                lambda _s, _e, idx: self._preprocess_batch(x_sub[idx]),
                n_sub, epochs=self.unsupervised_epochs, batch_size=batch_size,
                patches_per_item=24, lr=self.lr, temp=self.temp, anti_hebb=True, seed=self.seed,
            )
            self.fit_stats["v2"] = self.v2.fit_unsupervised_stream(
                lambda _s, _e, idx: F.max_pool2d(self.v1.forward(self._preprocess_batch(x_sub[idx])), 2, 2),
                n_sub, epochs=self.unsupervised_epochs, batch_size=batch_size,
                patches_per_item=20, lr=self.lr, temp=self.temp, anti_hebb=True, seed=self.seed + 101,
            )
            self.fit_stats["v3"] = self.v3.fit_unsupervised_stream(
                lambda _s, _e, idx: F.max_pool2d(
                    self.v2.forward(F.max_pool2d(self.v1.forward(self._preprocess_batch(x_sub[idx])), 2, 2)), 2, 2
                ),
                n_sub, epochs=self.unsupervised_epochs, batch_size=batch_size,
                patches_per_item=16, lr=self.lr, temp=self.temp, anti_hebb=True, seed=self.seed + 202,
            )
        return self.fit_stats

    @torch.no_grad()
    def extract_features(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        x_raw = torch.from_numpy(np.asarray(X, dtype=np.float32))
        g_avg, g_max = self.pool_grid
        feats = []
        sp_vals = []
        for i in range(0, len(x_raw), batch_size):
            xb = self._preprocess_batch(x_raw[i : i + batch_size])
            a1 = F.max_pool2d(self.v1.forward(xb), kernel_size=2, stride=2)
            sp1 = self.v1.last_sparsity
            a2 = F.max_pool2d(self.v2.forward(a1), kernel_size=2, stride=2)
            sp2 = self.v2.last_sparsity
            a3 = self.v3.forward(a2)
            sp3 = self.v3.last_sparsity
            sp_vals.append((sp1 + sp2 + sp3) / 3.0)

            a3_cpu = a3.cpu()
            a2_cpu = a2.cpu()
            p3_avg = F.adaptive_avg_pool2d(a3_cpu, (g_avg, g_avg)).flatten(1)
            p3_max = F.adaptive_max_pool2d(a3_cpu, (g_max, g_max)).flatten(1)
            p2_max = F.adaptive_max_pool2d(a2_cpu, (2, 2)).flatten(1)
            vec = torch.cat([p3_avg, p3_max, p2_max], dim=1)
            if self.shunting_enabled:
                vec = vec / (vec.norm(dim=1, keepdim=True) + 1e-8)
            feats.append(vec.numpy())

        self.last_sparsity = float(np.mean(sp_vals)) if sp_vals else 0.0
        return np.concatenate(feats, axis=0).astype(np.float64)


class PAULAKrotovVisionCortex:
    """Biologically grounded LGN Patch-ZCA + Divisive Shunting + Krotov Runner-Up WTA Vision Cortex.

    Architecture (0% backprop, 0% labels in feature learning, exact 10x/0.1x illumination invariance):
      1. Scale-invariant per-image contrast normalization (when shunting_enabled=True).
      2. Patch extraction + per-patch divisive contrast normalization + zero-label Patch-ZCA.
      3. V1 (K1 filters) learned online via Krotov-Hopfield Runner-Up Anti-Hebbian WTA
         (+1 winner, -delta on k=2 runner-up, 0 on rest) + sparse Triangle competition.
      4. Optional V2 (K2 filters on pooled 3x3 V1 neighborhoods) learned via Krotov-WTA.
      5. Quadrant / multi-scale pooling -> ColumnarBlockDecorrelatedReadout (0% replay Class-IL).
    """

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 6,
        k1: int = 1200,
        k2: int = 512,
        use_v2: bool = True,
        dual_polarity: bool = False,
        shunting_enabled: bool = True,
        post_zca_l2: bool = False,
        encoding: str = "triangle_dist",
        cn_eps: float = 0.08,
        zca_eps: float = 0.1,
        krotov_delta: float = 0.25,
        lr: float = 0.08,
        krotov_epochs: int = 6,
        freeze_random: bool = False,
        seed: int = 11,
        device: Optional[str] = None,
    ):
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.k1 = int(k1)
        self.k2 = int(k2)
        self.use_v2 = bool(use_v2)
        self.dual_polarity = bool(dual_polarity)
        self.shunting_enabled = bool(shunting_enabled)
        self.post_zca_l2 = bool(post_zca_l2)
        self.encoding = str(encoding)
        self.cn_eps = float(cn_eps)
        self.zca_eps = float(zca_eps)
        self.krotov_delta = float(krotov_delta)
        self.lr = float(lr)
        self.krotov_epochs = int(krotov_epochs)
        self.freeze_random = bool(freeze_random)
        self.seed = int(seed)
        self.device = get_compute_device(device)

        self.d1 = self.in_channels * self.patch_size * self.patch_size
        self.zca_mean: Optional[torch.Tensor] = None
        self.zca_mat: Optional[torch.Tensor] = None
        self.w1: Optional[torch.Tensor] = None  # [K1, d1]
        self.w2: Optional[torch.Tensor] = None  # [K2, K1_eff * 9]
        self.p1_norm_scale: float = 1.0
        self.p2_norm_scale: float = 1.0

        k1_eff = self.k1 * (2 if self.dual_polarity else 1)
        self.feat_dim = k1_eff * 4 + (self.k2 * 4 if self.use_v2 else 0)
        self.last_sparsity: float = 0.0
        self.fit_stats: Dict[str, float] = {}

    @torch.no_grad()
    def _image_norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.shunting_enabled:
            mu = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True) + 1e-6
            return (x - mu) / std
        return x

    @torch.no_grad()
    def _normalize_patches(self, p: torch.Tensor) -> torch.Tensor:
        if self.shunting_enabled:
            pm = p.mean(dim=-1, keepdim=True)
            pv = p.var(dim=-1, keepdim=True, unbiased=False)
            return (p - pm) / torch.sqrt(pv + self.cn_eps)
        return p

    @torch.no_grad()
    def _krotov_fit(
        self,
        patches: torch.Tensor,
        k_units: int,
        epochs: int,
        lr: float,
        delta: float,
        seed: int,
        batch_size: int = 1024,
    ) -> Tuple[torch.Tensor, float, int]:
        """Train unit-norm dictionary [K, D] with Krotov runner-up anti-Hebbian WTA."""
        n_p, d = patches.shape
        rng = np.random.default_rng(int(seed))
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        if self.freeze_random or epochs <= 0:
            w = torch.randn((k_units, d), generator=gen, dtype=torch.float32)
            w = w / (w.norm(dim=1, keepdim=True) + 1e-8)
            return w.to(self.device), 0.0, k_units

        # Initialize from random whitened unit patches (or K-means++ like spread) -> unit sphere
        init_idx = rng.choice(n_p, size=min(k_units, n_p), replace=(k_units > n_p))
        w = patches[init_idx].clone().to(self.device)
        if len(w) < k_units:
            extra = torch.randn((k_units - len(w), d), generator=gen, dtype=torch.float32, device=self.device)
            w = torch.cat([w, extra], dim=0)
        w.div_(w.norm(dim=1, keepdim=True) + 1e-8)

        p_dev = patches.to(self.device)
        p_unit = p_dev / (p_dev.norm(dim=1, keepdim=True) + 1e-8)

        total_steps = max(1, epochs * ((n_p + batch_size - 1) // batch_size))
        step_idx = 0
        used_mask = torch.zeros(k_units, dtype=torch.bool, device=self.device)
        mean_cos = 0.0

        for _ in range(int(epochs)):
            perm = torch.from_numpy(rng.permutation(n_p)).to(self.device)
            for s0 in range(0, n_p, batch_size):
                idx = perm[s0 : min(n_p, s0 + batch_size)]
                xb = p_unit[idx]  # [B, d]
                u = xb @ w.T  # [B, K]
                top2 = torch.topk(u, k=min(2, k_units), dim=1)
                win1 = top2.indices[:, 0]
                used_mask[win1] = True
                mean_cos = float(top2.values[:, 0].mean().item())

                m = torch.zeros_like(u)
                rows = torch.arange(len(xb), device=self.device)
                m[rows, win1] = 1.0
                if delta > 0.0 and k_units >= 2:
                    win2 = top2.indices[:, 1]
                    m[rows, win2] = -float(delta)

                lr_t = float(lr) * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * step_idx / total_steps)))
                mass = m.abs().sum(dim=0, keepdim=True).T + 1.0
                dw = (m.T @ xb - (m * u).sum(dim=0, keepdim=True).T * w) / mass
                w.add_(lr_t * dw)
                w.div_(w.norm(dim=1, keepdim=True) + 1e-8)
                step_idx += 1

        return w, mean_cos, int(used_mask.sum().item())

    @torch.no_grad()
    def _encode_triangle(self, p: torch.Tensor, w: torch.Tensor, w_scale: float) -> torch.Tensor:
        if self.encoding == "triangle_dist":
            ws = w * float(w_scale)
            p_sq = (p * p).sum(dim=1, keepdim=True)
            w_sq = (ws * ws).sum(dim=1, keepdim=True).T
            d_sq = torch.clamp(p_sq + w_sq - 2.0 * (p @ ws.T), min=0.0)
            dist = torch.sqrt(d_sq + 1e-8)
            mu = dist.mean(dim=1, keepdim=True)
            if self.dual_polarity:
                return torch.cat([F.relu(mu - dist), F.relu(dist - mu)], dim=1)
            return F.relu(mu - dist)
        u = p @ w.T
        u_c = u - u.mean(dim=1, keepdim=True)
        if self.dual_polarity:
            return torch.cat([F.relu(u_c), F.relu(-u_c)], dim=1)
        return F.relu(u_c)

    @staticmethod
    @torch.no_grad()
    def _sample_patches_fast(
        xs: torch.Tensor, per_img: int, p_sz: int, n_patches: int, rng: np.random.Generator
    ) -> torch.Tensor:
        unf = F.unfold(xs, kernel_size=p_sz, stride=1)  # [N, D, L*L]
        n_imgs, d, l_tot = unf.shape
        col_idx = torch.from_numpy(rng.integers(0, l_tot, size=(n_imgs, per_img)))
        row_idx = torch.arange(n_imgs)[:, None].expand(n_imgs, per_img)
        picked = unf.permute(0, 2, 1)[row_idx, col_idx].reshape(-1, d)
        return picked[:n_patches]

    @torch.no_grad()
    def _v1_encode_batch(self, x_img: torch.Tensor) -> torch.Tensor:
        b, _, h, w_im = x_img.shape
        l_h = h - self.patch_size + 1
        l_w = w_im - self.patch_size + 1
        xn = self._image_norm(x_img.to(self.device))
        unf = F.unfold(xn, kernel_size=self.patch_size, stride=1)  # [B, d1, L*L]
        p = unf.permute(0, 2, 1).reshape(-1, self.d1)
        p = self._normalize_patches(p)
        if self.zca_mat is not None and self.zca_mean is not None:
            p = (p - self.zca_mean) @ self.zca_mat
        if self.post_zca_l2 and self.shunting_enabled:
            p = p / (p.norm(dim=1, keepdim=True) + 1e-6)
        act = self._encode_triangle(p, self.w1, self.p1_norm_scale)
        return act.view(b, l_h, l_w, -1).permute(0, 3, 1, 2)

    @torch.no_grad()
    def fit_unsupervised(self, X_train: np.ndarray, n_patches: int = 80000) -> Dict[str, float]:
        rng = np.random.default_rng(self.seed + 888)
        n_imgs = min(len(X_train), 10000)
        img_idx = rng.choice(len(X_train), size=n_imgs, replace=False)
        xs = self._image_norm(torch.from_numpy(np.asarray(X_train[img_idx], dtype=np.float32)))

        # Sample random patches vectorized (zero Python double-loop overhead)
        p_sz = self.patch_size
        per_img = max(2, (n_patches + n_imgs - 1) // n_imgs)
        h_lim = xs.shape[2] - p_sz + 1
        w_lim = xs.shape[3] - p_sz + 1
        img_ids = np.repeat(np.arange(n_imgs), per_img)[:n_patches]
        rs = rng.integers(0, h_lim, size=len(img_ids))
        cs = rng.integers(0, w_lim, size=len(img_ids))
        p_samp = torch.stack(
            [xs[ii, :, r0 : r0 + p_sz, c0 : c0 + p_sz].reshape(-1) for ii, r0, c0 in zip(img_ids, rs, cs)],
            dim=0,
        ) if len(img_ids) <= 4000 else self._sample_patches_fast(xs, per_img, p_sz, n_patches, rng)
        p_norm = self._normalize_patches(p_samp)

        # Fit zero-label local Patch-ZCA
        p64 = p_norm.to(torch.float64)
        mean = p64.mean(dim=0, keepdim=True)
        pc = p64 - mean
        cov = (pc.T @ pc) / float(len(p64))
        eigvals, eigvecs = torch.linalg.eigh(cov)
        inv_sqrt = 1.0 / torch.sqrt(torch.clamp(eigvals, min=0.0) + float(self.zca_eps))
        zca = (eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.T
        self.zca_mean = mean.to(torch.float32).to(self.device)
        self.zca_mat = zca.to(torch.float32).to(self.device)

        p_zca = ((p_norm.to(self.device) - self.zca_mean) @ self.zca_mat).cpu()
        self.p1_norm_scale = 1.0 if self.post_zca_l2 else float(p_zca.norm(dim=1).mean().item())
        self.w1, cos1, act1 = self._krotov_fit(
            p_zca, k_units=self.k1, epochs=self.krotov_epochs,
            lr=self.lr, delta=self.krotov_delta, seed=self.seed,
        )
        self.fit_stats = {"v1_cos": cos1, "v1_active": float(act1)}

        if self.use_v2:
            # Sample 3x3 patches from pooled V1 activation maps over 4000 images
            n_v2_imgs = min(len(X_train), 4000)
            v2_idx = rng.choice(len(X_train), size=n_v2_imgs, replace=False)
            p2_list = []
            for start in range(0, n_v2_imgs, 256):
                xb = torch.from_numpy(np.asarray(X_train[v2_idx[start : start + 256]], dtype=np.float32))
                v1_map = self._v1_encode_batch(xb)
                v1_pool = F.avg_pool2d(v1_map, kernel_size=3, stride=3)  # ~9x9
                u2 = F.unfold(v1_pool, kernel_size=3, stride=1)  # [B, K1_eff*9, L2*L2]
                b_c, d2, l2_n = u2.shape
                u2_t = u2.permute(0, 2, 1).reshape(-1, d2)
                sel = torch.randperm(len(u2_t), device=u2_t.device)[: min(len(u2_t), b_c * 8)]
                p2_list.append(u2_t[sel].cpu())
            p2_all = torch.cat(p2_list, dim=0)
            p2_c = p2_all - p2_all.mean(dim=1, keepdim=True)
            self.p2_norm_scale = 1.0 if self.post_zca_l2 else float(p2_c.norm(dim=1).mean().item())
            self.w2, cos2, act2 = self._krotov_fit(
                p2_c, k_units=self.k2, epochs=max(2, self.krotov_epochs - 1),
                lr=self.lr, delta=self.krotov_delta, seed=self.seed + 101,
            )
            self.fit_stats.update({"v2_cos": cos2, "v2_active": float(act2)})

        return self.fit_stats

    @staticmethod
    @torch.no_grad()
    def _quadrant_pool_2x2(feat_map: torch.Tensor) -> torch.Tensor:
        mh = max(1, feat_map.shape[2] // 2)
        mw = max(1, feat_map.shape[3] // 2)
        return torch.cat([
            feat_map[:, :, :mh, :mw].mean(dim=(2, 3)),
            feat_map[:, :, :mh, mw:].mean(dim=(2, 3)),
            feat_map[:, :, mh:, :mw].mean(dim=(2, 3)),
            feat_map[:, :, mh:, mw:].mean(dim=(2, 3)),
        ], dim=1)

    @torch.no_grad()
    def extract_features(self, X: np.ndarray, batch_size: int = 256, return_v1_too: bool = False):
        x_raw = torch.from_numpy(np.asarray(X, dtype=np.float32))
        feats = []
        feats_v1 = []
        sp_vals = []
        for i in range(0, len(x_raw), batch_size):
            xb = x_raw[i : i + batch_size]
            v1_map = self._v1_encode_batch(xb)
            sp1 = float((v1_map <= 1e-6).float().mean().item())
            v1_quad = self._quadrant_pool_2x2(v1_map)
            if return_v1_too:
                v1_out = v1_quad / (v1_quad.norm(dim=1, keepdim=True) + 1e-8) if self.shunting_enabled else v1_quad
                feats_v1.append(v1_out.cpu().numpy())

            if self.use_v2 and self.w2 is not None:
                v1_pool = F.avg_pool2d(v1_map, kernel_size=3, stride=3)
                b_c, k_e, hp, wp = v1_pool.shape
                u2 = F.unfold(v1_pool, kernel_size=3, stride=1)  # [B, k_e*9, L2*L2]
                p2 = u2.permute(0, 2, 1).reshape(-1, k_e * 9)
                p2 = p2 - p2.mean(dim=1, keepdim=True)
                if self.post_zca_l2 and self.shunting_enabled:
                    p2 = p2 / (p2.norm(dim=1, keepdim=True) + 1e-6)
                if self.encoding == "triangle_dist":
                    ws2 = self.w2 * float(self.p2_norm_scale)
                    p2_sq = (p2 * p2).sum(dim=1, keepdim=True)
                    w2_sq = (ws2 * ws2).sum(dim=1, keepdim=True).T
                    d2 = torch.sqrt(torch.clamp(p2_sq + w2_sq - 2.0 * (p2 @ ws2.T), min=0.0) + 1e-8)
                    act2 = F.relu(d2.mean(dim=1, keepdim=True) - d2)
                else:
                    z2 = p2 @ self.w2.T
                    act2 = F.relu(z2 - z2.mean(dim=1, keepdim=True))
                sp2 = float((act2 <= 1e-6).float().mean().item())
                sp_vals.append(0.5 * (sp1 + sp2))
                l_side = hp - 2
                v2_map = act2.view(b_c, l_side, wp - 2, self.k2).permute(0, 3, 1, 2)
                v2_quad = self._quadrant_pool_2x2(v2_map)
                vec = torch.cat([v1_quad, v2_quad], dim=1)
            else:
                sp_vals.append(sp1)
                vec = v1_quad

            if self.shunting_enabled:
                vec = vec / (vec.norm(dim=1, keepdim=True) + 1e-8)
            feats.append(vec.cpu().numpy())

        self.last_sparsity = float(np.mean(sp_vals)) if sp_vals else 0.0
        out_main = np.concatenate(feats, axis=0).astype(np.float64)
        if return_v1_too:
            return np.concatenate(feats_v1, axis=0).astype(np.float64), out_main
        return out_main
