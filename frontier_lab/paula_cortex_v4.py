"""PAULA-Cortex v4: Multi-Scale Whitened-Bottleneck Krotov Vision, True Continual Hidden
Plasticity (Critical-Period & Novelty Neurogenesis), Fixed A1 Krotov-STRF, and Joint
Pitch+Time Equivariant PAULA-D Cortices.

Strict invariants:
  - 0% backpropagation / autograd (torch.no_grad() used strictly as fast tensor engine).
  - 0% replay buffers in Continual Learning.
  - 0% labels or future-task unlabeled peeking in continual hidden representation protocols.
  - Exact 10x / 0.1x scale invariance via local divisive shunting normalization.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from frontier_lab.paula_cortex_v3 import PAULAKrotovVisionCortex, get_compute_device
from frontier_lab.paula_delay_cortex import ColumnarBlockDecorrelatedReadout, PAULADelayCortexV2


def _krotov_wta_fit(
    patches: torch.Tensor,
    k_units: int,
    epochs: int,
    lr: float,
    delta: float,
    seed: int,
    device: torch.device,
    batch_size: int = 1024,
    freeze_random: bool = False,
) -> Tuple[torch.Tensor, float, int]:
    """Train unit-norm prototype dictionary [K, D] via Krotov-Hopfield runner-up WTA.

    Winner receives +1.0 Hebbian attraction, runner-up (k=2) receives -delta
    anti-Hebbian repulsion, and all remaining K-2 units receive 0.0.
    """
    n_p, d = patches.shape
    rng = np.random.default_rng(int(seed))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    if freeze_random or epochs <= 0:
        w = torch.randn((k_units, d), generator=gen, dtype=torch.float32)
        w = w / (w.norm(dim=1, keepdim=True) + 1e-8)
        return w.to(device), 0.0, k_units

    init_idx = rng.choice(n_p, size=min(k_units, n_p), replace=(k_units > n_p))
    w = patches[init_idx].clone().to(device)
    if len(w) < k_units:
        extra = torch.randn((k_units - len(w), d), generator=gen, dtype=torch.float32, device=device)
        w = torch.cat([w, extra], dim=0)
    w.div_(w.norm(dim=1, keepdim=True) + 1e-8)

    p_dev = patches.to(device)
    p_unit = p_dev / (p_dev.norm(dim=1, keepdim=True) + 1e-8)

    total_steps = max(1, int(epochs) * ((n_p + batch_size - 1) // batch_size))
    step_idx = 0
    used_mask = torch.zeros(k_units, dtype=torch.bool, device=device)
    mean_cos = 0.0

    for _ in range(int(epochs)):
        perm = torch.from_numpy(rng.permutation(n_p)).to(device)
        for s0 in range(0, n_p, batch_size):
            idx = perm[s0 : min(n_p, s0 + batch_size)]
            xb = p_unit[idx]
            u = xb @ w.T
            top2 = torch.topk(u, k=min(2, k_units), dim=1)
            win1 = top2.indices[:, 0]
            used_mask[win1] = True
            mean_cos = float(top2.values[:, 0].mean().item())

            m = torch.zeros_like(u)
            rows = torch.arange(len(xb), device=device)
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


def _fit_patch_zca(patches_norm: torch.Tensor, zca_eps: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute zero-label Patch-ZCA transform (mean, ZCA matrix) in float64 -> float32."""
    p64 = patches_norm.to(torch.float64)
    mean = p64.mean(dim=0, keepdim=True)
    pc = p64 - mean
    cov = (pc.T @ pc) / float(max(1, len(p64)))
    eigvals, eigvecs = torch.linalg.eigh(cov)
    inv_sqrt = 1.0 / torch.sqrt(torch.clamp(eigvals, min=0.0) + float(zca_eps))
    zca = (eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.T
    return mean.to(torch.float32).to(device), zca.to(torch.float32).to(device)


def _grid_pool_2d(feat_map: torch.Tensor, gh: int, gw: int, pool_mode: str = "avg") -> torch.Tensor:
    """Pure on-device slicing grid pooler (avoids MPS adaptive pool divisibility errors)."""
    b, c, h, w = feat_map.shape
    gh_eff = min(int(gh), h)
    gw_eff = min(int(gw), w)
    r_edges = np.linspace(0, h, gh_eff + 1, dtype=int)
    c_edges = np.linspace(0, w, gw_eff + 1, dtype=int)
    blocks: List[torch.Tensor] = []
    for ri in range(gh_eff):
        r0, r1 = int(r_edges[ri]), int(r_edges[ri + 1])
        for ci in range(gw_eff):
            c0, c1 = int(c_edges[ci]), int(c_edges[ci + 1])
            cell = feat_map[:, :, r0:r1, c0:c1]
            if pool_mode == "l2":
                blocks.append(torch.sqrt((cell * cell).mean(dim=(2, 3)) + 1e-8))
            elif pool_mode == "avg_max_blend":
                avg_c = cell.mean(dim=(2, 3))
                max_c = cell.amax(dim=(2, 3))
                blocks.append(0.7 * avg_c + 0.3 * max_c)
            elif pool_mode == "avg_and_max":
                blocks.append(cell.mean(dim=(2, 3)))
                blocks.append(cell.amax(dim=(2, 3)))
            else:
                blocks.append(cell.mean(dim=(2, 3)))
    out = torch.cat(blocks, dim=1)
    if gh_eff * gw_eff < gh * gw:
        pad = torch.zeros((b, out.shape[1] // (gh_eff * gw_eff) * (gh * gw - gh_eff * gw_eff)), dtype=out.dtype, device=out.device)
        out = torch.cat([out, pad], dim=1)
    return out


class PAULAMultiScaleKrotovCortex:
    """Multi-Scale LGN Patch-ZCA + Krotov Runner-Up WTA + Whitened-Bottleneck V2 Cortex.

    Addresses the unwhitened V2 dimensionality bottleneck in v3 by projecting V1_mid pooled
    maps through a zero-label whitened channel PCA bottleneck (K1 -> c_lat) before extracting
    3x3 spatial V2 neighborhoods, per-patch divisive normalization, optional V2 Patch-ZCA,
    and Krotov-WTA prototype competition.
    """

    def __init__(
        self,
        in_channels: int = 3,
        stream_specs: Sequence[Tuple[int, int]] = ((6, 1600), (4, 800)),
        use_v2: bool = True,
        k2: int = 800,
        c_lat: int = 64,
        v2_lat_eps: float = 0.05,
        v2_use_patch_zca: bool = True,
        grid_sizes: Sequence[int] = (2,),
        pool_mode: str = "avg",
        dual_polarity: bool = False,
        shunting_enabled: bool = True,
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
        self.stream_specs = [(int(ps), int(ku)) for ps, ku in stream_specs]
        self.use_v2 = bool(use_v2)
        self.k2 = int(k2)
        self.c_lat = int(c_lat)
        self.v2_lat_eps = float(v2_lat_eps)
        self.v2_use_patch_zca = bool(v2_use_patch_zca)
        self.grid_sizes = tuple(int(g) for g in grid_sizes)
        self.pool_mode = str(pool_mode)
        self.dual_polarity = bool(dual_polarity)
        self.shunting_enabled = bool(shunting_enabled)
        self.cn_eps = float(cn_eps)
        self.zca_eps = float(zca_eps)
        self.krotov_delta = float(krotov_delta)
        self.lr = float(lr)
        self.krotov_epochs = int(krotov_epochs)
        self.freeze_random = bool(freeze_random)
        self.seed = int(seed)
        self.device = get_compute_device(device)

        self.streams: List[Dict[str, object]] = []
        self.lat_mean: Optional[torch.Tensor] = None
        self.lat_proj: Optional[torch.Tensor] = None
        self.v2_zca_mean: Optional[torch.Tensor] = None
        self.v2_zca_mat: Optional[torch.Tensor] = None
        self.w2: Optional[torch.Tensor] = None
        self.p2_norm_scale: float = 1.0

        grid_cells = sum(g * g for g in self.grid_sizes) * (2 if self.pool_mode == "avg_and_max" else 1)
        pol_mult = 2 if self.dual_polarity else 1
        self.feat_dim = sum(k * pol_mult * grid_cells for _, k in self.stream_specs)
        if self.use_v2:
            self.feat_dim += self.k2 * pol_mult * grid_cells
        self.last_sparsity: float = 0.0
        self.fit_stats: Dict[str, float] = {}

    @torch.no_grad()
    def _image_norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.shunting_enabled:
            mu = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True) + 1e-7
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
    def _encode_triangle(self, p: torch.Tensor, w: torch.Tensor, w_scale: float) -> torch.Tensor:
        ws = w * float(w_scale)
        p_sq = (p * p).sum(dim=1, keepdim=True)
        w_sq = (ws * ws).sum(dim=1, keepdim=True).T
        d_sq = torch.clamp(p_sq + w_sq - 2.0 * (p @ ws.T), min=0.0)
        dist = torch.sqrt(d_sq + 1e-8)
        mu = dist.mean(dim=1, keepdim=True)
        if self.dual_polarity:
            return torch.cat([F.relu(mu - dist), F.relu(dist - mu)], dim=1)
        return F.relu(mu - dist)

    @torch.no_grad()
    def _encode_stream_map(self, xn_dev: torch.Tensor, st: Dict[str, object]) -> torch.Tensor:
        ps = int(st["patch_size"])
        d_p = int(st["d_patch"])
        b, _, h, w_im = xn_dev.shape
        lh, lw = h - ps + 1, w_im - ps + 1
        unf = F.unfold(xn_dev, kernel_size=ps, stride=1)
        p = unf.permute(0, 2, 1).reshape(-1, d_p)
        p = self._normalize_patches(p)
        p = (p - st["zca_mean"]) @ st["zca_mat"]
        act = self._encode_triangle(p, st["w"], float(st["norm_scale"]))
        return act.view(b, lh, lw, -1).permute(0, 3, 1, 2)

    @torch.no_grad()
    def _pool_map(self, feat_map: torch.Tensor) -> torch.Tensor:
        parts = [_grid_pool_2d(feat_map, g, g, pool_mode=self.pool_mode) for g in self.grid_sizes]
        vec = torch.cat(parts, dim=1)
        if self.shunting_enabled:
            vec = vec / (vec.norm(dim=1, keepdim=True) + 1e-8)
        return vec

    @torch.no_grad()
    def _v2_patches_from_v1(self, v1_map: torch.Tensor) -> Tuple[torch.Tensor, int, int, int]:
        v1_pool = F.avg_pool2d(v1_map, kernel_size=3, stride=3)
        b_c, k_e, hp, wp = v1_pool.shape
        lat_in = v1_pool.permute(0, 2, 3, 1).reshape(-1, k_e)
        lat_out = ((lat_in - self.lat_mean) @ self.lat_proj).view(b_c, hp, wp, -1).permute(0, 3, 1, 2)
        c_l = lat_out.shape[1]
        u2 = F.unfold(lat_out, kernel_size=3, stride=1)
        p2 = u2.permute(0, 2, 1).reshape(-1, c_l * 9)
        p2 = self._normalize_patches(p2)
        if self.v2_use_patch_zca and self.v2_zca_mat is not None and self.v2_zca_mean is not None:
            p2 = (p2 - self.v2_zca_mean) @ self.v2_zca_mat
        return p2, b_c, hp - 2, wp - 2

    @torch.no_grad()
    def fit_unsupervised(self, X_train: np.ndarray, n_patches: int = 80000) -> Dict[str, float]:
        rng = np.random.default_rng(self.seed + 888)
        n_imgs = min(len(X_train), 10000)
        img_idx = rng.choice(len(X_train), size=n_imgs, replace=False)
        xs = self._image_norm(torch.from_numpy(np.asarray(X_train[img_idx], dtype=np.float32)))

        self.streams = []
        self.fit_stats = {}
        for s_idx, (ps, k_u) in enumerate(self.stream_specs):
            d_p = self.in_channels * ps * ps
            per_img = max(2, (n_patches + n_imgs - 1) // n_imgs)
            p_samp = PAULAKrotovVisionCortex._sample_patches_fast(xs, per_img, ps, n_patches, rng)
            p_norm = self._normalize_patches(p_samp)
            zca_mean, zca_mat = _fit_patch_zca(p_norm, zca_eps=self.zca_eps, device=self.device)
            p_zca = ((p_norm.to(self.device) - zca_mean) @ zca_mat).cpu()
            norm_scale = float(p_zca.norm(dim=1).mean().item())
            w_s, cos_s, act_s = _krotov_wta_fit(
                p_zca,
                k_units=k_u,
                epochs=self.krotov_epochs,
                lr=self.lr,
                delta=self.krotov_delta,
                seed=self.seed + 50 * s_idx,
                device=self.device,
                freeze_random=self.freeze_random,
            )
            self.streams.append(
                {
                    "patch_size": ps,
                    "d_patch": d_p,
                    "zca_mean": zca_mean,
                    "zca_mat": zca_mat,
                    "w": w_s,
                    "norm_scale": norm_scale,
                }
            )
            self.fit_stats[f"s{s_idx}_ps{ps}_cos"] = cos_s
            self.fit_stats[f"s{s_idx}_ps{ps}_active"] = float(act_s)

        if self.use_v2:
            # Step 1: Fit zero-label channel PCA/ZCA bottleneck on V1_mid pooled activations
            n_v2_imgs = min(len(X_train), 4000)
            v2_idx = rng.choice(len(X_train), size=n_v2_imgs, replace=False)
            st0 = self.streams[0]
            lat_samples = []
            for s0 in range(0, n_v2_imgs, 256):
                xb = torch.from_numpy(np.asarray(X_train[v2_idx[s0 : s0 + 256]], dtype=np.float32))
                xn = self._image_norm(xb.to(self.device))
                v1_map = self._encode_stream_map(xn, st0)
                v1_pool = F.avg_pool2d(v1_map, kernel_size=3, stride=3)
                flat = v1_pool.permute(0, 2, 3, 1).reshape(-1, v1_pool.shape[1])
                if len(flat) > len(xb) * 8:
                    sel = torch.randperm(len(flat), device=flat.device)[: len(xb) * 8]
                    flat = flat[sel]
                lat_samples.append(flat.cpu())
            lat_cat = torch.cat(lat_samples, dim=0).to(torch.float64)
            l_mean = lat_cat.mean(dim=0, keepdim=True)
            lc = lat_cat - l_mean
            cov = (lc.T @ lc) / float(max(1, len(lc)))
            eigvals, eigvecs = torch.linalg.eigh(cov)
            c_keep = min(self.c_lat, cov.shape[0])
            top_vals = torch.clamp(eigvals[-c_keep:], min=0.0)
            top_vecs = eigvecs[:, -c_keep:]
            proj = top_vecs / torch.sqrt(top_vals.unsqueeze(0) + float(self.v2_lat_eps))
            self.lat_mean = l_mean.to(torch.float32).to(self.device)
            self.lat_proj = proj.to(torch.float32).to(self.device)

            # Step 2: Sample 3x3 patches from whitened bottleneck V1_mid maps -> V2 Patch-ZCA + Krotov-WTA
            p2_list = []
            for s0 in range(0, n_v2_imgs, 256):
                xb = torch.from_numpy(np.asarray(X_train[v2_idx[s0 : s0 + 256]], dtype=np.float32))
                xn = self._image_norm(xb.to(self.device))
                v1_map = self._encode_stream_map(xn, st0)
                v1_pool = F.avg_pool2d(v1_map, kernel_size=3, stride=3)
                b_c, k_e, hp, wp = v1_pool.shape
                lat_in = v1_pool.permute(0, 2, 3, 1).reshape(-1, k_e)
                lat_out = ((lat_in - self.lat_mean) @ self.lat_proj).view(b_c, hp, wp, -1).permute(0, 3, 1, 2)
                u2 = F.unfold(lat_out, kernel_size=3, stride=1)
                p2 = u2.permute(0, 2, 1).reshape(-1, lat_out.shape[1] * 9)
                sel = torch.randperm(len(p2), device=p2.device)[: min(len(p2), b_c * 12)]
                p2_list.append(p2[sel].cpu())

            p2_norm = self._normalize_patches(torch.cat(p2_list, dim=0))
            if self.v2_use_patch_zca:
                self.v2_zca_mean, self.v2_zca_mat = _fit_patch_zca(p2_norm, zca_eps=self.zca_eps, device=self.device)
                p2_in = ((p2_norm.to(self.device) - self.v2_zca_mean) @ self.v2_zca_mat).cpu()
            else:
                self.v2_zca_mean, self.v2_zca_mat = None, None
                p2_in = p2_norm
            self.p2_norm_scale = float(p2_in.norm(dim=1).mean().item())
            self.w2, cos2, act2 = _krotov_wta_fit(
                p2_in,
                k_units=self.k2,
                epochs=max(2, self.krotov_epochs - 1),
                lr=self.lr,
                delta=self.krotov_delta,
                seed=self.seed + 303,
                device=self.device,
                freeze_random=self.freeze_random,
            )
            self.fit_stats["v2_cos"] = cos2
            self.fit_stats["v2_active"] = float(act2)

        return self.fit_stats

    @torch.no_grad()
    def extract_batch_tensor(self, x_cpu: torch.Tensor) -> Tuple[torch.Tensor, float]:
        xn = self._image_norm(x_cpu.to(self.device))
        blocks = []
        sp_vals = []
        v1_mid_map: Optional[torch.Tensor] = None
        for idx, st in enumerate(self.streams):
            fmap = self._encode_stream_map(xn, st)
            if idx == 0:
                v1_mid_map = fmap
            sp_vals.append(float((fmap <= 1e-6).float().mean().item()))
            blocks.append(self._pool_map(fmap))

        if self.use_v2 and self.w2 is not None and v1_mid_map is not None:
            p2, b_c, lh2, lw2 = self._v2_patches_from_v1(v1_mid_map)
            act2 = self._encode_triangle(p2, self.w2, self.p2_norm_scale)
            sp_vals.append(float((act2 <= 1e-6).float().mean().item()))
            v2_map = act2.view(b_c, lh2, lw2, -1).permute(0, 3, 1, 2)
            blocks.append(self._pool_map(v2_map))

        vec = torch.cat(blocks, dim=1)
        if self.shunting_enabled:
            vec = vec / (vec.norm(dim=1, keepdim=True) + 1e-8)
        return vec, float(np.mean(sp_vals))

    @torch.no_grad()
    def extract_batch(self, x_cpu: torch.Tensor) -> Tuple[np.ndarray, float]:
        vec, sp = self.extract_batch_tensor(x_cpu)
        return vec.cpu().numpy().astype(np.float64), sp

    @torch.no_grad()
    def extract_features_f32(self, X: np.ndarray, batch_size: int = 256, bilateral_eval: bool = False) -> np.ndarray:
        x_raw = torch.from_numpy(np.asarray(X, dtype=np.float32))
        feats = []
        sp_vals = []
        for s0 in range(0, len(x_raw), batch_size):
            xb = x_raw[s0 : s0 + batch_size]
            fb, sp = self.extract_batch_tensor(xb)
            if bilateral_eval:
                fb_f, _ = self.extract_batch_tensor(torch.flip(xb, dims=[3]))
                fb = 0.5 * (fb + fb_f)
                if self.shunting_enabled:
                    fb = fb / (fb.norm(dim=1, keepdim=True) + 1e-8)
            feats.append(fb.cpu().numpy().astype(np.float32))
            sp_vals.append(sp)
        self.last_sparsity = float(np.mean(sp_vals)) if sp_vals else 0.0
        return np.concatenate(feats, axis=0)

    @torch.no_grad()
    def extract_features(self, X: np.ndarray, batch_size: int = 256, bilateral_eval: bool = False) -> np.ndarray:
        return self.extract_features_f32(X, batch_size=batch_size, bilateral_eval=bilateral_eval).astype(np.float64)

    @torch.no_grad()
    def accumulate_gram_streaming(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_classes: int,
        col_indices: Sequence[np.ndarray],
        batch_size: int = 256,
        bilateral_flip_train: bool = False,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
        """Accumulate block Gram (R^T R) and RHS (R^T Y) matrices directly on device."""
        x_raw = torch.from_numpy(np.asarray(X, dtype=np.float32))
        y_arr = np.asarray(y, dtype=np.int64)
        idx_tensors = [
            None if (len(col_indices) == 1 and len(idx) == self.feat_dim) else torch.as_tensor(idx, dtype=torch.long, device=self.device)
            for idx in col_indices
        ]
        grams_dev = [torch.zeros((len(idx), len(idx)), dtype=torch.float32, device=self.device) for idx in col_indices]
        rhs_dev = [torch.zeros((len(idx), int(n_classes)), dtype=torch.float32, device=self.device) for idx in col_indices]

        sp_vals = []
        for s0 in range(0, len(x_raw), batch_size):
            xb = x_raw[s0 : s0 + batch_size]
            yb_np = y_arr[s0 : s0 + batch_size]
            yb_t = torch.from_numpy(yb_np).to(self.device)
            y_oh = F.one_hot(yb_t, num_classes=int(n_classes)).to(torch.float32)

            fb, sp = self.extract_batch_tensor(xb)
            sp_vals.append(sp)
            views = [fb]
            if bilateral_flip_train:
                fb_f, _ = self.extract_batch_tensor(torch.flip(xb, dims=[3]))
                views.append(fb_f)

            for v_t in views:
                for g, idx_t in enumerate(idx_tensors):
                    fg = v_t if idx_t is None else v_t.index_select(1, idx_t)
                    grams_dev[g].addmm_(fg.T, fg)
                    rhs_dev[g].addmm_(fg.T, y_oh)

        grams = [g_t.cpu().numpy().astype(np.float64) for g_t in grams_dev]
        rhs = [r_t.cpu().numpy().astype(np.float64) for r_t in rhs_dev]
        return grams, rhs, (float(np.mean(sp_vals)) if sp_vals else 0.0)

    @torch.no_grad()
    def fit_readout_streaming(
        self,
        readout: ColumnarBlockDecorrelatedReadout,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 256,
        bilateral_flip_train: bool = False,
    ) -> float:
        """Stream cortical features directly into ColumnarBlockDecorrelatedReadout without RAM bloat."""
        if readout.fast_gram_mode:
            grams, rhs, sp = self.accumulate_gram_streaming(
                X, y, readout.C, readout.col_indices, batch_size=batch_size, bilateral_flip_train=bilateral_flip_train
            )
            for g in range(readout.G):
                readout._grams[g] += grams[g]
                readout._rhs[g] += rhs[g]
                readout._dirty[g] = True
            self.last_sparsity = sp
            return sp

        x_raw = torch.from_numpy(np.asarray(X, dtype=np.float32))
        y_arr = np.asarray(y, dtype=np.int64)
        sp_vals = []
        for s0 in range(0, len(x_raw), batch_size):
            xb = x_raw[s0 : s0 + batch_size]
            yb = y_arr[s0 : s0 + batch_size]
            fb, sp = self.extract_batch(xb)
            sp_vals.append(sp)
            if bilateral_flip_train:
                fb_f, _ = self.extract_batch(torch.flip(xb, dims=[3]))
                readout.fit_stream(np.concatenate([fb, fb_f], axis=0), np.concatenate([yb, yb], axis=0))
            else:
                readout.fit_stream(fb, yb)
        self.last_sparsity = float(np.mean(sp_vals)) if sp_vals else 0.0
        return self.last_sparsity

    @torch.no_grad()
    def predict_streaming(
        self,
        readout: ColumnarBlockDecorrelatedReadout,
        X: np.ndarray,
        batch_size: int = 256,
        bilateral_flip_eval: bool = False,
    ) -> np.ndarray:
        x_raw = torch.from_numpy(np.asarray(X, dtype=np.float32))
        preds = []
        for s0 in range(0, len(x_raw), batch_size):
            xb = x_raw[s0 : s0 + batch_size]
            fb, _ = self.extract_batch(xb)
            if bilateral_flip_eval:
                fb_f, _ = self.extract_batch(torch.flip(xb, dims=[3]))
                fb = 0.5 * (fb + fb_f)
                if self.shunting_enabled:
                    fb = fb / (np.linalg.norm(fb, axis=1, keepdims=True) + 1e-8)
            preds.append(readout.predict_scores(fb).argmax(axis=1))
        return np.concatenate(preds, axis=0)


class ContinualPAULAKrotovCortex:
    """True End-to-End Continual Hidden + Readout Plasticity (0% Replay, 0% Future Peeking).

    Compares four regimes on sequential Task 1..T streams:
      - "oracle": unsupervised filter fit over all tasks upfront, readout sequential.
      - "critical_period": LGN ZCA + all V1 Krotov filters fit ONLY on Task 1 -> kappa-locked forever.
      - "neurogenesis": Task 1 fits LGN ZCA + Cohort 0 (kappa-locked). Each Task t>=2 samples
        top-novelty patches (1 - max_cos against consolidated cohorts) and recruits an isolated
        Cohort t (kappa-locked -> 0.0 drift on earlier cohorts) paired with a familiarity-gated
        residual ColumnarBlockDecorrelatedReadout trained with zero raw replay.
      - "naive_drift": updates the same shared Krotov dictionary across Task 1..T WITHOUT kappa-lock.
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_classes: int = 10,
        n_tasks: int = 5,
        mode: str = "neurogenesis",
        patch_size: int = 6,
        k_total: int = 1200,
        k_base: Optional[int] = None,
        novelty_top_frac: float = 0.40,
        n_columns: int = 1,
        alpha: float = 0.05,
        alpha_res: float = 0.05,
        gate_beta: float = 10.0,
        gate_z_thresh: float = 0.5,
        residual_scale: float = 0.5,
        cn_eps: float = 0.08,
        zca_eps: float = 0.1,
        lr: float = 0.08,
        krotov_delta: float = 0.25,
        krotov_epochs: int = 5,
        shunting_enabled: bool = True,
        seed: int = 11,
        device: Optional[str] = None,
    ):
        self.in_channels = int(in_channels)
        self.n_classes = int(n_classes)
        self.n_tasks = int(n_tasks)
        self.mode = str(mode)
        self.patch_size = int(patch_size)
        self.k_total = int(k_total)
        self.k_base = int(k_base) if k_base is not None else max(128, int(round(0.70 * self.k_total)))
        self.novelty_top_frac = float(novelty_top_frac)
        self.n_columns = int(n_columns)
        self.alpha = float(alpha)
        self.alpha_res = float(alpha_res)
        self.gate_beta = float(gate_beta)
        self.gate_z_thresh = float(gate_z_thresh)
        self.residual_scale = float(residual_scale)
        self.cn_eps = float(cn_eps)
        self.zca_eps = float(zca_eps)
        self.lr = float(lr)
        self.krotov_delta = float(krotov_delta)
        self.krotov_epochs = int(krotov_epochs)
        self.shunting_enabled = bool(shunting_enabled)
        self.seed = int(seed)
        self.device = get_compute_device(device)
        self.d_patch = self.in_channels * self.patch_size * self.patch_size

        self.zca_mean: Optional[torch.Tensor] = None
        self.zca_mat: Optional[torch.Tensor] = None
        self.cohorts: List[Dict[str, object]] = []
        self.main_readout: Optional[ColumnarBlockDecorrelatedReadout] = None
        self.res_readouts: List[Optional[Dict[str, object]]] = []

    @torch.no_grad()
    def _image_norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.shunting_enabled:
            mu = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True) + 1e-7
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
    def _sample_whitened_patches(self, X: np.ndarray, n_patches: int, fit_zca: bool, seed: int) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        n_imgs = min(len(X), 6000)
        idx = rng.choice(len(X), size=n_imgs, replace=False) if n_imgs < len(X) else np.arange(len(X))
        xs = self._image_norm(torch.from_numpy(np.asarray(X[idx], dtype=np.float32)))
        per_img = max(2, (n_patches + n_imgs - 1) // n_imgs)
        p_samp = PAULAKrotovVisionCortex._sample_patches_fast(xs, per_img, self.patch_size, n_patches, rng)
        p_norm = self._normalize_patches(p_samp)
        if fit_zca:
            self.zca_mean, self.zca_mat = _fit_patch_zca(p_norm, zca_eps=self.zca_eps, device=self.device)
        return ((p_norm.to(self.device) - self.zca_mean) @ self.zca_mat).cpu()

    @torch.no_grad()
    def _continue_krotov(self, w_cur: torch.Tensor, patches: torch.Tensor, epochs: int, seed: int, batch_size: int = 1024) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        p_unit = patches.to(self.device)
        p_unit = p_unit / (p_unit.norm(dim=1, keepdim=True) + 1e-8)
        w = w_cur.clone().to(self.device)
        n_p = len(p_unit)
        total_steps = max(1, epochs * ((n_p + batch_size - 1) // batch_size))
        step_idx = 0
        for _ in range(epochs):
            perm = torch.from_numpy(rng.permutation(n_p)).to(self.device)
            for s0 in range(0, n_p, batch_size):
                xb = p_unit[perm[s0 : min(n_p, s0 + batch_size)]]
                u = xb @ w.T
                top2 = torch.topk(u, k=min(2, w.shape[0]), dim=1)
                win1 = top2.indices[:, 0]
                m = torch.zeros_like(u)
                rows = torch.arange(len(xb), device=self.device)
                m[rows, win1] = 1.0
                if self.krotov_delta > 0.0 and w.shape[0] >= 2:
                    m[rows, top2.indices[:, 1]] = -self.krotov_delta
                lr_t = self.lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * step_idx / total_steps)))
                mass = m.abs().sum(dim=0, keepdim=True).T + 1.0
                dw = (m.T @ xb - (m * u).sum(dim=0, keepdim=True).T * w) / mass
                w.add_(lr_t * dw)
                w.div_(w.norm(dim=1, keepdim=True) + 1e-8)
                step_idx += 1
        return w

    @torch.no_grad()
    def fit_oracle_unsupervised(self, X_all: np.ndarray, n_patches: int = 80000) -> None:
        p_zca = self._sample_whitened_patches(X_all, n_patches=n_patches, fit_zca=True, seed=self.seed + 777)
        scale = float(p_zca.norm(dim=1).mean().item())
        w, _, _ = _krotov_wta_fit(
            p_zca, k_units=self.k_total, epochs=self.krotov_epochs, lr=self.lr,
            delta=self.krotov_delta, seed=self.seed, device=self.device,
        )
        self.cohorts = [{"w": w, "norm_scale": scale, "locked": True}]
        self.main_readout = ColumnarBlockDecorrelatedReadout(
            self.k_total * 4, self.n_classes, n_columns=self.n_columns, alpha=self.alpha, fast_gram_mode=True
        )
        self.res_readouts = [None]

    @torch.no_grad()
    def extract_cohort_features(self, X: np.ndarray, cohort_idx: int, batch_size: int = 256) -> np.ndarray:
        c = self.cohorts[cohort_idx]
        w = c["w"]
        ws = w * float(c["norm_scale"])
        w_sq = (ws * ws).sum(dim=1, keepdim=True).T
        x_raw = torch.from_numpy(np.asarray(X, dtype=np.float32))
        feats = []
        for s0 in range(0, len(x_raw), batch_size):
            xb = x_raw[s0 : s0 + batch_size].to(self.device)
            b, _, h, w_im = xb.shape
            lh, lw = h - self.patch_size + 1, w_im - self.patch_size + 1
            xn = self._image_norm(xb)
            unf = F.unfold(xn, kernel_size=self.patch_size, stride=1)
            p = self._normalize_patches(unf.permute(0, 2, 1).reshape(-1, self.d_patch))
            p = (p - self.zca_mean) @ self.zca_mat
            p_sq = (p * p).sum(dim=1, keepdim=True)
            dist = torch.sqrt(torch.clamp(p_sq + w_sq - 2.0 * (p @ ws.T), min=0.0) + 1e-8)
            act = F.relu(dist.mean(dim=1, keepdim=True) - dist)
            fmap = act.view(b, lh, lw, -1).permute(0, 3, 1, 2)
            q = PAULAKrotovVisionCortex._quadrant_pool_2x2(fmap)
            if self.shunting_enabled:
                q = q / (q.norm(dim=1, keepdim=True) + 1e-8)
            feats.append(q.cpu().numpy().astype(np.float64))
        return np.concatenate(feats, axis=0)

    @torch.no_grad()
    def observe_and_train_task(self, task_id: int, X_task: np.ndarray, y_task: np.ndarray) -> Dict[str, float]:
        stats: Dict[str, float] = {"mean_novelty": 0.0, "recruited_k": 0.0}
        if self.mode == "oracle":
            r0 = self.extract_cohort_features(X_task, 0)
            self.main_readout.fit_stream(r0, y_task)
            return stats

        if self.mode == "critical_period":
            if task_id == 0:
                p_zca = self._sample_whitened_patches(X_task, n_patches=50000, fit_zca=True, seed=self.seed + 10)
                scale = float(p_zca.norm(dim=1).mean().item())
                w, _, _ = _krotov_wta_fit(
                    p_zca, k_units=self.k_total, epochs=self.krotov_epochs, lr=self.lr,
                    delta=self.krotov_delta, seed=self.seed, device=self.device,
                )
                self.cohorts = [{"w": w, "norm_scale": scale, "locked": True}]
                self.main_readout = ColumnarBlockDecorrelatedReadout(
                    self.k_total * 4, self.n_classes, n_columns=self.n_columns, alpha=self.alpha, fast_gram_mode=True
                )
                self.res_readouts = [None]
            r0 = self.extract_cohort_features(X_task, 0)
            self.main_readout.fit_stream(r0, y_task)
            return stats

        if self.mode == "naive_drift":
            if task_id == 0:
                p_zca = self._sample_whitened_patches(X_task, n_patches=40000, fit_zca=True, seed=self.seed + 10)
                scale = float(p_zca.norm(dim=1).mean().item())
                w, _, _ = _krotov_wta_fit(
                    p_zca, k_units=self.k_total, epochs=self.krotov_epochs, lr=self.lr,
                    delta=self.krotov_delta, seed=self.seed, device=self.device,
                )
                self.cohorts = [{"w": w, "norm_scale": scale, "locked": False}]
                self.main_readout = ColumnarBlockDecorrelatedReadout(
                    self.k_total * 4, self.n_classes, n_columns=self.n_columns, alpha=self.alpha, fast_gram_mode=True
                )
                self.res_readouts = [None]
            else:
                p_zca = self._sample_whitened_patches(X_task, n_patches=40000, fit_zca=False, seed=self.seed + 20 * task_id)
                self.cohorts[0]["w"] = self._continue_krotov(self.cohorts[0]["w"], p_zca, epochs=self.krotov_epochs, seed=self.seed + 30 * task_id)
                self.cohorts[0]["norm_scale"] = float(p_zca.norm(dim=1).mean().item())
            r0 = self.extract_cohort_features(X_task, 0)
            self.main_readout.fit_stream(r0, y_task)
            return stats

        # mode == "neurogenesis"
        if task_id == 0:
            p_zca = self._sample_whitened_patches(X_task, n_patches=50000, fit_zca=True, seed=self.seed + 10)
            scale = float(p_zca.norm(dim=1).mean().item())
            w0, _, _ = _krotov_wta_fit(
                p_zca, k_units=self.k_base, epochs=self.krotov_epochs, lr=self.lr,
                delta=self.krotov_delta, seed=self.seed, device=self.device,
            )
            self.cohorts = [{"w": w0, "norm_scale": scale, "locked": True}]
            self.main_readout = ColumnarBlockDecorrelatedReadout(
                self.k_base * 4, self.n_classes, n_columns=self.n_columns, alpha=self.alpha, fast_gram_mode=True
            )
            self.res_readouts = [None]
            r0 = self.extract_cohort_features(X_task, 0)
            self.main_readout.fit_stream(r0, y_task)
            return stats

        # Recruit new Cohort on high-novelty patches (strictly zero future data, zero raw replay)
        rem_k = max(0, self.k_total - sum(int(c["w"].shape[0]) for c in self.cohorts))
        rem_tasks = max(1, self.n_tasks - task_id)
        delta_k = max(64, rem_k // rem_tasks) if rem_k > 0 else 0
        if delta_k > 0:
            p_zca = self._sample_whitened_patches(X_task, n_patches=40000, fit_zca=False, seed=self.seed + 100 * task_id)
            p_unit = p_zca.to(self.device)
            p_unit = p_unit / (p_unit.norm(dim=1, keepdim=True) + 1e-8)
            w_all = torch.cat([c["w"] for c in self.cohorts], dim=0)
            max_cos = (p_unit @ w_all.T).max(dim=1).values
            novelty = (1.0 - max_cos).cpu()
            stats["mean_novelty"] = float(novelty.mean().item())
            n_keep = max(delta_k * 2, int(round(len(p_zca) * self.novelty_top_frac)))
            top_idx = torch.topk(novelty, k=min(n_keep, len(p_zca))).indices
            p_novel = p_zca[top_idx]
            w_new, _, _ = _krotov_wta_fit(
                p_novel, k_units=delta_k, epochs=self.krotov_epochs, lr=self.lr,
                delta=self.krotov_delta, seed=self.seed + 200 * task_id, device=self.device,
            )
            c_idx = len(self.cohorts)
            self.cohorts.append({"w": w_new, "norm_scale": float(p_zca.norm(dim=1).mean().item()), "locked": True})
            stats["recruited_k"] = float(delta_k)

            # Update base readout FIRST on Cohort 0 so base scores are unbiased across all seen classes
            r0 = self.extract_cohort_features(X_task, 0)
            self.main_readout.fit_stream(r0, y_task)

            # Zero-Bias Routed Within-Task Contrastive Refinement on Cohort c
            task_cls = sorted(np.unique(y_task).tolist())
            m_cls = len(task_cls)
            if m_cls >= 2:
                cls_to_local = {c_id: idx for idx, c_id in enumerate(task_cls)}
                local_y = np.array([cls_to_local[int(c_id)] for c_id in y_task], dtype=np.int64)
                y_local = np.full((len(y_task), m_cls), -1.0 / float(m_cls), dtype=np.float64)
                y_local[np.arange(len(y_task)), local_y] += 1.0

                rc = self.extract_cohort_features(X_task, c_idx)
                ro_local = ColumnarBlockDecorrelatedReadout(
                    rc.shape[1], m_cls, n_columns=self.n_columns, alpha=self.alpha_res, fast_gram_mode=True
                )
                ro_local.fit_stream(rc, y_local)
                self.res_readouts.append(
                    {
                        "cohort_idx": c_idx,
                        "readout": ro_local,
                        "task_cls": np.array(task_cls, dtype=np.int64),
                    }
                )
            else:
                self.res_readouts.append(None)
        else:
            r0 = self.extract_cohort_features(X_task, 0)
            self.main_readout.fit_stream(r0, y_task)
        return stats

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        return self.predict_scores_cached(X, cache={})

    def predict_scores_cached(self, X: np.ndarray, cache: Dict[int, np.ndarray]) -> np.ndarray:
        use_cache = bool(self.cohorts[0].get("locked", False))
        if use_cache and 0 in cache:
            r0 = cache[0]
        else:
            r0 = self.extract_cohort_features(X, 0)
            if use_cache:
                cache[0] = r0
        scores = self.main_readout.predict_scores(r0).copy()
        if self.mode == "neurogenesis" and len(self.res_readouts) > 1:
            pred0 = scores.argmax(axis=1)
            for item in self.res_readouts[1:]:
                if item is None:
                    continue
                cls_arr = item["task_cls"]
                routed_mask = np.isin(pred0, cls_arr)
                if not np.any(routed_mask):
                    continue
                c_idx = int(item["cohort_idx"])
                if c_idx in cache:
                    rc = cache[c_idx]
                else:
                    rc = self.extract_cohort_features(X, c_idx)
                    cache[c_idx] = rc
                d_local = item["readout"].predict_scores(rc[routed_mask])
                d_local = d_local - d_local.mean(axis=1, keepdims=True)
                rows_idx = np.flatnonzero(routed_mask)
                scores[np.ix_(rows_idx, cls_arr)] += self.residual_scale * d_local
        return scores


class PAULAKrotovAuditorySTRF:
    """Collapse-free A1 Spectro-Temporal Receptive-Field Cortex via Patch-ZCA + Krotov-WTA.

    Fixes the positive-orthant SoftHebb collapse from v3 using per-patch divisive shunting +
    zero-label Patch-ZCA + Krotov runner-up WTA (+1/-0.25) + Euclidean distance triangle encoding
    with pitch-shift equivariance and exact 10x / 0.1x loudness invariance.
    """

    def __init__(
        self,
        n_channels: int = 140,
        psp_decay: float = 0.65,
        kernel_size: Tuple[int, int] = (7, 11),
        stride: Tuple[int, int] = (1, 2),
        k_strf: int = 600,
        n_phases: int = 6,
        n_freq_bands: int = 12,
        pool_mode: str = "avg_and_max",
        freq_shifts: Sequence[int] = (-4, 0, 4),
        shift_pool: str = "mean",
        shunting_enabled: bool = True,
        cn_eps: float = 0.08,
        zca_eps: float = 0.1,
        krotov_delta: float = 0.25,
        lr: float = 0.08,
        krotov_epochs: int = 6,
        freeze_random: bool = False,
        seed: int = 11,
        device: Optional[str] = None,
    ):
        self.n_channels = int(n_channels)
        self.psp_decay = float(psp_decay)
        self.kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        self.stride = (int(stride[0]), int(stride[1]))
        self.k_strf = int(k_strf)
        self.n_phases = int(n_phases)
        self.n_freq_bands = int(n_freq_bands)
        self.pool_mode = str(pool_mode)
        self.freq_shifts = tuple(int(s) for s in freq_shifts)
        self.shift_pool = str(shift_pool)
        self.shunting_enabled = bool(shunting_enabled)
        self.cn_eps = float(cn_eps)
        self.zca_eps = float(zca_eps)
        self.krotov_delta = float(krotov_delta)
        self.lr = float(lr)
        self.krotov_epochs = int(krotov_epochs)
        self.freeze_random = bool(freeze_random)
        self.seed = int(seed)
        self.device = get_compute_device(device)

        self.d_patch = self.kernel_size[0] * self.kernel_size[1]
        self.zca_mean: Optional[torch.Tensor] = None
        self.zca_mat: Optional[torch.Tensor] = None
        self.w_strf: Optional[torch.Tensor] = None
        self.norm_scale: float = 1.0

        cell_mult = 2 if self.pool_mode == "avg_and_max" else 1
        shift_mult = 2 if self.shift_pool == "mean_max" else 1
        self.feat_dim = self.k_strf * self.n_phases * self.n_freq_bands * cell_mult * shift_mult
        self.last_sparsity: float = 0.0
        self.fit_stats: Dict[str, float] = {}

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
        sheet = t_tensor.unsqueeze(1)
        if self.shunting_enabled:
            mu = sheet.mean(dim=(1, 2, 3), keepdim=True)
            std = sheet.std(dim=(1, 2, 3), keepdim=True) + 1e-7
            sheet = (sheet - mu) / std
        return sheet

    @torch.no_grad()
    def _normalize_patches(self, p: torch.Tensor) -> torch.Tensor:
        if self.shunting_enabled:
            pm = p.mean(dim=-1, keepdim=True)
            pv = p.var(dim=-1, keepdim=True, unbiased=False)
            return (p - pm) / torch.sqrt(pv + self.cn_eps)
        return p

    @torch.no_grad()
    def fit_unsupervised(self, X_train: np.ndarray, n_patches: int = 80000) -> Dict[str, float]:
        rng = np.random.default_rng(self.seed + 444)
        n_utt = min(len(X_train), 5000)
        idx = rng.choice(len(X_train), size=n_utt, replace=False) if n_utt < len(X_train) else np.arange(len(X_train))
        sheet = self._to_cochlear_sheet(X_train[idx])

        kt, kf = self.kernel_size
        per_utt = max(4, (n_patches + n_utt - 1) // n_utt)
        unf = F.unfold(sheet, kernel_size=self.kernel_size, stride=self.stride)  # [N, D, L]
        n_s, d_p, l_tot = unf.shape
        col_idx = torch.from_numpy(rng.integers(0, l_tot, size=(n_s, per_utt)))
        row_idx = torch.arange(n_s)[:, None].expand(n_s, per_utt)
        p_samp = unf.permute(0, 2, 1)[row_idx, col_idx].reshape(-1, d_p)[:n_patches]
        # Filter out near-silent background patches before ZCA/Krotov
        p_std = p_samp.std(dim=1)
        non_silent = p_std > float(torch.quantile(p_std, 0.20).item()) * 0.5
        if non_silent.sum() >= max(2000, self.k_strf):
            p_samp = p_samp[non_silent]

        p_norm = self._normalize_patches(p_samp)
        self.zca_mean, self.zca_mat = _fit_patch_zca(p_norm, zca_eps=self.zca_eps, device=self.device)
        p_zca = ((p_norm.to(self.device) - self.zca_mean) @ self.zca_mat).cpu()
        self.norm_scale = float(p_zca.norm(dim=1).mean().item())
        self.w_strf, cos_v, act_v = _krotov_wta_fit(
            p_zca,
            k_units=self.k_strf,
            epochs=self.krotov_epochs,
            lr=self.lr,
            delta=self.krotov_delta,
            seed=self.seed,
            device=self.device,
            freeze_random=self.freeze_random,
        )
        self.fit_stats = {"strf_cos": cos_v, "strf_active": float(act_v)}
        return self.fit_stats

    @staticmethod
    def _shift_channels_tensor(sheet: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return sheet
        out = torch.zeros_like(sheet)
        if shift > 0:
            out[:, :, :, shift:] = sheet[:, :, :, :-shift]
        else:
            out[:, :, :, :shift] = sheet[:, :, :, -shift:]
        return out

    @torch.no_grad()
    def _extract_sheet_batch(self, sb: torch.Tensor) -> Tuple[torch.Tensor, float]:
        b, _, t_len, c_len = sb.shape
        kt, kf = self.kernel_size
        st, sf = self.stride
        lh = (t_len - kt) // st + 1
        lw = (c_len - kf) // sf + 1
        unf = F.unfold(sb, kernel_size=self.kernel_size, stride=self.stride)
        p = self._normalize_patches(unf.permute(0, 2, 1).reshape(-1, self.d_patch))
        p = (p - self.zca_mean) @ self.zca_mat

        ws = self.w_strf * float(self.norm_scale)
        p_sq = (p * p).sum(dim=1, keepdim=True)
        w_sq = (ws * ws).sum(dim=1, keepdim=True).T
        dist = torch.sqrt(torch.clamp(p_sq + w_sq - 2.0 * (p @ ws.T), min=0.0) + 1e-8)
        act = F.relu(dist.mean(dim=1, keepdim=True) - dist)
        sp = float((act <= 1e-6).float().mean().item())
        fmap = act.view(b, lh, lw, self.k_strf).permute(0, 3, 1, 2)
        pooled = _grid_pool_2d(fmap, self.n_phases, self.n_freq_bands, pool_mode=self.pool_mode)
        if self.shunting_enabled:
            pooled = pooled / (pooled.norm(dim=1, keepdim=True) + 1e-8)
        return pooled, sp

    @torch.no_grad()
    def forward(self, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
        sheet = self._to_cochlear_sheet(X)
        feats = []
        sp_vals = []
        for s0 in range(0, len(sheet), batch_size):
            sb = sheet[s0 : s0 + batch_size].to(self.device)
            shift_outs = []
            for sh in self.freq_shifts:
                s_sh = self._shift_channels_tensor(sb, sh)
                fb, sp = self._extract_sheet_batch(s_sh)
                shift_outs.append(fb)
                sp_vals.append(sp)
            stack = torch.stack(shift_outs, dim=0)
            mean_f = stack.mean(dim=0)
            if self.shift_pool == "mean_max":
                out = torch.cat([mean_f, stack.amax(dim=0)], dim=1)
            else:
                out = mean_f
            if self.shunting_enabled:
                out = out / (out.norm(dim=1, keepdim=True) + 1e-8)
            feats.append(out.cpu().numpy().astype(np.float64))
        self.last_sparsity = float(np.mean(sp_vals)) if sp_vals else 0.0
        return np.concatenate(feats, axis=0)


class PitchTimeEquivariantPAULAD:
    """Multi-Scale Resonant PAULA-D Cortex with Joint Pitch-Shift & Time-Warp Equivariance.

    Evaluates 3-scale resonant PAULA-D microcircuits (fast onset, mid phoneme, slow syllable)
    in Rust across joint (time_scale, freq_shift) transformations with causal onset alignment
    and exact 10x / 0.1x loudness invariance.
    """

    def __init__(
        self,
        n_inputs: int,
        scales: Optional[Sequence[Dict]] = None,
        freq_shifts: Sequence[int] = (-6, -3, 0, 3, 6),
        time_scales: Sequence[float] = (0.85, 1.0, 1.15),
        onset_align: bool = True,
        onset_rel_thresh: float = 0.15,
        pool_mode: str = "mean",
        n_phases: int = 4,
        shunting_enabled: bool = True,
        shunting_eps: float = 1e-4,
        seed: int = 11,
    ):
        self.n_inputs = int(n_inputs)
        self.freq_shifts = tuple(int(s) for s in freq_shifts)
        self.time_scales = tuple(float(ts) for ts in time_scales)
        self.onset_align = bool(onset_align)
        self.onset_rel_thresh = float(onset_rel_thresh)
        self.pool_mode = str(pool_mode)
        self.n_phases = int(n_phases)
        self.shunting_enabled = bool(shunting_enabled)

        if scales is None:
            scales = [
                # Fast onset / transient band-pass resonant scale
                dict(h_neurons=512, fan_in=14, max_in_delay=12, psp_decay=0.45, res_omega_max=2.8, lam_min=1.2, lam_max=5.0),
                # Mid phoneme resonant scale
                dict(h_neurons=768, fan_in=16, max_in_delay=22, psp_decay=0.68, res_omega_max=2.0, lam_min=2.0, lam_max=10.0),
                # Slow syllable / vowel integrator scale
                dict(h_neurons=512, fan_in=18, max_in_delay=32, psp_decay=0.82, res_omega_max=1.4, lam_min=3.5, lam_max=15.0),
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
                    tonotopic_frac=0.82,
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

    def _align_onset(self, X: np.ndarray) -> np.ndarray:
        if not self.onset_align:
            return X
        n, t_len, _ = X.shape
        out = np.zeros_like(X)
        energy = np.abs(X).sum(axis=2)
        max_shift = max(0, t_len // 3)
        for i in range(n):
            ei = energy[i]
            nz = ei[ei > 0]
            if nz.size == 0:
                out[i] = X[i]
                continue
            thr = self.onset_rel_thresh * float(nz.mean())
            hits = np.flatnonzero(ei >= thr)
            t0 = int(hits[0]) if hits.size > 0 else 0
            t0 = min(t0, max_shift)
            if t0 > 0:
                out[i, : t_len - t0] = X[i, t0:]
            else:
                out[i] = X[i]
        return out

    @staticmethod
    def _time_warp(X: np.ndarray, scale: float) -> np.ndarray:
        if abs(scale - 1.0) < 1e-6:
            return X
        n, t_len, c = X.shape
        # Map output tick t -> source coordinate t / scale anchored at t=0
        src = np.arange(t_len, dtype=np.float64) / float(scale)
        idx0 = np.floor(src).astype(np.int64)
        frac = (src - idx0)[None, :, None]
        idx1 = np.minimum(idx0 + 1, t_len - 1)
        valid0 = idx0 < t_len
        idx0_c = np.minimum(idx0, t_len - 1)
        warped = (1.0 - frac) * X[:, idx0_c, :] + frac * X[:, idx1, :]
        warped[:, ~valid0, :] = 0.0
        return warped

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
        X_arr = self._align_onset(np.asarray(X, dtype=np.float64))
        view_feats = []
        sp_list, sy_list = [], []

        for ts in self.time_scales:
            Xt = self._time_warp(X_arr, ts)
            for sh in self.freq_shifts:
                Xs = self._shift_channels(Xt, sh)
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
                view_feats.append(np.concatenate(parts, axis=1))
                sp_list.append(sp_num / max(1.0, sp_den))
                sy_list.append(sy_tot)

        stack = np.stack(view_feats, axis=0)
        self.last_sparsity = float(np.mean(sp_list))
        self.last_synops_per_sample = float(np.sum(sy_list))
        mean_f = stack.mean(axis=0)
        if self.pool_mode == "mean_max":
            out = np.concatenate([mean_f, stack.max(axis=0)], axis=1)
        elif self.pool_mode == "max":
            out = stack.max(axis=0)
        else:
            out = mean_f
        if self.shunting_enabled:
            out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
        return out
