"""Per-dimension feature scaling for variable-length time series."""

from typing import Any, Optional

import numpy as np
import torch

from neuron._rust_bridge import get_rust_module


class FeatureScaler:
    """Fits per-dimension scaling statistics over variable-length time series.

    Scaling is computed across ALL timesteps of the training samples for each
    feature dimension independently to avoid temporal information leakage.
    """

    def __init__(self, method: str, eps: float = 1e-8) -> None:
        self.method = method
        self.eps = float(eps)
        self._fitted = False
        self._mean: Optional[torch.Tensor] = None
        self._std: Optional[torch.Tensor] = None
        self._min: Optional[torch.Tensor] = None
        self._max: Optional[torch.Tensor] = None
        self._max_abs: Optional[torch.Tensor] = None

    def fit(self, samples: list[torch.Tensor]) -> None:
        if self.method == "none":
            self._fitted = True
            return

        if not samples:
            raise ValueError("Cannot fit scaler on empty sample list")

        first = samples[0]
        if first.ndim != 2:
            raise ValueError("Each sample must be a 2D tensor [T, D]")
        feature_dim = int(first.shape[1])

        if self.method == "standard":
            running_sum = torch.zeros(feature_dim, dtype=torch.float32)
            running_sumsq = torch.zeros(feature_dim, dtype=torch.float32)
            total_count = 0
            for ts in samples:
                if ts.numel() == 0:
                    continue
                running_sum += ts.sum(dim=0)
                running_sumsq += (ts * ts).sum(dim=0)
                total_count += int(ts.shape[0])
            if total_count == 0:
                raise ValueError("All training samples are empty; cannot fit scaler")
            mean = running_sum / float(total_count)
            var = torch.clamp(
                running_sumsq / float(total_count) - mean * mean, min=0.0
            )
            self._mean = mean
            self._std = torch.sqrt(var)
            self._fitted = True
            return

        if self.method == "minmax":
            cur_min = torch.full((feature_dim,), float("inf"), dtype=torch.float32)
            cur_max = torch.full((feature_dim,), float("-inf"), dtype=torch.float32)
            for ts in samples:
                if ts.numel() == 0:
                    continue
                tmin = ts.min(dim=0).values
                tmax = ts.max(dim=0).values
                cur_min = torch.minimum(cur_min, tmin)
                cur_max = torch.maximum(cur_max, tmax)
            self._min = cur_min
            self._max = cur_max
            self._fitted = True
            return

        if self.method == "maxabs":
            cur_max_abs = torch.zeros(feature_dim, dtype=torch.float32)
            for ts in samples:
                if ts.numel() == 0:
                    continue
                tmax_abs = ts.abs().max(dim=0).values
                cur_max_abs = torch.maximum(cur_max_abs, tmax_abs)
            self._max_abs = cur_max_abs
            self._fitted = True
            return

        raise ValueError(f"Unknown scaler method: {self.method}")

    def transform(self, sample: torch.Tensor) -> torch.Tensor:
        if not self._fitted or self.method == "none" or sample.numel() == 0:
            return sample
        if sample.ndim != 2:
            raise ValueError("Each sample must be a 2D tensor [T, D]")

        if self.method == "standard":
            assert self._mean is not None and self._std is not None
            denom = self._std + self.eps
            return (sample - self._mean) / denom

        if self.method == "minmax":
            assert self._min is not None and self._max is not None
            scale = self._max - self._min
            scale = torch.where(scale == 0, torch.full_like(scale, 1.0), scale)
            return (sample - self._min) / (scale + self.eps)

        if self.method == "maxabs":
            assert self._max_abs is not None
            denom = self._max_abs + self.eps
            return sample / denom

        return sample

    def fit_transform_pair(
        self,
        train_samples: list[torch.Tensor],
        test_samples: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Fit on `train_samples` and transform both splits (Rust-accelerated when eligible)."""
        if self.method == "none":
            self._fitted = True
            return train_samples, test_samples

        rust_mod = get_rust_module()
        if (
            rust_mod is not None
            and train_samples
            and all(ts.ndim == 2 and ts.numel() > 0 for ts in train_samples)
            and all(ts.ndim == 2 for ts in test_samples)
        ):
            dim = int(train_samples[0].shape[1])
            if all(int(ts.shape[1]) == dim for ts in train_samples) and all(
                int(ts.shape[1]) == dim for ts in test_samples if ts.numel() > 0
            ):
                train_shapes = [(int(ts.shape[0]), int(ts.shape[1])) for ts in train_samples]
                test_shapes = [(int(ts.shape[0]), int(ts.shape[1])) for ts in test_samples]
                train_cat = torch.cat(train_samples, dim=0).contiguous().to(torch.float32)
                if test_samples:
                    non_empty_test = [ts for ts in test_samples if ts.numel() > 0]
                    test_cat = (
                        torch.cat(non_empty_test, dim=0).contiguous().to(torch.float32)
                        if non_empty_test
                        else torch.empty((0, dim), dtype=torch.float32)
                    )
                else:
                    test_cat = torch.empty((0, dim), dtype=torch.float32)

                tr_bytes, te_bytes, stat_a, stat_b = rust_mod.fit_transform_scaler(
                    train_cat.numpy().tobytes(),
                    test_cat.numpy().tobytes(),
                    dim,
                    self.method,
                    float(self.eps),
                )

                if self.method == "standard":
                    self._mean = torch.tensor(stat_a, dtype=torch.float32)
                    self._std = torch.tensor(stat_b, dtype=torch.float32)
                elif self.method == "minmax":
                    self._min = torch.tensor(stat_a, dtype=torch.float32)
                    self._max = torch.tensor(stat_b, dtype=torch.float32)
                elif self.method == "maxabs":
                    self._max_abs = torch.tensor(stat_a, dtype=torch.float32)
                self._fitted = True

                tr_flat = torch.from_numpy(
                    np.frombuffer(tr_bytes, dtype=np.float32).reshape(-1, dim).copy()
                )
                te_flat = (
                    torch.from_numpy(
                        np.frombuffer(te_bytes, dtype=np.float32).reshape(-1, dim).copy()
                    )
                    if len(te_bytes) > 0
                    else torch.empty((0, dim), dtype=torch.float32)
                )

                out_train: list[torch.Tensor] = []
                cur = 0
                for rows, _ in train_shapes:
                    out_train.append(tr_flat[cur : cur + rows])
                    cur += rows

                out_test: list[torch.Tensor] = []
                cur = 0
                for rows, cols in test_shapes:
                    if rows == 0:
                        out_test.append(torch.empty((0, cols), dtype=torch.float32))
                    else:
                        out_test.append(te_flat[cur : cur + rows])
                        cur += rows
                return out_train, out_test

        self.fit(train_samples)
        return (
            [self.transform(ts) for ts in train_samples],
            [self.transform(ts) for ts in test_samples],
        )

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {"method": self.method, "eps": self.eps}
        if self._mean is not None:
            state["mean"] = self._mean.detach().cpu()
        if self._std is not None:
            state["std"] = self._std.detach().cpu()
        if self._min is not None:
            state["min"] = self._min.detach().cpu()
        if self._max is not None:
            state["max"] = self._max.detach().cpu()
        if self._max_abs is not None:
            state["max_abs"] = self._max_abs.detach().cpu()
        return state
