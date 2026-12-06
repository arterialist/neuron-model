"""Extract time-series features directly from `.pact` or `.h5` (LazyActivityDataset) samples."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from neuron._rust_bridge import get_rust_module
from snn_classification_realtime.activity_dataset_builder.datasets import (
    LazyActivityDataset,
)


def extract_features_from_hdf5_sample(
    sample: dict[str, Any],
    feature_types: list[str],
    max_ticks: int | None = None,
) -> torch.Tensor:
    """Extract combined time series from a LazyActivityDataset sample.

    Args:
        sample: Dict with u, t_ref, fr, spikes, label, neuron_ids
        feature_types: List of feature types (firings, avg_S, avg_t_ref)
        max_ticks: Optional cap on number of ticks per sample

    Returns:
        Tensor of shape [T, N] or [T, N * len(feature_types)]
    """
    u_tensor = sample["u"]
    spikes = sample["spikes"]
    ticks, neurons = u_tensor.shape
    t_eff = min(ticks, max_ticks) if max_ticks is not None else ticks

    if len(feature_types) == 1:
        ft = feature_types[0]
        if ft == "firings":
            firing_tensor = torch.zeros(t_eff, neurons, dtype=torch.float32)
            if len(spikes) > 0:
                if max_ticks is not None:
                    mask = spikes[:, 0] < t_eff
                    sp = spikes[mask]
                else:
                    sp = spikes
                if len(sp) > 0:
                    firing_tensor[sp[:, 0], sp[:, 1]] = 1.0
            return firing_tensor
        if ft == "avg_S":
            return u_tensor[:t_eff].float()
        if ft == "avg_t_ref":
            return sample["t_ref"][:t_eff].float()
        raise ValueError(f"Unknown feature type: {ft}")

    feature_tensors = []
    firing_tensor = None
    for ft in feature_types:
        if ft == "firings":
            if firing_tensor is None:
                firing_tensor = torch.zeros(t_eff, neurons, dtype=torch.float32)
                if len(spikes) > 0:
                    sp = spikes[spikes[:, 0] < t_eff] if max_ticks is not None else spikes
                    if len(sp) > 0:
                        firing_tensor[sp[:, 0], sp[:, 1]] = 1.0
            feature_tensors.append(firing_tensor)
        elif ft == "avg_S":
            feature_tensors.append(u_tensor[:t_eff].float())
        elif ft == "avg_t_ref":
            feature_tensors.append(sample["t_ref"][:t_eff].float())
        else:
            raise ValueError(f"Unknown feature type: {ft}")
    return torch.cat(feature_tensors, dim=1)


def extract_all_from_hdf5(
    dataset: LazyActivityDataset,
    feature_types: list[str],
    max_samples: int | None = None,
    max_ticks: int | None = None,
) -> tuple[list[torch.Tensor], list[int]]:
    """Extract features from all `.pact` or `.h5` samples.

    Returns:
        Tuple of (list of time series tensors, list of labels)
    """
    rust_mod = get_rust_module()
    if getattr(dataset, "is_pact", False) and getattr(dataset, "pact_path", None) and rust_mod is not None:
        buf, lbl_bytes, n_samples, ticks_eff, total_dim = rust_mod.extract_features_pact(
            dataset.pact_path,
            list(feature_types),
            int(max_ticks) if max_ticks is not None else None,
            int(max_samples) if max_samples is not None else None,
        )
        if n_samples == 0 or ticks_eff == 0 or total_dim == 0:
            return [], []
        arr = np.frombuffer(buf, dtype=np.float32).reshape(n_samples, ticks_eff, total_dim).copy()
        tensor_3d = torch.from_numpy(arr)
        labels_arr = np.frombuffer(lbl_bytes, dtype=np.int64)
        return [tensor_3d[i] for i in range(n_samples)], [int(x) for x in labels_arr]

    all_data: list[torch.Tensor] = []
    all_labels: list[int] = []
    num_samples = len(dataset)
    if max_samples is not None:
        num_samples = min(num_samples, max_samples)

    for i in range(num_samples):
        sample = dataset[i]
        label = int(sample["label"])
        time_series = extract_features_from_hdf5_sample(
            sample, feature_types, max_ticks=max_ticks
        )
        if time_series.numel() > 0:
            all_data.append(time_series)
            all_labels.append(label)

    return all_data, all_labels
