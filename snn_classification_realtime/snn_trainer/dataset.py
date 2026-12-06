"""Dataset and collate utilities for activity time-series."""

import gzip
import os
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from neuron._rust_bridge import get_rust_module


def load_tensor_file(path: str, *, weights_only: bool = True) -> Any:
    """Load a `.pdat`, `.pt.gz`, or `.pt` tensor file seamlessly."""
    base = path
    for ext in (".pdat", ".pt.gz", ".pt"):
        if base.endswith(ext):
            base = base[: -len(ext)]
            break

    pdat_path = base + ".pdat"
    rust_mod = get_rust_module()
    if os.path.exists(pdat_path) and rust_mod is not None:
        kind, buf, shapes = rust_mod.load_pdat(pdat_path)
        if kind == "f32_list":
            if not shapes:
                return []
            total_cols = shapes[0][1]
            arr = np.frombuffer(buf, dtype=np.float32).reshape(-1, total_cols).copy()
            big = torch.from_numpy(arr)
            out = []
            cur = 0
            for rows, cols in shapes:
                if rows == 0:
                    out.append(torch.empty((0, cols), dtype=torch.float32))
                else:
                    out.append(big[cur : cur + rows])
                    cur += rows
            return out
        if kind == "i64_1d":
            arr = np.frombuffer(buf, dtype=np.int64).copy()
            return torch.from_numpy(arr)

    gz_path = path + ".gz" if not path.endswith(".gz") else path
    if path.endswith(".pdat"):
        gz_path = base + ".pt.gz"
    if os.path.exists(gz_path):
        with gzip.open(gz_path, "rb") as f:
            return torch.load(f, weights_only=weights_only)  # type: ignore[arg-type]
    pt_path = base + ".pt" if path.endswith(".pdat") else path
    return torch.load(pt_path, weights_only=weights_only)


class ActivityDataset(Dataset):
    """Custom PyTorch Dataset for activity time-series data."""

    def __init__(self, data_path: str, labels_path: str) -> None:
        self.data = load_tensor_file(data_path)
        self.labels = load_tensor_file(labels_path)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.data[idx], self.labels[idx]


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom collate function to handle variable length sequences by padding."""
    data, labels = zip(*batch)
    padded_data = torch.nn.utils.rnn.pad_sequence(
        data, batch_first=True, padding_value=0
    )
    stacked_labels = torch.stack(
        [torch.as_tensor(label) for label in labels], dim=0
    )
    return padded_data, stacked_labels
