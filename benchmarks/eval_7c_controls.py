#!/usr/bin/env python3
"""Deterministic single-clip 80-bin SHD forecasting and reversal controls
for Experiment 7C: persistence, unconditional training-mean template,
channel-wise affine persistence, and late-minus-early spike-count envelope
reversal AUROC.

Uses 32-clip batch-averaged test MSE matching Experiment 7C's evaluation loop.

Usage (from the neuron-model repository root using its Python environment):
  PYTHONPATH=. .venv/bin/python eval_7c_controls.py --output exp7c_controls.json
Or override paths explicitly via --neuron-model-dir / --output (or env vars
NEURON_MODEL_DIR and EXP7C_CONTROLS_OUT).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np


def _resolve_repo_root(cli_dir: str | None) -> Path | None:
    candidates: list[Path] = []
    if cli_dir:
        candidates.append(Path(cli_dir).expanduser())
    env_dir = os.environ.get("NEURON_MODEL_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    cwd = Path.cwd()
    candidates.extend([
        cwd,
        cwd.parent / "neuron-model",
        Path(__file__).resolve().parent.parent.parent / "neuron-model",
    ])
    for cand in candidates:
        if (cand / "benchmarks" / "data_loaders.py").is_file():
            return cand.resolve()
    return None


def _import_load_shd(cli_dir: str | None):
    try:
        from benchmarks.data_loaders import load_shd  # type: ignore
        return load_shd
    except ImportError:
        repo_root = _resolve_repo_root(cli_dir)
        if repo_root is not None and str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from benchmarks.data_loaders import load_shd  # type: ignore
        return load_shd


def batch_mse(y: np.ndarray, pred: np.ndarray, batch_size: int = 32) -> float:
    """Average MSE over 32-clip test batches, matching exp7c evaluation aggregation."""
    vals = []
    for i in range(0, len(y), batch_size):
        yb = y[i : i + batch_size]
        pb = pred if pred.shape[0] == 1 else pred[i : i + batch_size]
        vals.append(float(np.mean((yb - pb) ** 2)))
    return float(np.mean(vals))


def compute_controls(load_shd_fn) -> dict:
    data = load_shd_fn(n_bins=80, n_channels=140, max_time=1.0, use_cache=True)
    x_tr = np.asarray(data["X_train"], dtype=np.float32)
    x_te = np.asarray(data["X_test"], dtype=np.float32)

    horizons: dict[str, dict[str, float]] = {}
    for h in (1, 3, 5):
        src_tr = x_tr[:, :-h, :]
        tgt_tr = x_tr[:, h:, :]
        src_te = x_te[:, :-h, :]
        tgt_te = x_te[:, h:, :]

        persist_mse = batch_mse(tgt_te, src_te)

        # Unconditional training-mean template per target tick and channel
        tpl = tgt_tr.mean(axis=0, keepdims=True)
        tpl_mse = batch_mse(tgt_te, tpl)
        tpl_drop = 100.0 * (1.0 - tpl_mse / persist_mse)

        # Channel-wise affine persistence fitted by OLS on train
        sx = src_tr.mean(axis=(0, 1), keepdims=True, dtype=np.float64)
        sy = tgt_tr.mean(axis=(0, 1), keepdims=True, dtype=np.float64)
        cov_xy = (src_tr * tgt_tr).mean(axis=(0, 1), keepdims=True, dtype=np.float64) - sx * sy
        var_x = (src_tr * src_tr).mean(axis=(0, 1), keepdims=True, dtype=np.float64) - sx * sx
        slope = cov_xy / (var_x + 1e-9)
        aff_pred = (sy + slope * (src_te - sx)).astype(np.float32)
        aff_mse = batch_mse(tgt_te, aff_pred)
        aff_drop = 100.0 * (1.0 - aff_mse / persist_mse)

        horizons[f"h{h}"] = {
            "persistence_mse": persist_mse,
            "template_mse": tpl_mse,
            "template_drop_pct": tpl_drop,
            "affine_mse": aff_mse,
            "affine_drop_pct": aff_drop,
        }

    # Count-envelope reversal diagnostic on full 80-bin test clips (half credit for ties)
    early = x_te[:, :40, :].sum(axis=(1, 2), dtype=np.float64)
    late = x_te[:, 40:, :].sum(axis=(1, 2), dtype=np.float64)
    diff_fwd = late - early
    diff_rev = early - late
    gt = (diff_rev[:, None] > diff_fwd[None, :]).mean()
    eq = (diff_rev[:, None] == diff_fwd[None, :]).mean()
    rev_auroc = float(gt + 0.5 * eq)

    return {
        "dataset": "SHD official 80-bin x 140-ch",
        "n_train": int(x_tr.shape[0]),
        "n_test": int(x_te.shape[0]),
        "batch_size": 32,
        "horizons": horizons,
        "count_envelope_reversal_auroc": rev_auroc,
    }


def parse_args() -> argparse.Namespace:
    default_out = os.environ.get(
        "EXP7C_CONTROLS_OUT",
        str(Path(__file__).resolve().parent / "exp7c_controls.json"),
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--neuron-model-dir",
        default=None,
        help="Path to the neuron-model repository root (optional when PYTHONPATH includes it).",
    )
    parser.add_argument(
        "--output",
        default=default_out,
        help="Destination JSON path (defaults to exp7c_controls.json next to this script).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_shd_fn = _import_load_shd(args.neuron_model_dir)
    summary = compute_controls(load_shd_fn)
    out_path = Path(args.output).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
