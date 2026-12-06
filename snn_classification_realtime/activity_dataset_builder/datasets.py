"""Compact (.pact) and HDF5-based dataset classes for neural activity data."""

from __future__ import annotations

import json
import os
from typing import Any

import h5py
import numpy as np
import torch

from neuron._rust_bridge import get_rust_module


def _build_meta_attrs(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Serialize build metadata to canonical `build_*` attribute keys."""
    if not meta:
        return {}
    return {
        "build_shuffle_seed": int(meta["shuffle_seed"]),
        "build_ticks_per_image": int(meta["ticks_per_image"]),
        "build_images_per_label": int(meta["images_per_label"]),
        "build_dataset_name": str(meta["dataset_name"]),
        "build_num_classes": int(meta["num_classes"]),
        "build_network_path": str(meta["network_path"]),
        "build_cifar10_color_norm": float(meta["cifar10_color_normalization_factor"]),
        "build_signal_gain": float(meta.get("signal_gain", 1.0)),
        "build_ablation": str(meta["ablation"]),
        "build_tick_ms": int(meta["tick_ms"]),
        "build_use_multiprocessing": int(bool(meta["use_multiprocessing"])),
        "build_fresh_run_per_label": int(bool(meta["fresh_run_per_label"])),
        "build_fresh_run_per_image": int(bool(meta["fresh_run_per_image"])),
        "build_export_network_states": int(bool(meta["export_network_states"])),
        "build_start_web_server": int(bool(meta["start_web_server"])),
        "build_dataset_base": str(meta["dataset_base"]),
    }


def _validate_attrs_dict(attrs: dict[str, Any] | Any, identity: dict[str, Any]) -> list[str]:
    """Return human-readable errors if stored attrs do not match ``identity``."""
    errs: list[str] = []
    checks: list[tuple[str, str, Any]] = [
        ("build_shuffle_seed", "shuffle_seed", int(identity["shuffle_seed"])),
        ("build_ticks_per_image", "ticks_per_image", int(identity["ticks_per_image"])),
        ("build_images_per_label", "images_per_label", int(identity["images_per_label"])),
        ("build_dataset_name", "dataset_name", str(identity["dataset_name"])),
        ("build_num_classes", "num_classes", int(identity["num_classes"])),
        (
            "build_network_path",
            "network_path",
            os.path.abspath(str(identity["network_path"])),
        ),
        ("build_ablation", "ablation", str(identity["ablation"])),
        (
            "build_cifar10_color_norm",
            "cifar10_color_normalization_factor",
            float(identity["cifar10_color_normalization_factor"]),
        ),
        ("build_tick_ms", "tick_ms", int(identity["tick_ms"])),
        (
            "build_use_multiprocessing",
            "use_multiprocessing",
            int(bool(identity["use_multiprocessing"])),
        ),
        (
            "build_fresh_run_per_label",
            "fresh_run_per_label",
            int(bool(identity["fresh_run_per_label"])),
        ),
        (
            "build_fresh_run_per_image",
            "fresh_run_per_image",
            int(bool(identity["fresh_run_per_image"])),
        ),
        (
            "build_export_network_states",
            "export_network_states",
            int(bool(identity["export_network_states"])),
        ),
        (
            "build_start_web_server",
            "start_web_server",
            int(bool(identity["start_web_server"])),
        ),
        ("build_dataset_base", "dataset_base", str(identity["dataset_base"])),
    ]
    for attr, field, expected in checks:
        if attr not in attrs:
            errs.append(f"Dataset missing attribute {attr!r} (need current tool to resume)")
            continue
        got = attrs[attr]
        if isinstance(expected, float):
            ok = abs(float(got) - expected) <= 1e-9
        elif attr == "build_network_path":
            ok = os.path.abspath(str(got)) == expected
        elif isinstance(expected, str):
            ok = str(got) == expected
        else:
            ok = int(got) == int(expected)
        if not ok:
            errs.append(f"{field}: dataset has {got!r}, this run has {expected!r}")

    stored_gain = float(attrs.get("build_signal_gain", 1.0))
    expected_gain = float(identity.get("signal_gain", 1.0))
    if abs(stored_gain - expected_gain) > 1e-9:
        errs.append(
            f"signal_gain: dataset has {stored_gain!r}, this run has {expected_gain!r}"
        )
    return errs


class LazyActivityDataset(torch.utils.data.Dataset):
    """Dataset class for reading neural activity data lazily from `.pact` or `.h5` files."""

    def __init__(self, data_dir: str) -> None:
        data_path = os.fspath(data_dir)
        if data_path.endswith(".pact"):
            self.data_dir = os.path.dirname(data_path)
            pact_path = data_path
            h5_path = ""
        elif data_path.endswith(".h5"):
            self.data_dir = os.path.dirname(data_path)
            pact_path = ""
            h5_path = data_path
        else:
            self.data_dir = data_path
            pact_path = os.path.join(data_path, "activity_dataset.pact")
            h5_path = os.path.join(data_path, "activity_dataset.h5")

        self.is_pact = False
        self.pact_path: str | None = None
        self._pact_reader: Any = None
        self.h5_file: Any = None

        rust_mod = get_rust_module()
        if pact_path and os.path.isfile(pact_path) and rust_mod is not None:
            self._pact_reader = rust_mod.PactReader.open(pact_path)
            self.is_pact = True
            self.pact_path = pact_path
            self.num_samples = int(self._pact_reader.num_samples)
            neuron_id_strings = list(self._pact_reader.neuron_ids)
            try:
                self.neuron_ids = [int(s) for s in neuron_id_strings]
            except ValueError:
                self.neuron_ids = neuron_id_strings
            self.layer_structure = list(self._pact_reader.layer_structure)
            self.ablation = str(self._pact_reader.ablation or "none")
            return

        if not h5_path or not os.path.exists(h5_path):
            if pact_path and os.path.isfile(pact_path):
                raise RuntimeError(
                    f"Found {pact_path} but the Rust `_paula_rust` extension is unavailable/disabled."
                )
            raise FileNotFoundError(f"Activity dataset file not found in: {data_dir}")

        self.h5_file = h5py.File(h5_path, "r")
        if "num_samples" in self.h5_file:
            self.num_samples = int(self.h5_file["num_samples"][0])
        else:
            self.num_samples = self.h5_file["labels"].shape[0]

        if "neuron_ids" in self.h5_file:
            neuron_id_strings = list(self.h5_file["neuron_ids"].asstr())
            try:
                self.neuron_ids = [int(s) for s in neuron_id_strings]
            except ValueError:
                self.neuron_ids = neuron_id_strings
        else:
            metadata_path = os.path.join(self.data_dir, "metadata.npz")
            if os.path.exists(metadata_path):
                metadata = np.load(metadata_path)
                self.neuron_ids = list(metadata["ids"])
            else:
                raise FileNotFoundError(
                    "Neuron metadata not found in HDF5 file or metadata.npz. "
                    "This dataset may have been created with an older version. "
                    "Please recreate the dataset with the current version."
                )

        if "layer_structure" in self.h5_file:
            self.layer_structure = list(self.h5_file["layer_structure"])
        else:
            self.layer_structure = [len(self.neuron_ids)]

        self.ablation = (
            self.h5_file.attrs.get("ablation", "none")
            if hasattr(self.h5_file, "attrs")
            else "none"
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.is_pact:
            u_b, tr_b, fr_b, sp_b, label = self._pact_reader.read_sample(int(idx))
            ticks = int(self._pact_reader.ticks)
            n_neurons = int(self._pact_reader.num_neurons)
            u = torch.from_numpy(
                np.frombuffer(u_b, dtype=np.float32).reshape(ticks, n_neurons).copy()
            )
            t_ref = torch.from_numpy(
                np.frombuffer(tr_b, dtype=np.float32).reshape(ticks, n_neurons).copy()
            )
            fr = torch.from_numpy(
                np.frombuffer(fr_b, dtype=np.float32).reshape(ticks, n_neurons).copy()
            )
            if len(sp_b) > 0:
                spikes = torch.from_numpy(
                    np.frombuffer(sp_b, dtype=np.int32).reshape(-1, 2).copy()
                )
            else:
                spikes = torch.zeros((0, 2), dtype=torch.int32)
            return {
                "u": u,
                "t_ref": t_ref,
                "fr": fr,
                "spikes": spikes,
                "label": int(label),
                "neuron_ids": self.neuron_ids,
            }

        u = torch.from_numpy(self.h5_file["u"][idx])
        t_ref = torch.from_numpy(self.h5_file["t_ref"][idx])
        fr = torch.from_numpy(self.h5_file["fr"][idx])
        spikes_flat = self.h5_file["spikes"][idx]
        if len(spikes_flat) > 0:
            spikes = torch.from_numpy(spikes_flat.reshape(-1, 2))
        else:
            spikes = torch.zeros((0, 2), dtype=torch.int32)
        label = int(self.h5_file["labels"][idx])

        return {
            "u": u,
            "t_ref": t_ref,
            "fr": fr,
            "spikes": spikes,
            "label": label,
            "neuron_ids": self.neuron_ids,
        }

    def close(self) -> None:
        """Close underlying file handle."""
        if getattr(self, "_pact_reader", None) is not None:
            self._pact_reader.close()
            self._pact_reader = None
        if getattr(self, "h5_file", None) is not None:
            self.h5_file.close()
            self.h5_file = None

    def __del__(self) -> None:
        self.close()


class CompactActivityRecorder:
    """Rust-backed compact lossless `.pact` recorder (zstd + byte-shuffle + const-elim)."""

    def __init__(
        self,
        output_dir: str,
        network: Any,
        ablation_name: str | None = None,
        build_meta: dict[str, Any] | None = None,
        storage_dtype: str = "float32",
        compression_level: int = 3,
    ) -> None:
        rust_mod = get_rust_module()
        if rust_mod is None:
            raise RuntimeError("CompactActivityRecorder requires the Rust `_paula_rust` module")
        self._rust_mod = rust_mod
        self.output_dir = output_dir
        self.ablation_name = ablation_name or "none"
        self.storage_dtype = storage_dtype
        self.use_f16 = storage_dtype == "float16"
        self.compression_level = int(compression_level)
        os.makedirs(output_dir, exist_ok=True)

        self.uuid_to_idx = {uid: i for i, uid in enumerate(network.neurons.keys())}
        self.idx_to_uuid = list(network.neurons.keys())
        self.num_neurons = len(self.idx_to_uuid)
        self.layer_structure = self._extract_layer_structure(network)

        self.pact_path = os.path.join(output_dir, "activity_dataset.pact")
        self._writer: Any = None
        self.current_sample_idx = 0
        self._build_meta = build_meta
        self._pending_samples: dict[int, tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _extract_layer_structure(self, network: Any) -> list[int]:
        layers: dict[int, list[Any]] = {}
        for neuron_id, neuron in network.neurons.items():
            layer_idx = getattr(neuron, "metadata", {}).get("layer", 0)
            layers.setdefault(layer_idx, []).append(neuron_id)
        if layers:
            return [
                len(sorted(layers[k], key=lambda x: self.uuid_to_idx[x]))
                for k in sorted(layers.keys())
            ]
        return [self.num_neurons]

    def _ensure_writer(self, ticks: int) -> None:
        if self._writer is not None:
            return
        attrs_json = json.dumps(_build_meta_attrs(self._build_meta))
        neuron_ids_str = [str(uid) for uid in self.idx_to_uuid]
        self._writer = self._rust_mod.PactWriter.create(
            self.pact_path,
            int(ticks),
            int(self.num_neurons),
            neuron_ids_str,
            [int(x) for x in self.layer_structure],
            self.ablation_name,
            attrs_json,
            self.use_f16,
            self.compression_level,
        )

    @property
    def writer(self) -> Any:
        return self._writer

    def open_existing_for_resume(
        self,
        truncate_to: int,
        run_identity: dict[str, Any],
    ) -> None:
        if not os.path.isfile(self.pact_path):
            raise FileNotFoundError(f"Cannot resume: missing {self.pact_path}")
        if self._writer is not None:
            raise RuntimeError("PACT writer already open")

        ticks_per_image = int(run_identity["ticks_per_image"])
        reader = self._rust_mod.PactReader.open(self.pact_path)
        try:
            if int(reader.num_neurons) != self.num_neurons:
                raise ValueError(
                    "Resume aborted: neuron count in PACT does not match current network "
                    f"(file {reader.num_neurons} vs network {self.num_neurons})."
                )
            if int(reader.ticks) != ticks_per_image:
                raise ValueError(
                    "Resume aborted: ticks_per_image in PACT does not match current run "
                    f"(file {reader.ticks} vs {ticks_per_image})."
                )
            attrs = json.loads(reader.attrs_json)
            attr_errs = _validate_attrs_dict(attrs, run_identity)
            if attr_errs:
                raise ValueError("Resume aborted: " + "; ".join(attr_errs))
            current_n = int(reader.num_samples)
        finally:
            reader.close()

        if truncate_to < 0:
            raise ValueError("truncate_to must be >= 0")
        if truncate_to > current_n:
            raise ValueError(
                f"Manifest committed_global_samples ({truncate_to}) exceeds PACT rows ({current_n})."
            )
        self._writer = self._rust_mod.PactWriter.open_for_resume(
            self.pact_path, int(truncate_to), self.compression_level
        )
        self.current_sample_idx = int(self._writer.num_samples)

    def init_buffer(self, ticks: int) -> None:
        self._ensure_writer(ticks)
        self.u_buf = np.zeros((ticks, self.num_neurons), dtype=np.float32)
        self.t_ref_buf = np.zeros((ticks, self.num_neurons), dtype=np.float32)
        self.fr_buf = np.zeros((ticks, self.num_neurons), dtype=np.float32)
        self.spikes: list[tuple[int, int]] = []

    def capture_tick(self, tick_idx: int, neurons_dict: dict[Any, Any]) -> None:
        for uid, neuron in neurons_dict.items():
            idx = self.uuid_to_idx[uid]
            self.u_buf[tick_idx, idx] = neuron.S
            self.t_ref_buf[tick_idx, idx] = neuron.t_ref
            self.fr_buf[tick_idx, idx] = neuron.F_avg
            if neuron.O > 0:
                self.spikes.append((tick_idx, idx))

    def save_sample(self, sample_idx: int, label: int) -> None:
        spike_arr = (
            np.array(self.spikes, dtype=np.int32).flatten()
            if self.spikes
            else np.zeros((0,), dtype=np.int32)
        )
        self.save_sample_from_buffers(
            sample_idx, label, self.u_buf, self.t_ref_buf, self.fr_buf, spike_arr
        )

    def save_sample_from_buffers(
        self,
        sample_idx: int,
        label: int,
        u_buf: np.ndarray,
        t_ref_buf: np.ndarray,
        fr_buf: np.ndarray,
        spike_arr: np.ndarray,
    ) -> None:
        if self._writer is None:
            if os.path.isfile(self.pact_path):
                raise RuntimeError(
                    "activity_dataset.pact exists but recorder was not opened for resume; "
                    "call open_existing_for_resume() first."
                )
            ticks = u_buf.shape[0] if u_buf is not None else 100
            self._ensure_writer(ticks)

        u_c = np.ascontiguousarray(u_buf, dtype=np.float32)
        tr_c = np.ascontiguousarray(t_ref_buf, dtype=np.float32)
        fr_c = np.ascontiguousarray(fr_buf, dtype=np.float32)
        sp_c = np.ascontiguousarray(spike_arr, dtype=np.int32).ravel()
        sidx = int(sample_idx)
        expected = int(self._writer.num_samples)
        if sidx == expected:
            self._writer.append_sample(
                sidx,
                int(label),
                u_c.tobytes(),
                tr_c.tobytes(),
                fr_c.tobytes(),
                sp_c.tobytes(),
            )
            self.current_sample_idx = sidx + 1
            while self.current_sample_idx in self._pending_samples:
                p_lbl, p_u, p_tr, p_fr, p_sp = self._pending_samples.pop(
                    self.current_sample_idx
                )
                self._writer.append_sample(
                    self.current_sample_idx,
                    p_lbl,
                    p_u.tobytes(),
                    p_tr.tobytes(),
                    p_fr.tobytes(),
                    p_sp.tobytes(),
                )
                self.current_sample_idx += 1
        elif sidx > expected:
            self._pending_samples[sidx] = (int(label), u_c, tr_c, fr_c, sp_c)
        else:
            raise ValueError(
                f"Sample index {sidx} already committed (expected >= {expected})"
            )

    def flush(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self.current_sample_idx = int(self._writer.num_samples)

    def close(self) -> None:
        if getattr(self, "_writer", None) is not None:
            self._writer.close()
            self._writer = None

    def __del__(self) -> None:
        self.close()


class HDF5TensorRecorder:
    """High-performance HDF5-based tensor recorder for neural activity data."""

    def __init__(
        self,
        output_dir: str,
        network: Any,
        ablation_name: str | None = None,
        build_meta: dict[str, Any] | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.ablation_name = ablation_name or "none"
        os.makedirs(output_dir, exist_ok=True)

        self.uuid_to_idx = {uid: i for i, uid in enumerate(network.neurons.keys())}
        self.idx_to_uuid = list(network.neurons.keys())
        self.num_neurons = len(self.idx_to_uuid)
        self.layer_structure = self._extract_layer_structure(network)

        self.h5_path = os.path.join(output_dir, "activity_dataset.h5")
        self.h5_file = None
        self.current_sample_idx = 0
        self._build_meta = build_meta
        self.u_dataset = None
        self.t_ref_dataset = None
        self.fr_dataset = None
        self.spikes_dataset = None
        self.labels_dataset = None
        self.num_samples_dataset = None

    def _extract_layer_structure(self, network: Any) -> list[int]:
        layers: dict[int, list[Any]] = {}
        for neuron_id, neuron in network.neurons.items():
            layer_idx = getattr(neuron, "metadata", {}).get("layer", 0)
            if layer_idx not in layers:
                layers[layer_idx] = []
            layers[layer_idx].append(neuron_id)

        if layers:
            layer_structure = []
            for layer_idx in sorted(layers.keys()):
                layer_neurons = sorted(
                    layers[layer_idx], key=lambda x: self.uuid_to_idx[x]
                )
                layer_structure.append(len(layer_neurons))
            return layer_structure

        return [self.num_neurons]

    def _create_datasets(self, ticks: int) -> None:
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "w")

        chunk_shape_u = (1, ticks, self.num_neurons)
        max_shape_u = (None, ticks, self.num_neurons)

        self.u_dataset = self.h5_file.create_dataset(
            "u",
            shape=(0, ticks, self.num_neurons),
            maxshape=max_shape_u,
            dtype=np.float32,
            chunks=chunk_shape_u,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )

        self.t_ref_dataset = self.h5_file.create_dataset(
            "t_ref",
            shape=(0, ticks, self.num_neurons),
            maxshape=max_shape_u,
            dtype=np.float32,
            chunks=chunk_shape_u,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )

        self.fr_dataset = self.h5_file.create_dataset(
            "fr",
            shape=(0, ticks, self.num_neurons),
            maxshape=max_shape_u,
            dtype=np.float32,
            chunks=chunk_shape_u,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )

        self.spikes_dataset = self.h5_file.create_dataset(
            "spikes",
            shape=(0,),
            maxshape=(None,),
            dtype=h5py.special_dtype(vlen=np.dtype("int32")),
            chunks=(100,),
            compression="gzip",
        )

        self.labels_dataset = self.h5_file.create_dataset(
            "labels",
            shape=(0,),
            maxshape=(None,),
            dtype=np.int32,
            chunks=(1000,),
            compression="gzip",
        )

        self.num_samples_dataset = self.h5_file.create_dataset(
            "num_samples",
            shape=(1,),
            dtype=np.int32,
        )
        self.num_samples_dataset[0] = 0

        neuron_ids_str = [str(uid) for uid in self.idx_to_uuid]
        self.h5_file.create_dataset(
            "neuron_ids",
            data=neuron_ids_str,
            dtype=h5py.special_dtype(vlen=str),
            compression="gzip",
        )

        self.h5_file.create_dataset(
            "layer_structure",
            data=np.array(self.layer_structure, dtype=np.int32),
            compression="gzip",
        )

        self.h5_file.attrs["ablation"] = self.ablation_name
        for k, v in _build_meta_attrs(self._build_meta).items():
            self.h5_file.attrs[k] = v

    def _validate_resume_attrs(self, identity: dict[str, Any]) -> list[str]:
        return _validate_attrs_dict(self.h5_file.attrs, identity)

    def open_existing_for_resume(
        self,
        truncate_to: int,
        run_identity: dict[str, Any],
    ) -> None:
        if not os.path.isfile(self.h5_path):
            raise FileNotFoundError(f"Cannot resume: missing {self.h5_path}")
        if self.h5_file is not None:
            raise RuntimeError("HDF5 file already open")

        ticks_per_image = int(run_identity["ticks_per_image"])

        self.h5_file = h5py.File(self.h5_path, "a")
        self.u_dataset = self.h5_file["u"]
        self.t_ref_dataset = self.h5_file["t_ref"]
        self.fr_dataset = self.h5_file["fr"]
        self.spikes_dataset = self.h5_file["spikes"]
        self.labels_dataset = self.h5_file["labels"]
        self.num_samples_dataset = self.h5_file["num_samples"]

        if self.u_dataset.shape[2] != self.num_neurons:
            raise ValueError(
                "Resume aborted: neuron count in HDF5 does not match current network "
                f"(file {self.u_dataset.shape[2]} vs network {self.num_neurons})."
            )
        if self.u_dataset.shape[1] != ticks_per_image:
            raise ValueError(
                "Resume aborted: ticks_per_image in HDF5 does not match current run "
                f"(file {self.u_dataset.shape[1]} vs {ticks_per_image})."
            )
        attr_errs = self._validate_resume_attrs(run_identity)
        if attr_errs:
            raise ValueError("Resume aborted: " + "; ".join(attr_errs))

        current_n = int(self.u_dataset.shape[0])
        if truncate_to < 0:
            raise ValueError("truncate_to must be >= 0")
        if truncate_to > current_n:
            raise ValueError(
                f"Manifest committed_global_samples ({truncate_to}) exceeds HDF5 rows ({current_n})."
            )
        if truncate_to < current_n:
            self._truncate_sample_dim(truncate_to)

        self.current_sample_idx = int(self.num_samples_dataset[0])

    def _truncate_sample_dim(self, n: int) -> None:
        self.u_dataset.resize((n, self.u_dataset.shape[1], self.u_dataset.shape[2]))
        self.t_ref_dataset.resize((n, self.t_ref_dataset.shape[1], self.t_ref_dataset.shape[2]))
        self.fr_dataset.resize((n, self.fr_dataset.shape[1], self.fr_dataset.shape[2]))
        self.spikes_dataset.resize((n,))
        self.labels_dataset.resize((n,))
        self.num_samples_dataset[0] = n
        self.current_sample_idx = n

    def init_buffer(self, ticks: int) -> None:
        if self.h5_file is None:
            self._create_datasets(ticks)

        self.u_buf = np.zeros((ticks, self.num_neurons), dtype=np.float32)
        self.t_ref_buf = np.zeros((ticks, self.num_neurons), dtype=np.float32)
        self.fr_buf = np.zeros((ticks, self.num_neurons), dtype=np.float32)
        self.spikes: list[tuple[int, int]] = []

    def capture_tick(self, tick_idx: int, neurons_dict: dict[Any, Any]) -> None:
        for uid, neuron in neurons_dict.items():
            idx = self.uuid_to_idx[uid]
            self.u_buf[tick_idx, idx] = neuron.S
            self.t_ref_buf[tick_idx, idx] = neuron.t_ref
            self.fr_buf[tick_idx, idx] = neuron.F_avg
            if neuron.O > 0:
                self.spikes.append((tick_idx, idx))

    def save_sample(self, sample_idx: int, label: int) -> None:
        spike_arr = (
            np.array(self.spikes, dtype=np.int32).flatten()
            if self.spikes
            else np.zeros((0,), dtype=np.int32)
        )
        self._extend_and_store(sample_idx, label, self.u_buf, self.t_ref_buf, self.fr_buf, spike_arr)

    def save_sample_from_buffers(
        self,
        sample_idx: int,
        label: int,
        u_buf: np.ndarray,
        t_ref_buf: np.ndarray,
        fr_buf: np.ndarray,
        spike_arr: np.ndarray,
    ) -> None:
        if self.h5_file is None:
            if os.path.isfile(self.h5_path):
                raise RuntimeError(
                    "activity_dataset.h5 exists but recorder was not opened for resume; "
                    "call open_existing_for_resume() first."
                )
            ticks = u_buf.shape[0] if u_buf is not None else 100
            self._create_datasets(ticks)

        self._extend_and_store(sample_idx, label, u_buf, t_ref_buf, fr_buf, spike_arr)

    def _extend_and_store(
        self,
        sample_idx: int,
        label: int,
        u_buf: np.ndarray,
        t_ref_buf: np.ndarray,
        fr_buf: np.ndarray,
        spike_arr: np.ndarray,
    ) -> None:
        current_size = self.u_dataset.shape[0]
        if sample_idx >= current_size:
            new_size = max(sample_idx + 1, current_size + 1000)
            self.u_dataset.resize((new_size, self.u_dataset.shape[1], self.u_dataset.shape[2]))
            self.t_ref_dataset.resize((new_size, self.t_ref_dataset.shape[1], self.t_ref_dataset.shape[2]))
            self.fr_dataset.resize((new_size, self.fr_dataset.shape[1], self.fr_dataset.shape[2]))
            self.spikes_dataset.resize((new_size,))
            self.labels_dataset.resize((new_size,))

        self.u_dataset[sample_idx] = u_buf
        self.t_ref_dataset[sample_idx] = t_ref_buf
        self.fr_dataset[sample_idx] = fr_buf
        self.spikes_dataset[sample_idx] = spike_arr
        self.labels_dataset[sample_idx] = label

        self.current_sample_idx = sample_idx + 1
        prev = int(self.num_samples_dataset[0])
        self.num_samples_dataset[0] = max(prev, self.current_sample_idx)

    def flush(self) -> None:
        if self.h5_file is not None:
            self.h5_file.flush()

    def close(self) -> None:
        if self.h5_file is not None:
            actual_samples = int(self.num_samples_dataset[0]) if self.num_samples_dataset is not None else self.current_sample_idx
            if actual_samples >= 0 and self.u_dataset is not None:
                if self.u_dataset.shape[0] > actual_samples:
                    self._truncate_sample_dim(actual_samples)
            self.h5_file.close()
            self.h5_file = None

    def __del__(self) -> None:
        self.close()
