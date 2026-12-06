"""Tests for Rust `.pact` activity recording, `.pdat` archives, feature extraction & scaling."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neuron import _rust_bridge
from neuron.network_config import NetworkConfig
from snn_classification_realtime.activity_dataset_builder.datasets import (
    CompactActivityRecorder,
    HDF5TensorRecorder,
    LazyActivityDataset,
)
from snn_classification_realtime.activity_preparer.hdf5_features import extract_all_from_hdf5
from snn_classification_realtime.activity_preparer.scaler import FeatureScaler
from snn_classification_realtime.snn_trainer.dataset import load_tensor_file
from convert_activity_dataset import convert_h5_to_pact


def _make_mock_network(n_neurons=12):
    neurons = {}
    for i in range(n_neurons):
        neurons[100 + i] = SimpleNamespace(metadata={"layer": 0 if i < 6 else 1})
    return SimpleNamespace(neurons=neurons)


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
def test_pact_lossless_roundtrip_and_resume():
    rng = np.random.default_rng(7)
    net = _make_mock_network(12)
    T, N = 20, 12

    samples_u = [rng.normal(size=(T, N)).astype(np.float32) for _ in range(5)]
    # Make some columns constant to exercise constant-neuron elimination
    for u in samples_u:
        u[:, 2] = 0.0
        u[:, 7] = -3.25
    samples_tr = [np.full((T, N), 40.0, dtype=np.float32) for _ in range(5)]
    for tr in samples_tr:
        tr[:, 3] = np.linspace(20.0, 40.0, T, dtype=np.float32)
    samples_fr = [rng.uniform(0.0, 0.05, size=(T, N)).astype(np.float32) for _ in range(5)]
    samples_sp = [
        np.array([[1, 0], [4, 5], [15, 11]], dtype=np.int32),
        np.zeros((0, 2), dtype=np.int32),
        np.array([[0, 1], [19, 9]], dtype=np.int32),
        np.array([[5, 4]], dtype=np.int32),
        np.array([[2, 2], [2, 8], [18, 0]], dtype=np.int32),
    ]

    identity = {
        "shuffle_seed": 42,
        "ticks_per_image": T,
        "images_per_label": 5,
        "dataset_name": "mnist",
        "num_classes": 2,
        "network_path": "/tmp/net.json",
        "cifar10_color_normalization_factor": 0.5,
        "signal_gain": 1.0,
        "ablation": "none",
        "tick_ms": 0,
        "use_multiprocessing": True,
        "fresh_run_per_label": True,
        "fresh_run_per_image": True,
        "export_network_states": False,
        "start_web_server": False,
        "dataset_base": "test",
    }

    with tempfile.TemporaryDirectory() as tmp:
        rec = CompactActivityRecorder(tmp, net, ablation_name="none", build_meta=identity)
        # Exercise out-of-order buffering too
        rec.save_sample_from_buffers(1, 1, samples_u[1], samples_tr[1], samples_fr[1], samples_sp[1].ravel())
        rec.save_sample_from_buffers(0, 0, samples_u[0], samples_tr[0], samples_fr[0], samples_sp[0].ravel())
        rec.save_sample_from_buffers(2, 2, samples_u[2], samples_tr[2], samples_fr[2], samples_sp[2].ravel())
        rec.save_sample_from_buffers(3, 3, samples_u[3], samples_tr[3], samples_fr[3], samples_sp[3].ravel())
        rec.close()

        # Resume and truncate back to 2, then append 2..4
        rec2 = CompactActivityRecorder(tmp, net, ablation_name="none")
        rec2.open_existing_for_resume(truncate_to=2, run_identity=identity)
        for i in range(2, 5):
            rec2.save_sample_from_buffers(
                i, i, samples_u[i], samples_tr[i], samples_fr[i], samples_sp[i].ravel()
            )
        rec2.close()

        ds = LazyActivityDataset(tmp)
        try:
            assert ds.is_pact is True
            assert len(ds) == 5
            assert ds.layer_structure == [6, 6]
            for i in range(5):
                item = ds[i]
                assert item["label"] == i
                np.testing.assert_array_equal(item["u"].numpy(), samples_u[i])
                np.testing.assert_array_equal(item["t_ref"].numpy(), samples_tr[i])
                np.testing.assert_array_equal(item["fr"].numpy(), samples_fr[i])
                np.testing.assert_array_equal(item["spikes"].numpy(), samples_sp[i])
        finally:
            ds.close()


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
def test_pact_feature_extraction_and_scaler_parity():
    rng = np.random.default_rng(11)
    net = _make_mock_network(8)
    T, N = 15, 8
    us = [rng.normal(size=(T, N)).astype(np.float32) for _ in range(6)]
    trs = [rng.uniform(20.0, 80.0, size=(T, N)).astype(np.float32) for _ in range(6)]
    frs = [rng.uniform(0.0, 0.1, size=(T, N)).astype(np.float32) for _ in range(6)]
    sps = [np.array([[1, 2], [10, 7]], dtype=np.int32) for _ in range(6)]

    with tempfile.TemporaryDirectory() as tmp:
        d_pact = Path(tmp) / "pact"
        d_h5 = Path(tmp) / "h5"
        r_p = CompactActivityRecorder(str(d_pact), net)
        r_h = HDF5TensorRecorder(str(d_h5), net)
        for i in range(6):
            r_p.save_sample_from_buffers(i, i % 3, us[i], trs[i], frs[i], sps[i].ravel())
            r_h.save_sample_from_buffers(i, i % 3, us[i], trs[i], frs[i], sps[i].ravel())
        r_p.close()
        r_h.close()

        ds_p = LazyActivityDataset(str(d_pact))
        ds_h = LazyActivityDataset(str(d_h5))
        try:
            for fts in (["firings"], ["avg_S"], ["firings", "avg_S", "avg_t_ref"]):
                dp, lp = extract_all_from_hdf5(ds_p, fts, max_samples=5, max_ticks=10)
                dh, lh = extract_all_from_hdf5(ds_h, fts, max_samples=5, max_ticks=10)
                assert lp == lh
                for a, b in zip(dp, dh):
                    assert torch.equal(a, b)
        finally:
            ds_p.close()
            ds_h.close()

        # Verify FeatureScaler Rust vs Python parity
        data, _ = extract_all_from_hdf5(LazyActivityDataset(str(d_pact)), ["firings", "avg_S", "avg_t_ref"])
        train_raw, test_raw = data[:4], data[4:]
        for method in ("standard", "minmax", "maxabs"):
            sc_py = FeatureScaler(method, eps=1e-8)
            sc_py.fit(train_raw)
            py_tr = [sc_py.transform(x) for x in train_raw]
            py_te = [sc_py.transform(x) for x in test_raw]

            sc_rs = FeatureScaler(method, eps=1e-8)
            rs_tr, rs_te = sc_rs.fit_transform_pair(train_raw, test_raw)

            for a, b in zip(py_tr, rs_tr):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
            for a, b in zip(py_te, rs_te):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

        # Verify .pdat save & load_tensor_file round-trip
        rust_mod = _rust_bridge.get_rust_module()
        shapes = [(int(t.shape[0]), int(t.shape[1])) for t in train_raw]
        flat = torch.cat(train_raw, dim=0).contiguous()
        pdat_file = Path(tmp) / "train_data.pdat"
        rust_mod.save_pdat_f32_list(str(pdat_file), flat.numpy().tobytes(), shapes)
        loaded_list = load_tensor_file(str(Path(tmp) / "train_data.pt"))
        for orig, loaded in zip(train_raw, loaded_list):
            assert torch.equal(orig, loaded)

        lbl_tensor = torch.tensor([0, 1, 2, 0], dtype=torch.int64)
        rust_mod.save_pdat_i64(str(Path(tmp) / "train_labels.pdat"), lbl_tensor.numpy().tobytes())
        loaded_lbl = load_tensor_file(str(Path(tmp) / "train_labels.pt"))
        assert torch.equal(lbl_tensor, loaded_lbl)

        # Verify h5 -> pact conversion
        convert_h5_to_pact(str(d_h5))
        assert (d_h5 / "activity_dataset.pact").exists()
        ds_conv = LazyActivityDataset(str(d_h5))
        try:
            assert ds_conv.is_pact
            np.testing.assert_array_equal(ds_conv[0]["u"].numpy(), us[0])
        finally:
            ds_conv.close()


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
def test_simulate_batch_to_pact_parity():
    net_path = Path(__file__).resolve().parents[1] / "networks" / "mnist_6L_144N_full_conn.json"
    if not net_path.exists():
        pytest.skip("mnist_6L_144N_full_conn.json not found")

    net = NetworkConfig.load_network_config(net_path)
    drive_keys = list(net.network.external_inputs.keys())
    T = 15
    S = 3

    rust_mod = _rust_bridge.get_rust_module()
    eng = rust_mod.RustNetworkEngine.from_json(str(net_path), None)

    samples_nids = [[int(k[0]) for k in drive_keys] for _ in range(S)]
    samples_sids = [[int(k[1]) for k in drive_keys] for _ in range(S)]
    samples_infos = [[0.5 + 0.15 * s for _ in drive_keys] for s in range(S)]

    with tempfile.TemporaryDirectory() as tmp:
        rec = CompactActivityRecorder(tmp, net.network)
        rec._ensure_writer(T)
        eng.simulate_batch_to_pact(
            list(range(S)),
            [0, 1, 2],
            samples_nids,
            samples_sids,
            samples_infos,
            T,
            rec.writer,
        )
        rec.close()

        ds = LazyActivityDataset(tmp)
        try:
            for s in range(S):
                sigs = [(nid, sid, 0.5 + 0.15 * s) for nid, sid in drive_keys]
                py_net = NetworkConfig.load_network_config(net_path)
                u_py, tr_py, fr_py, sp_py = py_net.run_ticks_record(T, sigs)
                item = ds[s]
                np.testing.assert_allclose(item["u"].numpy(), u_py, atol=1e-6)
                np.testing.assert_allclose(item["t_ref"].numpy(), tr_py, atol=1e-6)
                np.testing.assert_allclose(item["fr"].numpy(), fr_py, atol=1e-6)
                sp_exp = sp_py.reshape(-1, 2) if len(sp_py) else np.zeros((0, 2), dtype=np.int32)
                np.testing.assert_array_equal(item["spikes"].numpy(), sp_exp)
        finally:
            ds.close()
