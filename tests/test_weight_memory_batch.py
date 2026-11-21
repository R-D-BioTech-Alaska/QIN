"""Batched prompt projections share packed windows without changing matvec math."""
import os
from pathlib import Path
import runpy
import struct

import numpy as np
import pytest
import torch

from qin.gguf_matrix import GGUFMatrixRows
from qin.gguf_native import GGUFWeightError
from qin.gguf_torch import decode_packed
from qin.weight_memory import WeightMemory

_fixtures = runpy.run_path(str(Path(__file__).with_name("test_weight_memory.py")))
_checkpoint, _string = _fixtures["_checkpoint"], _fixtures["_string"]


def _assert_portable_dot_bound(actual, weights, inputs):
    """Different CPU BLAS row-window sizes may select different reductions."""
    weights64 = weights.astype(np.float64)
    inputs64 = inputs.detach().cpu().numpy().astype(np.float64)
    actual64 = actual.detach().cpu().numpy().astype(np.float64)
    unit = np.finfo(np.float32).eps / 2
    rounds = 2 * weights64.shape[1] + 4
    gamma = rounds * unit / (1 - rounds * unit)
    for index, vector64 in enumerate(inputs64):
        products = weights64 * vector64[None, :]
        exact64 = products.sum(axis=1, dtype=np.float64)
        bound = gamma * np.abs(products).sum(axis=1) + unit * np.abs(exact64)
        error = np.abs(actual64[index] - exact64)
        assert np.all(error <= bound), (
            f"portable FP32 projection exceeds dot-product bound: "
            f"max error {float(error.max())}, max bound {float(bound.max())}"
        )


def _f32_checkpoint(path, matrix):
    matrix = np.asarray(matrix, dtype="<f4")
    rows, width = matrix.shape
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
    header += _string("general.architecture") + struct.pack("<I", 8) + _string("test")
    header += _string("weight") + struct.pack("<IQQIQ", 2, width, rows, 0, 0)
    header += b"\x00" * ((-len(header)) % 32)
    path.write_bytes(header + matrix.tobytes())
    return GGUFMatrixRows(path, architecture="test")


@pytest.mark.parametrize("name", ["q4", "q6", "f32", "f16"])
@pytest.mark.parametrize("batch", [1, 3, 16])
def test_batch_matches_sequential_projections_and_reads_weights_once(tmp_path, name, batch):
    reader = _checkpoint(tmp_path / "model.gguf")
    info = reader.tensor_info(name)
    inputs = torch.linspace(-0.5, 0.5, batch * info["input_width"]).reshape(batch, -1)
    weights = reader.rows(name, 0, info["output_width"])
    with WeightMemory(reader, device="cpu", host_budget_bytes=0,
                      workspace_bytes=64 << 10) as sequential:
        expected = torch.stack([sequential.projection(name, row) for row in inputs])
        sequential_reads = sequential.stats()["source_fetch_bytes"]
        _assert_portable_dot_bound(expected, weights, inputs)
    with WeightMemory(reader, device="cpu", host_budget_bytes=0,
                      workspace_bytes=64 << 10) as memory:
        actual = memory.projection_batch(name, inputs)
        _assert_portable_dot_bound(actual, weights, inputs)
        assert actual.shape == (batch, info["output_width"])
        stats = memory.stats()
        assert stats["projections"] == batch and stats["projection_batches"] == 1
        assert stats["decoded_elements"] == info["input_width"] * info["output_width"]
        assert stats["source_fetch_bytes"] == info["tensor_bytes"]
        assert sequential_reads == batch * stats["source_fetch_bytes"]
        assert stats["host_to_device_bytes"] == 0
        assert stats["host_resident_bytes"] == stats["gpu_resident_bytes"] == 0
        assert stats["peak_decode_workspace_estimate"] <= stats["workspace_budget_bytes"]
        assert stats["source_counter_is_physical_disk_io"] is False


def test_portable_batch_decodes_only_bounded_windows(tmp_path, monkeypatch):
    reader = _checkpoint(tmp_path / "model.gguf")
    decoded_sizes = []

    def observed_decode(packed, kind, **kwargs):
        result = decode_packed(packed, kind, **kwargs)
        decoded_sizes.append(result.numel())
        return result

    monkeypatch.setattr("qin.weight_memory.decode_packed", observed_decode)
    with WeightMemory(reader, device="cpu", host_budget_bytes=0,
                      workspace_bytes=8192) as memory:
        inputs = torch.ones(1, 256)
        actual = memory.projection_batch("q6", inputs)
        _assert_portable_dot_bound(actual, reader.rows("q6", 0, 12), inputs)
        assert len(decoded_sizes) > 1 and sum(decoded_sizes) == 12 * 256
        assert max(decoded_sizes) < 12 * 256
        assert memory.stats()["peak_decode_workspace_estimate"] <= 8192


def test_fused_dispatch_reuses_each_packed_window_for_all_vectors(tmp_path):
    # CPU-backed dispatch spy exercises lifetime/reuse without a CUDA context.
    class Backend:
        name = "test_existing_matvec_dispatch"
        def __init__(self):
            self.calls = []
        def matvec(self, packed, vector, kind, rows, width):
            self.calls.append((packed.data_ptr(), packed.numel(), rows))
            return decode_packed(packed, kind).reshape(rows, width) @ vector

    reader = _checkpoint(tmp_path / "model.gguf")
    inputs = torch.linspace(-0.5, 0.5, 4 * 256).reshape(4, 256)
    backend = Backend()
    with WeightMemory(reader, device="cpu", host_budget_bytes=0,
                      workspace_bytes=10 << 10) as memory:
        memory._fused_backend = backend
        actual = memory.projection_batch("q6", inputs)
        _assert_portable_dot_bound(actual, reader.rows("q6", 0, 12), inputs)
        groups = [backend.calls[i:i + 4] for i in range(0, len(backend.calls), 4)]
        assert len(groups) > 1 and all(len(group) == 4 for group in groups)
        assert all(len(set(group)) == 1 for group in groups)
        assert sum(group[0][2] for group in groups) == 12
        stats = memory.stats()
        assert stats["source_fetches"] == len(groups)
        assert stats["source_fetch_bytes"] == reader.tensor_info("q6")["tensor_bytes"]
        assert stats["projections"] == stats["fused_projections"] == 4
        assert stats["fused_rows"] == 4 * 12 and stats["decoded_elements"] == 0
        assert stats["peak_decode_workspace_estimate"] <= 10 << 10


@pytest.mark.parametrize("shape", [(), (256,), (0, 256), (17, 256), (2, 255), (2, 256, 1)])
def test_invalid_batch_shapes_are_rejected_before_weight_admission(tmp_path, shape):
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", workspace_bytes=64 << 10) as memory:
        with pytest.raises(GGUFWeightError, match="1..16 width-matched"):
            memory.projection_batch("q4", torch.zeros(shape))
        assert memory.stats()["source_fetch_bytes"] == 0
        assert memory.stats()["host_resident_bytes"] == 0


def test_batch_output_is_included_in_workspace_before_admission(tmp_path):
    reader = _f32_checkpoint(tmp_path / "model.gguf", np.ones((1200, 32)))
    with WeightMemory(reader, device="cpu", workspace_bytes=4096) as memory:
        with pytest.raises(GGUFWeightError, match="exceed decode workspace"):
            memory.projection_batch("weight", torch.ones(1, 32))
        assert memory.stats()["source_fetch_bytes"] == 0
        assert memory.stats()["host_resident_bytes"] == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_batch_input_is_rejected_before_weight_reads(tmp_path, bad):
    reader = _checkpoint(tmp_path / "model.gguf")
    inputs = torch.ones(2, 256)
    inputs[1, 17] = bad
    with WeightMemory(reader, device="cpu", workspace_bytes=32 << 10) as memory:
        with pytest.raises(GGUFWeightError, match="nonfinite.*batch activation"):
            memory.projection_batch("q4", inputs)
        assert memory.stats()["source_fetch_bytes"] == 0
        assert memory.stats()["projections"] == 0


def test_nonfinite_batch_output_is_rejected(tmp_path):
    matrix = np.ones((16, 32), dtype=np.float32)
    matrix[0, 0] = np.nan
    reader = _f32_checkpoint(tmp_path / "model.gguf", matrix)
    with WeightMemory(reader, device="cpu", workspace_bytes=8192) as memory:
        with pytest.raises(GGUFWeightError, match="nonfinite.*batch output"):
            memory.projection_batch("weight", torch.ones(2, 32))
        assert memory.stats()["projections"] == memory.stats()["projection_batches"] == 0


def test_batch_rejects_autograd_retention_and_execution_device_change(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", workspace_bytes=32 << 10) as memory:
        with pytest.raises(GGUFWeightError, match="inference activations"):
            memory.projection_batch("q4", torch.ones(2, 256, requires_grad=True))
        with pytest.raises(GGUFWeightError, match="switch execution devices"):
            memory.projection_batch("q4", torch.ones(2, 256), device="cuda:0")
        assert memory.stats()["source_fetch_bytes"] == 0


def test_batch_reuses_immutable_host_cache_and_rejects_changed_or_closed_source(tmp_path):
    path = tmp_path / "model.gguf"
    reader = _checkpoint(path)
    inputs = torch.ones(3, 256)
    memory = WeightMemory(reader, device="cpu", host_budget_bytes=1 << 20,
                          workspace_bytes=32 << 10)
    try:
        first = memory.projection_batch("q6", inputs)
        expected = first.clone()
        fetched = memory.stats()["source_fetch_bytes"]
        first.zero_()
        torch.testing.assert_close(memory.projection_batch("q6", inputs), expected, rtol=0, atol=0)
        assert memory.stats()["source_fetch_bytes"] == fetched
        assert memory.stats()["host_resident_bytes"] == reader.tensor_info("q6")["tensor_bytes"]
        stamp = path.stat()
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))
        with pytest.raises(GGUFWeightError, match="identity changed"):
            memory.projection_batch("q6", inputs)
        assert memory.stats()["source_fetch_bytes"] == fetched
    finally:
        memory.close()
    with pytest.raises(GGUFWeightError, match="closed"):
        memory.projection_batch("q6", inputs)


@pytest.mark.parametrize("free", [None, 4095])
def test_batch_checks_physical_workspace_before_any_cuda_activation_copy(tmp_path, monkeypatch, free):
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", workspace_bytes=4096,
                      reserve_free_bytes=0) as memory:
        # All tensors/storage stay on CPU. An unavailable/low global bound
        # must fail before the first conversion onto this simulated device.
        memory.device = torch.device("cuda:0")
        memory._physical_free_bound = free
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1 << 30, 2 << 30))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
        with pytest.raises(GGUFWeightError, match="global GPU memory|insufficient free CUDA"):
            memory.projection_batch("q4", torch.ones(1, 256))
        assert memory.stats()["source_fetch_bytes"] == memory.stats()["host_to_device_bytes"] == 0


@pytest.mark.parametrize("tier", ["pinned", "gpu"])
@pytest.mark.parametrize("name", ["q4", "q6"])
def test_cuda_batch_is_bit_exact_and_counts_only_actual_weight_transfers(tmp_path, tier, name):
    if os.environ.get("QIN_TEST_FUSED_CUDA") != "1":
        pytest.skip("requires explicit QIN_TEST_FUSED_CUDA=1 after the shared GPU is idle")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cuda", host_budget_bytes=1 << 20,
                      gpu_budget_bytes=0 if tier == "pinned" else 1 << 20,
                      pinned_host_budget_bytes=1 << 20, workspace_bytes=64 << 10,
                      reserve_free_bytes=0) as memory:
        if memory._fused_backend is None:
            pytest.skip("existing fused backend unavailable")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # Exercise the original backend's bounded contiguous-vector copy.
            inputs = torch.linspace(-0.5, 0.5, 3 * 256, device="cuda").reshape(256, 3).T
            memory.projection(name, inputs[0])  # Populate the existing tier once.
            before = memory.stats()
            expected = torch.stack([memory.projection(name, row) for row in inputs])
            after_sequential = memory.stats()
            actual = memory.projection_batch(name, inputs)
            after_batch = memory.stats()
        stream.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert after_batch["source_fetch_bytes"] == before["source_fetch_bytes"]
        tensor_bytes = reader.tensor_info(name)["tensor_bytes"]
        per_projection = tensor_bytes if tier == "pinned" else 0
        assert after_sequential["host_to_device_bytes"] - before["host_to_device_bytes"] == 3 * per_projection
        assert after_batch["host_to_device_bytes"] - after_sequential["host_to_device_bytes"] == per_projection
        assert after_batch["projections"] - after_sequential["projections"] == 3
        assert after_batch["projection_batches"] == 1
        assert after_batch["pinned_host_resident_bytes"] == (tensor_bytes if tier == "pinned" else 0)
        assert after_batch["gpu_resident_bytes"] == (tensor_bytes if tier == "gpu" else 0)
        for key in ("host", "gpu", "pinned_host"):
            assert after_batch[key + "_resident_bytes"] <= after_batch[key + "_budget_bytes"]
        assert after_batch["peak_decode_workspace_estimate"] <= after_batch["workspace_budget_bytes"]
