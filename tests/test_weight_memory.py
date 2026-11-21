"""Behavioral tests for source binding, tier budgets, and real GGUF math."""
import math
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from qin.gguf_matrix import GGUFMatrixRows
from qin.gguf_native import GGUFWeightError, Q4_K, Q6_K
from qin.weight_memory import WeightMemory


def _string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _packed(kind, blocks, rng):
    stride = 144 if kind == Q4_K else 210
    values = rng.integers(0, 256, (blocks, stride), dtype=np.uint8)
    scales = rng.uniform(-0.03, 0.03, blocks).astype("<f2").view(np.uint8).reshape(blocks, 2)
    if kind == Q4_K:
        values[:, :2] = scales
        values[:, 2:4] = rng.uniform(0, 0.02, blocks).astype("<f2").view(np.uint8).reshape(blocks, 2)
    else:
        values[:, 208:210] = scales
    return values.tobytes()


def _checkpoint(path, seed=19):
    rng = np.random.default_rng(seed)
    tensors = [
        ("q4", (256, 12), Q4_K, _packed(Q4_K, 12, rng)),
        ("q6", (256, 12), Q6_K, _packed(Q6_K, 12, rng)),
        ("f32", (32, 8), 0, rng.normal(size=(8, 32)).astype("<f4").tobytes()),
        ("f16", (32, 8), 1, rng.normal(size=(8, 32)).astype("<f2").tobytes()),
        ("norm", (8,), 0, np.arange(1, 9, dtype="<f4").tobytes()),
        ("conv", (4, 16), 0, np.arange(64, dtype="<f4").tobytes()),
    ]
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 1)
    header += _string("general.architecture") + struct.pack("<I", 8) + _string("test")
    payload = bytearray()
    for name, dims, kind, data in tensors:
        offset = (len(payload) + 31) // 32 * 32
        payload.extend(b"\x00" * (offset - len(payload)))
        header += _string(name) + struct.pack("<I", len(dims))
        header += b"".join(struct.pack("<Q", size) for size in dims)
        header += struct.pack("<IQ", kind, offset)
        payload.extend(data)
    header += b"\x00" * ((-len(header)) % 32)
    path.write_bytes(header + payload)
    return GGUFMatrixRows(path, architecture="test")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_projection_uses_original_weights_and_reuses_memory(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device=device, host_budget_bytes=1 << 20,
                      gpu_budget_bytes=1 << 20, workspace_bytes=32 << 10,
                      reserve_free_bytes=0) as memory:
        for name in ("q4", "q6", "f32", "f16"):
            info = reader.tensor_info(name)
            x = torch.linspace(-0.5, 0.5, info["input_width"], device=device)
            rows = reader.rows(name, 0, info["output_width"])
            expected = torch.from_numpy(rows).to(device) @ x
            first = memory.projection(name, x, block_rows=3)
            count = memory.stats()["source_fetch_bytes"]
            second = memory.projection(name, x, block_rows=3)
            assert memory.stats()["source_fetch_bytes"] == count
            fused = (device == "cuda" and name in ("q4", "q6")
                     and memory.stats()["fused_projections"])
            # BLAS selects different FP32 reductions for a whole matrix and
            # a bounded row window, including on CPU. Neither rounded output
            # is an oracle. Use independently decoded weights and a float64
            # dot product for both. Fused CUDA has a known tree; the portable
            # path uses the conservative multiply/add dot-product bound.
            weights64 = rows.astype(np.float64)
            vector64 = x.detach().cpu().numpy().astype(np.float64)
            products = weights64 * vector64[None, :]
            exact64 = products.sum(axis=1, dtype=np.float64)
            unit = np.finfo(np.float32).eps / 2
            rounds = ((4 + math.ceil(info["input_width"] / 256)
                       + math.ceil(math.log2(min(256, info["input_width"]))))
                      if fused else 2 * info["input_width"] + 4)
            gamma = rounds * unit / (1 - rounds * unit)
            error_bound = gamma * np.abs(products).sum(axis=1) + unit * np.abs(exact64)
            actual64 = first.detach().cpu().numpy().astype(np.float64)
            error = np.abs(actual64 - exact64)
            assert np.all(error <= error_bound), (
                f"{name} {device} FP32 forward error exceeds bound: "
                f"max error {float(error.max())}, "
                f"max bound {float(error_bound.max())}"
            )
            portable_rounds = 2 * info["input_width"] + 4
            portable_gamma = portable_rounds * unit / (1 - portable_rounds * unit)
            reference_bound = portable_gamma * np.abs(products).sum(axis=1) + unit * np.abs(exact64)
            reference_error = np.abs(expected.detach().cpu().numpy().astype(np.float64) - exact64)
            assert np.all(reference_error <= reference_bound), f"{name} full-matrix FP32 oracle control failed"
            torch.testing.assert_close(second, first, rtol=0, atol=0)
        stats = memory.stats()
        assert stats["host_resident_bytes"] <= stats["host_budget_bytes"]
        assert stats["gpu_resident_bytes"] <= stats["gpu_budget_bytes"]
        assert stats["peak_decode_workspace_estimate"] <= stats["workspace_budget_bytes"]
        assert stats["source_counter_is_physical_disk_io"] is False
        if device == "cuda":
            assert stats["gpu_hits"] >= 4
        else:
            assert stats["host_hits"] >= 4


def test_undersized_cache_does_not_pollute_admitted_hot_set(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    q4_bytes = reader.tensor_info("q4")["tensor_bytes"]
    with WeightMemory(reader, device="cpu", host_budget_bytes=q4_bytes,
                      gpu_budget_bytes=0, workspace_bytes=32 << 10) as memory:
        x = torch.ones(256)
        memory.projection("q4", x)
        memory.projection("q6", x)
        before = memory.stats()["source_fetch_bytes"]
        memory.projection("q4", x)
        assert memory.stats()["source_fetch_bytes"] == before
        assert memory.stats()["host_resident_bytes"] == q4_bytes
        assert memory.stats()["host_admission_rejections"] == 1


def test_zero_cache_budget_streams_with_bounded_windows(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", host_budget_bytes=0,
                      gpu_budget_bytes=0, workspace_bytes=8192) as memory:
        x = torch.arange(256, dtype=torch.float32) / 256
        expected = torch.from_numpy(reader.rows("q6", 0, 12)) @ x
        actual = memory.projection("q6", x)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
        stats = memory.stats()
        assert stats["source_fetches"] == 6
        assert stats["host_resident_bytes"] == stats["gpu_resident_bytes"] == 0
        assert stats["peak_decode_workspace_estimate"] <= 8192


def test_low_available_host_ram_declines_full_cache_and_streams(tmp_path, monkeypatch):
    reader = _checkpoint(tmp_path / "model.gguf")
    monkeypatch.setattr("qin.weight_memory._host_available_bytes", lambda: 0)
    with WeightMemory(reader, device="cpu", host_budget_bytes=1 << 20,
                      workspace_bytes=8192, reserve_host_free_bytes=4096) as memory:
        x = torch.arange(256, dtype=torch.float32) / 256
        expected = torch.from_numpy(reader.rows("q4", 0, 12)) @ x
        actual = memory.projection("q4", x)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
        assert memory.stats()["host_resident_bytes"] == 0
        assert memory.stats()["host_low_memory_rejections"] == 1
        assert memory.stats()["source_fetches"] == 6


def test_sparse_embedding_and_small_parameters_keep_layout_and_values(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", host_budget_bytes=1 << 20,
                      gpu_budget_bytes=0, workspace_bytes=32 << 10) as memory:
        expected_row = reader.rows("q4", 5, 1)[0]
        np.testing.assert_array_equal(memory.row("q4", 5).numpy(), expected_row)
        assert memory.stats()["host_resident_bytes"] == 0
        torch.testing.assert_close(memory.tensor("norm"), torch.arange(1, 9).float())
        conv = memory.tensor("conv")
        torch.testing.assert_close(conv, torch.arange(64).float().reshape(16, 4))
        conv.fill_(0)  # caller mutation must not corrupt cached original bytes
        assert memory.tensor("conv")[0, 1].item() == 1


def test_source_identity_change_is_rejected_before_cache_reuse(tmp_path):
    path = tmp_path / "model.gguf"
    reader = _checkpoint(path)
    with WeightMemory(reader, device="cpu", host_budget_bytes=1 << 20,
                      gpu_budget_bytes=0, workspace_bytes=32 << 10) as memory:
        memory.projection("q4", torch.ones(256))
        stamp = path.stat()
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))
        with pytest.raises(GGUFWeightError, match="identity changed"):
            memory.projection("q4", torch.ones(256))


def test_equal_named_tensors_from_different_checkpoints_do_not_share_cache(tmp_path):
    a = _checkpoint(tmp_path / "a.gguf", seed=1)
    b = _checkpoint(tmp_path / "b.gguf", seed=2)
    with WeightMemory(a, device="cpu", host_budget_bytes=1 << 20,
                      workspace_bytes=32 << 10) as left, WeightMemory(
                          b, device="cpu", host_budget_bytes=1 << 20,
                          workspace_bytes=32 << 10) as right:
        x = torch.ones(256)
        assert not torch.equal(left.projection("q4", x), right.projection("q4", x))
        assert left.stats()["checkpoint_path"] != right.stats()["checkpoint_path"]


def test_invalid_requests_and_closed_session_fail_explicitly(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    with pytest.raises(GGUFWeightError):
        WeightMemory(reader, device="cpu", host_budget_bytes=-1)
    memory = WeightMemory(reader, device="cpu", workspace_bytes=4096)
    with pytest.raises(GGUFWeightError):
        memory.projection("q4", torch.ones(255))
    with pytest.raises(GGUFWeightError):
        memory.row("q4", 12)
    with pytest.raises(GGUFWeightError):
        memory.tensor("q4")
    with pytest.raises(GGUFWeightError):
        memory.projection("q4", torch.ones(256), block_rows=0)
    memory.close()
    memory.close()
    assert memory.stats()["closed"]
    with pytest.raises(GGUFWeightError, match="closed"):
        memory.projection("q4", torch.ones(256))


@pytest.mark.parametrize("variant", ["legacy", "streamlined"])
def test_cpu_reports_requested_variant_without_claiming_active_cuda_kernel(tmp_path, variant):
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", kernel_variant=variant) as memory:
        stats = memory.stats()
        assert stats["kernel_variant_requested"] == variant
        assert stats["kernel_variant_active"] is None
        assert stats["kernel_backend"] == "torch_dequant_matvec"
        assert stats["host_transfer_mode"] == "blocking"
        assert stats["packed_staging_capacity_bytes"] == 0
        assert stats["source_fetch_bytes"] == 0


@pytest.mark.parametrize("variant", [None, False, 1, "", "unrecognized"])
def test_invalid_kernel_variant_is_rejected_before_checkpoint_access(variant):
    with pytest.raises(GGUFWeightError, match="kernel variant"):
        WeightMemory(object(), device="cpu", kernel_variant=variant)


@pytest.mark.parametrize("variant", ["legacy", "streamlined"])
@pytest.mark.parametrize("backend_status", ["native", "unavailable", "torch"])
def test_provider_selects_requested_backend_and_reports_fallback_honestly(tmp_path, monkeypatch,
                                                                       variant, backend_status):
    # Test constructor selection with real GGUF indexing and a simulated CUDA
    # environment only. No tensor allocation, driver query or kernel runs.
    from qin import gguf_cuda, weight_memory
    reader = _checkpoint(tmp_path / "model.gguf")
    selections = []
    closed = []
    def backend(device, *, kernel_variant):
        selections.append((str(device), kernel_variant))
        if backend_status == "unavailable":
            raise gguf_cuda.CUDABackendUnavailable("synthetic compiler unavailable")
        return SimpleNamespace(name="synthetic_"+kernel_variant, kernel_variant=kernel_variant)
    monitor = SimpleNamespace(read=lambda: {"free_bytes": 8 << 30},
                              close=lambda: closed.append(True))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gguf_cuda, "get_fused_backend", backend)
    monkeypatch.setattr(weight_memory, "_physical_device_monitor", lambda device: monitor)
    monkeypatch.setattr(WeightMemory, "_cuda_available_bytes", lambda self: 8 << 30)
    with WeightMemory(reader, device="cuda:0", kernel_variant=variant,
            kernel_backend="torch" if backend_status == "torch" else "auto") as memory:
        stats = memory.stats()
        assert stats["kernel_variant_requested"] == variant
        assert stats["kernel_variant_active"] == (variant if backend_status == "native" else None)
        assert selections == ([] if backend_status == "torch" else [("cuda:0", variant)])
        if backend_status == "native":
            assert stats["kernel_backend"] == "synthetic_"+variant
        else:
            assert stats["kernel_backend"] == "torch_dequant_matvec"
        if backend_status == "unavailable":
            assert stats["backend_note"] == "synthetic compiler unavailable"
        assert stats["source_fetch_bytes"] == stats["host_to_device_bytes"] == 0
    assert closed == [True]
