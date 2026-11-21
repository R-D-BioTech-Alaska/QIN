"""One-launch packed batches preserve the original row reduction and budgets.

CUDA cases require QIN_TEST_FUSED_CUDA=1; CPU contract tests never load a driver.
"""
from contextlib import nullcontext
import ctypes
import hashlib
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from qin import gguf_cuda
from qin.gguf_native import GGUFWeightError
from qin.gguf_torch import decode_packed
from qin.weight_memory import WeightMemory

_fixtures = runpy.run_path(str(Path(__file__).with_name("test_weight_memory.py")))
_checkpoint = _fixtures["_checkpoint"]
_packed = runpy.run_path(str(Path(__file__).with_name("test_gguf_cuda.py")))["_packed"]


def test_original_cuda_reduction_and_single_entry_points_are_unchanged():
    original = gguf_cuda.CUDA_SOURCE.split("// Bounded multi-vector entry points.", 1)[0]
    assert hashlib.sha256(original.encode()).hexdigest() == (
        "f7b2650b5121e90a866039ed45a788733d91c770191801be29b4da994782ab70")
    assert gguf_cuda._SOURCE_SHA256 == hashlib.sha256(gguf_cuda.CUDA_SOURCE.encode()).hexdigest()
    assert gguf_cuda._SOURCE_SHA256 != hashlib.sha256(original.encode()).hexdigest()


@pytest.mark.parametrize("batch,width", [(0, 256), (17, 256), (2, 255)])
def test_invalid_batch_dimensions_fail_before_loading_backend(monkeypatch, batch, width):
    monkeypatch.setattr(gguf_cuda, "get_fused_backend", lambda *a: pytest.fail("backend must not load"))
    with pytest.raises(ValueError, match="1..16|aligned"):
        gguf_cuda.fused_matvec_batch(torch.zeros(144, dtype=torch.uint8),
                                    torch.zeros(batch, width), width, 1, 12)


def test_batch_layout_keeps_dtype_device_and_inference_guards():
    packed = torch.zeros(144, dtype=torch.uint8)
    inputs = torch.zeros(3, 256)
    with pytest.raises(ValueError, match="FP32"):
        gguf_cuda._validate_batch_layout(packed, inputs.double(), 12, 1, 256)
    with pytest.raises(ValueError, match="FP32"):
        gguf_cuda._validate_batch_layout(packed, inputs[0], 12, 1, 256)
    with pytest.raises(ValueError, match="inference-only"):
        gguf_cuda._validate_batch_layout(packed, inputs.requires_grad_(), 12, 1, 256)
    inputs = inputs.detach()
    with pytest.raises(ValueError, match="strided"):
        gguf_cuda._validate_batch_layout(packed, inputs.to_sparse(), 12, 1, 256)
    with pytest.raises(ValueError, match="byte count"):
        gguf_cuda._validate_batch_layout(packed[:-1], inputs, 12, 1, 256)
    with pytest.raises(ValueError, match="share one CUDA"):
        gguf_cuda._validate_batch_layout(packed, inputs, 12, 1, 256)


@pytest.mark.parametrize("wrong_context", [False, True])
def test_batch_driver_launch_contract_without_cuda(monkeypatch, wrong_context):
    device = torch.device("cuda:0")
    stream = SimpleNamespace(cuda_stream=777)
    recorded, launches = [], []

    class Tensor:
        def __init__(self, pointer, shape):
            self.pointer, self.shape, self.device = pointer, shape, device
        def contiguous(self):
            recorded.append(("contiguous", self.pointer))
            return contiguous
        def data_ptr(self):
            return self.pointer
        def record_stream(self, used):
            assert used is stream
            recorded.append(("stream", self.pointer))

    class Driver:
        def context(self, pointer):
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0] = 124 if wrong_context else 123
            return 0
        def check(self, status, operation):
            assert status == 0, operation
        def launch(self, function, gx, gy, gz, bx, by, bz, shared, used_stream, parameters, extra):
            arguments = [ctypes.cast(parameters[i], ctypes.POINTER(ctypes.c_void_p)).contents.value
                         for i in range(3)]
            arguments += [ctypes.cast(parameters[i], ctypes.POINTER(ctypes.c_int)).contents.value
                          for i in range(3, 6)]
            launches.append((function, (gx, gy, gz), (bx, by, bz), shared, used_stream.value, arguments))
            assert extra is None
            return 0

    packed, inputs = Tensor(101, (3150,)), Tensor(202, (3, 768))
    contiguous, output = Tensor(203, (3, 768)), Tensor(303, (3, 5))
    backend = object.__new__(gguf_cuda._NVRTCBackend)
    backend.device, backend.driver, backend.context = device, Driver(), ctypes.c_void_p(123)
    backend.batch_functions = {14: 456}
    monkeypatch.setattr(gguf_cuda, "_validate_batch_layout", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: stream)

    def allocate(shape, **kwargs):
        assert shape == (3, 5) and kwargs == dict(dtype=torch.float32, device=device)
        return output

    monkeypatch.setattr(torch, "empty", allocate)
    if wrong_context:
        with pytest.raises(gguf_cuda.CUDAKernelError, match="context differs"):
            backend.matvec_batch(packed, inputs, 14, 5, 768)
        assert launches == []
    else:
        assert backend.matvec_batch(packed, inputs, 14, 5, 768) is output
        assert launches == [(456, (5, 3, 1), (256, 1, 1), 0, 777, [101, 203, 303, 768, 5, 3])]
        assert recorded == [("contiguous", 202), ("stream", 101), ("stream", 203), ("stream", 303)]


class _CPUBackend:
    name = "test_cpu_dispatch"
    def __init__(self):
        self.single_calls, self.batch_calls = [], []
    def matvec(self, packed, vector, kind, rows, width):
        self.single_calls.append(rows)
        return decode_packed(packed, kind).reshape(rows, width) @ vector
    def matvec_batch(self, packed, inputs, kind, rows, width):
        assert inputs.is_contiguous()
        self.batch_calls.append((rows, inputs.data_ptr()))
        matrix = decode_packed(packed, kind).reshape(rows, width)
        return torch.stack([matrix @ vector for vector in inputs])


def test_provider_selects_one_batch_call_per_bounded_window(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    backend = _CPUBackend()
    inputs = torch.linspace(-0.5, 0.5, 3 * 256).reshape(256, 3).T
    with WeightMemory(reader, device="cpu", host_budget_bytes=0,
                      workspace_bytes=10 * 1024 + 256) as memory:
        memory._fused_backend = backend
        result = memory.projection_batch("q6", inputs)
        assert result.shape == (3, 12)
        counts = [rows for rows, _ in backend.batch_calls]
        assert len(counts) > 1 and sum(counts) == 12 and counts[-1] < counts[0]
        assert len({pointer for _, pointer in backend.batch_calls}) == 1
        assert backend.single_calls == []
        stats = memory.stats()
        assert stats["fused_batch_windows"] == len(counts)
        assert stats["projections"] == stats["fused_projections"] == 3
        assert stats["fused_rows"] == 36
        assert stats["source_fetches"] == len(counts)
        assert stats["source_fetch_bytes"] == reader.tensor_info("q6")["tensor_bytes"]
        assert stats["peak_decode_workspace_estimate"] <= stats["workspace_budget_bytes"]


@pytest.mark.parametrize("capability", ["absent", "not_callable"])
def test_provider_keeps_original_row_loop_for_legacy_backend(tmp_path, capability):
    class Legacy:
        name = "test_legacy"
        matvec = _CPUBackend.matvec
        def __init__(self): self.single_calls = []
    backend = Legacy()
    if capability == "not_callable": backend.matvec_batch = None
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", host_budget_bytes=0,
                      workspace_bytes=10 << 10) as memory:
        memory._fused_backend = backend
        output = memory.projection_batch("q6", torch.ones(4, 256))
        assert output.shape == (4, 12)
        assert len(backend.single_calls) > 4 and sum(backend.single_calls) == 4 * 12
        assert memory.stats()["fused_batch_windows"] == 0
        assert memory.stats()["source_fetch_bytes"] == reader.tensor_info("q6")["tensor_bytes"]


def test_provider_reserves_full_batch_contiguous_copy_before_admission(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", host_budget_bytes=0,
                      workspace_bytes=10 << 10) as memory:
        memory._fused_backend = _CPUBackend()
        # This size supports the tested legacy four-vector path, but cannot
        # also hold the complete contiguous batch copy for one batch launch.
        with pytest.raises(GGUFWeightError, match="exceed decode workspace"):
            memory.projection_batch("q6", torch.ones(4, 256))
        assert memory.stats()["source_fetch_bytes"] == 0


def test_callable_batch_failure_is_not_hidden_by_fallback(tmp_path):
    class Failed(_CPUBackend):
        def matvec_batch(self, *args):
            raise gguf_cuda.CUDAKernelError("controlled batch launch failure")
    backend = Failed()
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", host_budget_bytes=0,
                      workspace_bytes=64 << 10) as memory:
        memory._fused_backend = backend
        with pytest.raises(gguf_cuda.CUDAKernelError, match="controlled batch launch failure"):
            memory.projection_batch("q4", torch.ones(3, 256))
        assert backend.single_calls == []
        assert memory.stats()["fused_batch_windows"] == memory.stats()["projections"] == 0


def _gpu_backend():
    if os.environ.get("QIN_TEST_FUSED_CUDA") != "1":
        pytest.skip("requires explicit QIN_TEST_FUSED_CUDA=1 after the shared GPU is idle")
    if not torch.cuda.is_available(): pytest.skip("CUDA unavailable")
    try:
        return gguf_cuda.get_fused_backend("cuda")
    except gguf_cuda.CUDABackendUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize("kind", [12, 14])
@pytest.mark.parametrize("batch", [1, 3, 16])
@pytest.mark.parametrize("rows,width", [(1, 256), (3, 768), (7, 5120), (5, 17408)])
def test_cuda_batch_matches_single_vector_bits(kind, batch, rows, width):
    backend = _gpu_backend()
    packed = torch.from_numpy(_packed(kind, rows, width)).to("cuda")
    inputs = torch.from_numpy((np.random.default_rng(101 + width).normal(size=(batch, width))
                              / np.sqrt(width)).astype(np.float32)).to("cuda")
    original_packed, original_inputs = packed.clone(), inputs.clone()
    expected = torch.stack([backend.matvec(packed, vector, kind, rows, width) for vector in inputs])
    actual = backend.matvec_batch(packed, inputs, kind, rows, width)
    assert actual.shape == (batch, rows) and actual.dtype == torch.float32
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
    after = backend.matvec(packed, inputs[0], kind, rows, width)
    torch.testing.assert_close(after.view(torch.int32), expected[0].view(torch.int32), rtol=0, atol=0)
    assert torch.equal(packed, original_packed) and torch.equal(inputs, original_inputs)


@pytest.mark.parametrize("kind", [12, 14])
def test_cuda_batch_noncontiguous_input_and_nondefault_stream(kind):
    backend = _gpu_backend()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        packed = torch.from_numpy(_packed(kind, 5, 768)).to("cuda")
        inputs = torch.linspace(-0.5, 0.5, 3 * 768, device="cuda").reshape(768, 3).T
        assert not inputs.is_contiguous()
        expected = torch.stack([backend.matvec(packed, vector, kind, 5, 768) for vector in inputs]) * 2
        actual = gguf_cuda.fused_matvec_batch(packed, inputs, 768, 5, kind) * 2
        del packed, inputs
    stream.synchronize()
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)


@pytest.mark.parametrize("name", ["q4", "q6"])
def test_cuda_provider_multiple_windows_match_qualified_row_loop(tmp_path, monkeypatch, name):
    backend = _gpu_backend()
    reader = _checkpoint(tmp_path / "model.gguf")
    inputs = torch.linspace(-0.5, 0.5, 3 * 256, device="cuda").reshape(256, 3).T
    with WeightMemory(reader, device="cuda", host_budget_bytes=1 << 20,
                      gpu_budget_bytes=0, pinned_host_budget_bytes=1 << 20,
                      workspace_bytes=10 * 1024 + 256, reserve_free_bytes=0) as memory:
        assert memory._fused_backend is backend
        memory.projection(name, inputs[0])
        before = memory.stats()
        with monkeypatch.context() as baseline:
            baseline.setattr(type(backend), "matvec_batch", None)
            expected = memory.projection_batch(name, inputs)
        after_baseline = memory.stats()
        counts = []
        window = memory._window
        row_bytes = reader.tensor_info(name)["row_bytes"]
        def observed_window(absolute, start, count, host=None, gpu=None):
            counts.append(count // row_bytes)
            return window(absolute, start, count, host, gpu)
        monkeypatch.setattr(memory, "_window", observed_window)
        actual = memory.projection_batch(name, inputs)
        after_batch = memory.stats()
        torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
        assert len(counts) > 1 and counts[-1] < counts[0] and sum(counts) == 12
        assert after_batch["fused_batch_windows"] - after_baseline["fused_batch_windows"] == len(counts)
        assert after_batch["projections"] - after_baseline["projections"] == 3
        assert after_batch["fused_rows"] - after_baseline["fused_rows"] == 36
        size = reader.tensor_info(name)["tensor_bytes"]
        assert after_baseline["host_to_device_bytes"] - before["host_to_device_bytes"] == size
        assert after_batch["host_to_device_bytes"] - after_baseline["host_to_device_bytes"] == size
        assert after_batch["source_fetch_bytes"] == before["source_fetch_bytes"]
        assert after_batch["peak_decode_workspace_estimate"] <= after_batch["workspace_budget_bytes"]
