"""Packed-kernel admission/cache tests plus explicitly enabled GPU parity.

Run this file with --cuda only after the shared GPU benchmark is idle.
Without that flag/environment setting, no CUDA context or kernel is created.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import torch

from qin import gguf_cuda
from qin.gguf_native import dequantize_k


def _packed(kind, rows, width, seed=7135):
    stride = {12: 144, 14: 210}[kind]
    blocks = rows * width // 256
    raw = np.random.default_rng(seed).integers(0, 256, (blocks, stride), dtype=np.uint8)
    # Exercise zeros, half subnormals, varied finite scales, and signed Q6 scales.
    scales = np.resize(np.array([0., 2. ** -24, 0.0003, 0.01, 0.125, -0.0625], dtype="<f2"), blocks)
    location = 0 if kind == 12 else 208
    raw[:, location:location + 2] = scales.view(np.uint8).reshape(-1, 2)
    if kind == 12:
        minimum = np.resize(np.array([2. ** -24, 0., 0.02, 0.007], dtype="<f2"), blocks)
        raw[:, 2:4] = minimum.view(np.uint8).reshape(-1, 2)
    return raw.reshape(-1)


def test_cpu_backend_is_explicitly_unavailable_without_driver_loading(monkeypatch):
    def forbidden():
        raise AssertionError("CPU admission should not load NVRTC")
    monkeypatch.setattr(gguf_cuda, "NVRTCCompiler", forbidden)
    with pytest.raises(gguf_cuda.CUDABackendUnavailable, match="CUDA device"):
        gguf_cuda.get_fused_backend("cpu")


def test_layout_errors_are_not_silently_treated_as_missing_backend():
    packed = torch.zeros(144, dtype=torch.uint8)
    x = torch.zeros(256, dtype=torch.float32)
    with pytest.raises(ValueError, match="share one CUDA"):
        gguf_cuda.fused_matvec(packed, x, 256, 1, 12)
    with pytest.raises(ValueError, match="byte count"):
        gguf_cuda._validate_layout(packed[:-1], x, 12, 1, 256)
    with pytest.raises(ValueError, match="aligned"):
        gguf_cuda._validate_layout(packed, x, 12, 1, 255)
    with pytest.raises(ValueError, match="contiguous uint8"):
        gguf_cuda._validate_layout(torch.zeros(288, dtype=torch.uint8)[::2], x, 12, 1, 256)
    with pytest.raises(ValueError, match="FP32"):
        gguf_cuda._validate_layout(packed, x.double(), 12, 1, 256)
    with pytest.raises(ValueError, match="inference-only"):
        gguf_cuda._validate_layout(packed, x.requires_grad_(), 12, 1, 256)


def test_nvrtc_targets_supported_lower_ptx_architecture():
    compiler = object.__new__(gguf_cuda.NVRTCCompiler)
    compiler.supported_architectures = (52, 80, 86, 89, 90)
    assert compiler.target_architecture(89) == 89
    assert compiler.target_architecture(100) == 90
    assert compiler.target_architecture(87) == 86
    with pytest.raises(gguf_cuda.CUDABackendUnavailable):
        compiler.target_architecture(50)


def test_ptx_cache_checks_hash_and_recompiles_corrupt_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(gguf_cuda, "__file__", str(tmp_path / "qin" / "gguf_cuda.py"))
    class Compiler:
        version = (12, 4)
        calls = 0
        def target_architecture(self, architecture):
            return architecture
        def compile_ptx(self, architecture):
            self.calls += 1
            return b"checked-ptx\0", {"target_architecture": architecture, "source_sha256": gguf_cuda._SOURCE_SHA256}
    compiler = Compiler()
    first, first_info = gguf_cuda._cached_ptx(compiler, 89)
    second, second_info = gguf_cuda._cached_ptx(compiler, 89)
    assert first == second
    assert not first_info["ptx_cache_hit"] and second_info["ptx_cache_hit"]
    assert compiler.calls == 1
    entry = next((tmp_path / "runtime" / "cuda").glob("*.ptx"))
    entry.write_bytes(b"damaged")
    restored, info = gguf_cuda._cached_ptx(compiler, 89)
    assert restored == first and not info["ptx_cache_hit"]
    assert compiler.calls == 2


def _gpu_backend():
    if os.environ.get("QIN_TEST_FUSED_CUDA") != "1":
        pytest.skip("fused CUDA validation requires explicit QIN_TEST_FUSED_CUDA=1")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")
    try:
        return gguf_cuda.get_fused_backend("cuda")
    except gguf_cuda.CUDABackendUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize("kind", [12, 14])
@pytest.mark.parametrize("rows,width", [(1, 256), (3, 768), (7, 5120), (5, 17408)])
def test_fused_matvec_matches_independent_numpy_weights(kind, rows, width):
    backend = _gpu_backend()
    raw = _packed(kind, rows, width)
    activation = (np.random.default_rng(513 + width).normal(size=width) / np.sqrt(width)).astype(np.float32)
    # Decode through the separately tested NumPy GGUF reader, accumulate the
    # reference in float64 so CUDA reduction-order rounding is visible.
    weights = dequantize_k(raw.tobytes(), kind).reshape(rows, width)
    expected = weights.astype(np.float64) @ activation.astype(np.float64)
    packed = torch.from_numpy(raw).to("cuda")
    x = torch.from_numpy(activation).to("cuda")
    actual = backend.matvec(packed, x, kind, rows, width)
    assert actual.shape == (rows,) and actual.dtype == torch.float32
    np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=1e-5, atol=3e-4)


@pytest.mark.parametrize("kind", [12, 14])
def test_fused_basis_decodes_quant_bitfields_exactly(kind):
    backend = _gpu_backend()
    rows, width = 7, 256
    raw = _packed(kind, rows, width, seed=9183)
    expected = dequantize_k(raw.tobytes(), kind).reshape(rows, width)
    packed = torch.from_numpy(raw).to("cuda")
    x = torch.zeros(width, device="cuda")
    for column in (0, 15, 16, 31, 32, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224, 255):
        x.zero_()
        x[column] = 1
        actual = backend.matvec(packed, x, kind, rows, width).cpu().numpy()
        np.testing.assert_array_equal(actual, expected[:, column])


def test_fused_matvec_uses_current_nondefault_torch_stream():
    backend = _gpu_backend()
    raw = _packed(14, 3, 512)
    x_numpy = np.linspace(-1, 1, 512, dtype=np.float32)
    expected = dequantize_k(raw.tobytes(), 14).reshape(3, 512).astype(np.float64) @ x_numpy.astype(np.float64)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        packed = torch.from_numpy(raw).to("cuda", non_blocking=True)
        x = torch.from_numpy(x_numpy).to("cuda", non_blocking=True)
        output = backend.matvec(packed, x, 14, 3, 512)
        doubled = output * 2
        del packed, x
    stream.synchronize()
    np.testing.assert_allclose(doubled.cpu().numpy(), expected * 2, rtol=1e-5, atol=3e-4)


if __name__ == "__main__":
    if "--cuda" in sys.argv:
        os.environ["QIN_TEST_FUSED_CUDA"] = "1"
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), "-q"]))
