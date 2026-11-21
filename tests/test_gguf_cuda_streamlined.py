"""Opt-in GPU equality gates against both the preserved kernel and FP64 oracle.

These cases must run after owner-side GPU coordination. CPU proof tests do
not constitute GPU qualification, compilation, or a throughput measurement.
"""
import os
from pathlib import Path
import runpy

import numpy as np
import pytest
import torch

from qin import gguf_cuda
from qin.gguf_native import dequantize_k

_packed = runpy.run_path(str(Path(__file__).with_name("test_gguf_cuda.py")))["_packed"]


def backends():
    if os.environ.get("QIN_TEST_FUSED_CUDA") != "1":
        pytest.skip("requires explicitly authorized GPU gate")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return (gguf_cuda.get_fused_backend("cuda"),
            gguf_cuda.get_fused_backend("cuda", kernel_variant="streamlined"))


@pytest.mark.parametrize("kind", [12, 14])
@pytest.mark.parametrize("batch", [1, 3, 16])
@pytest.mark.parametrize("rows,width", [(1, 256), (3, 768), (7, 5120), (5, 17408)])
def test_streamlined_kernel_matches_legacy_output_bits_and_fp64(kind, batch, rows, width):
    legacy, candidate = backends()
    raw = _packed(kind, rows, width, seed=12571)
    values = (np.random.default_rng(width + batch).standard_normal((batch, width))
              / np.sqrt(width)).astype(np.float32)
    packed = torch.from_numpy(raw).to("cuda")
    inputs = torch.from_numpy(values).to("cuda")
    old_packed, old_inputs = packed.clone(), inputs.clone()
    expected = legacy.matvec_batch(packed, inputs, kind, rows, width)
    actual = candidate.matvec_batch(packed, inputs, kind, rows, width)
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
    single = candidate.matvec(packed, inputs[0], kind, rows, width)
    torch.testing.assert_close(single.view(torch.int32), expected[0].view(torch.int32), rtol=0, atol=0)
    weights = dequantize_k(raw.tobytes(), kind).reshape(rows, width).astype(np.float64)
    fp64 = values.astype(np.float64) @ weights.T
    np.testing.assert_allclose(actual.cpu().numpy(), fp64, rtol=1e-5, atol=3e-4)
    assert torch.equal(packed, old_packed) and torch.equal(inputs, old_inputs)


@pytest.mark.parametrize("kind", [12, 14])
def test_streamlined_all_finite_half_patterns_match_original(kind):
    legacy, candidate = backends()
    # Every finite binary16 bit pattern, including both zeros and subnormals.
    half_bits = np.arange(65536, dtype=np.uint16)
    half_bits = half_bits[(half_bits & 0x7c00) != 0x7c00]
    rows, width = len(half_bits), 256
    raw = _packed(kind, rows, width, seed=64139).reshape(rows, -1)
    at = 0 if kind == 12 else 208
    raw[:, at:at + 2] = half_bits.astype("<u2").view(np.uint8).reshape(-1, 2)
    if kind == 12:
        raw[:, 2:4] = half_bits[::-1].astype("<u2").view(np.uint8).reshape(-1, 2)
    packed = torch.from_numpy(raw.reshape(-1)).to("cuda")
    vector = torch.linspace(-0.03, 0.03, width, device="cuda")
    expected = legacy.matvec(packed, vector, kind, rows, width)
    actual = candidate.matvec(packed, vector, kind, rows, width)
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)


@pytest.mark.parametrize("kind", [12, 14])
def test_streamlined_nondefault_stream_and_noncontiguous_inputs(kind):
    legacy, candidate = backends()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        packed = torch.from_numpy(_packed(kind, 5, 768)).to("cuda")
        inputs = torch.linspace(-0.5, 0.5, 3 * 768, device="cuda").reshape(768, 3).T
        expected = legacy.matvec_batch(packed, inputs, kind, 5, 768) * 2
        actual = candidate.matvec_batch(packed, inputs, kind, 5, 768) * 2
        del packed, inputs
    stream.synchronize()
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
