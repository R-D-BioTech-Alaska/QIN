"""Independent codec checks: original NumPy decoder versus device decode."""
import numpy as np
import pytest
import torch

from qin.gguf_native import GGUFWeightError, Q4_K, Q6_K, dequantize_k
from qin.gguf_torch import decode_packed


def finite_packed(kind, blocks=17, seed=20261121):
    rng = np.random.default_rng(seed)
    stride = 144 if kind == Q4_K else 210
    packed = rng.integers(0, 256, (blocks, stride), dtype=np.uint8)
    scales = rng.uniform(-0.03, 0.03, blocks).astype("<f2").view(np.uint8).reshape(blocks, 2)
    if kind == Q4_K:
        packed[:, :2] = scales
        packed[:, 2:4] = rng.uniform(0, 0.02, blocks).astype("<f2").view(np.uint8).reshape(blocks, 2)
    else:
        packed[:, 208:210] = scales
    return packed.reshape(-1)


@pytest.mark.parametrize("kind", [Q4_K, Q6_K])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_quant_decode_matches_independent_numpy_bitwise(kind, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    packed = finite_packed(kind)
    expected = dequantize_k(packed.tobytes(), kind)
    actual = decode_packed(torch.from_numpy(packed).to(device), kind)
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)


@pytest.mark.parametrize("kind,dtype", [(0, "<f4"), (1, "<f2")])
def test_plain_storage_precision_is_preserved(kind, dtype):
    values = np.array([0.0, -0.5, 1.0, 0.125, 31.75], dtype=dtype)
    packed = torch.from_numpy(values.view(np.uint8).copy())
    actual = decode_packed(packed, kind)
    np.testing.assert_array_equal(actual.numpy(), values.astype(np.float32))


def test_invalid_storage_and_nonfinite_scales_are_rejected():
    with pytest.raises(GGUFWeightError):
        decode_packed(torch.zeros(144), Q4_K)
    with pytest.raises(GGUFWeightError):
        decode_packed(torch.zeros(143, dtype=torch.uint8), Q4_K)
    with pytest.raises(GGUFWeightError):
        decode_packed(torch.zeros(144, dtype=torch.uint8), 999)
    packed = finite_packed(Q4_K, blocks=1)
    packed[:2] = np.array([np.inf], dtype="<f2").view(np.uint8)
    with pytest.raises(GGUFWeightError):
        decode_packed(torch.from_numpy(packed), Q4_K)
