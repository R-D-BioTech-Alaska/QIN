"""Exact GGUF block decoding on the execution device.

Packed Q4_K/Q6_K bytes retain the checkpoint's original representation.
The formulas and operation order match QIN's independent NumPy decoder;
this module does not convert the model to a lower-precision weight format.
"""
from __future__ import annotations

from .gguf_native import GGUFWeightError, Q4_K, Q6_K
from .validation import require_finite

BLOCK_SCHEMES = {0: (1, 4), 1: (1, 2), Q4_K: (256, 144), Q6_K: (256, 210)}


def _half_column(blocks, start):
    import torch

    return blocks[:, start:start + 2].contiguous().view(torch.float16).reshape(-1).float()


def decode_packed(packed, ggml_type, *, check_finite=True):
    """Decode a one-dimensional uint8 tensor to flat FP32 on the same device.

    ``check_finite=False`` lets a caller validate the completed projection
    once instead of synchronizing CUDA once per small decoded window.
    Shape and codec validation always apply.
    """
    import torch

    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise GGUFWeightError("packed GGUF data must be a uint8 tensor")
    if packed.ndim != 1 or not packed.is_contiguous() or packed.numel() == 0:
        raise GGUFWeightError("packed GGUF data must be nonempty and contiguous")
    if ggml_type not in BLOCK_SCHEMES:
        raise GGUFWeightError("unsupported packed GGUF codec")
    elements, stride = BLOCK_SCHEMES[ggml_type]
    if packed.numel() % stride:
        raise GGUFWeightError("packed GGUF window is not block aligned")

    if ggml_type == 0:
        result = packed.view(torch.float32)
    elif ggml_type == 1:
        result = packed.view(torch.float16).float()
    else:
        blocks = packed.reshape(-1, stride)
        result = torch.empty((blocks.shape[0], elements), dtype=torch.float32,
                             device=packed.device)
        if ggml_type == Q4_K:
            d = _half_column(blocks, 0)
            dmin = _half_column(blocks, 2)
            scales = blocks[:, 4:16]
            quants = blocks[:, 16:144]

            def scale_min(index):
                if index < 4:
                    return scales[:, index] & 63, scales[:, index + 4] & 63
                return ((scales[:, index + 4] & 15) | ((scales[:, index - 4] >> 6) << 4),
                        (scales[:, index + 4] >> 4) | ((scales[:, index] >> 6) << 4))

            for block in range(4):
                scale1, min1 = scale_min(2 * block)
                scale2, min2 = scale_min(2 * block + 1)
                q = quants[:, block * 32:(block + 1) * 32]
                result[:, block * 64:block * 64 + 32] = (
                    (d[:, None] * scale1[:, None]) * (q & 15)
                    - dmin[:, None] * min1[:, None]
                )
                result[:, block * 64 + 32:block * 64 + 64] = (
                    (d[:, None] * scale2[:, None]) * (q >> 4)
                    - dmin[:, None] * min2[:, None]
                )
        else:
            d = _half_column(blocks, 208)
            ql = blocks[:, :128]
            qh = blocks[:, 128:192]
            scales = blocks[:, 192:208].contiguous().view(torch.int8).float()
            for half in range(2):
                lo = ql[:, half * 64:(half + 1) * 64]
                hi = qh[:, half * 32:(half + 1) * 32]
                sc = scales[:, half * 8:(half + 1) * 8]
                left, right = lo[:, :32], lo[:, 32:64]
                values = (
                    ((left & 15) | ((hi & 3) << 4)).to(torch.int16) - 32,
                    ((right & 15) | (((hi >> 2) & 3) << 4)).to(torch.int16) - 32,
                    ((left >> 4) | (((hi >> 4) & 3) << 4)).to(torch.int16) - 32,
                    ((right >> 4) | (((hi >> 6) & 3) << 4)).to(torch.int16) - 32,
                )
                for part, value in enumerate(values):
                    factor = sc[:, 2 * part:2 * part + 2].repeat_interleave(16, dim=1)
                    begin = half * 128 + part * 32
                    result[:, begin:begin + 32] = (d[:, None] * factor) * value
        result = result.reshape(-1)

    if check_finite:
        require_finite(result, "packed GGUF data decoded to nonfinite values")
    return result
