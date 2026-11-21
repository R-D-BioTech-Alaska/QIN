"""Native QIN read-only GGUF matrix-row reader for structured-model experiments.

This is NOT a complete LLM inference runtime. It retrieves bounded rows of
an indexed GGUF tensor (Q4_K/Q6_K/F16/F32), preserving original bytes.
QIN can compare a true pretrained tensor with a learned SubBit approximation
without allocating an entire huge dense matrix or touching the checkpoint.

The tensor's GGUF shape is [input_dimension, output_dimension], with the
input dimension contiguous. Matrix rows are output neurons.
"""
from __future__ import annotations

import math
from pathlib import Path

from .gguf_native import (
    NativeGGUF,
    GGUFWeightError,
    Q4_K,
    Q6_K,
    dequantize_k,
)

_SCHEMES = {0: (1,4), 1: (1,2), Q4_K: (256,144), Q6_K: (256,210)}
_MAX_ELEMENTS = 4_194_304  # 16 MiB decoded FP32 per read

class GGUFMatrixRows:
    """Read a bounded window of pretrained matrix rows from a GGUF file."""

    def __init__(self, path: str | Path, *, architecture: str | None = None):
        self.gguf = NativeGGUF(path)
        self.architecture = self.gguf.metadata.get("general.architecture")
        if architecture is not None and self.architecture != architecture:
            raise GGUFWeightError(
                f"GGUF architecture mismatch: expected {architecture}; got {self.architecture}"
            )

    def available(self):
        return {
            name: {"dims":list(spec.dims),"ggml_type":spec.ggml_type}
            for name,spec in self.gguf.tensors.items()
            if len(spec.dims)==2 and spec.ggml_type in _SCHEMES
            and spec.dims[0] % _SCHEMES[spec.ggml_type][0] == 0
        }

    def tensor_info(self, name):
        spec=self.gguf.tensors.get(name)
        if spec is None:
            raise GGUFWeightError("tensor not in GGUF index: "+name)
        if len(spec.dims)!=2:
            raise GGUFWeightError("only two-dimensional weight matrices are supported")
        if spec.ggml_type not in _SCHEMES:
            raise GGUFWeightError(f"unsupported GGUF matrix type: {spec.ggml_type}")
        cols,rows=spec.dims
        group,block_bytes=_SCHEMES[spec.ggml_type]
        if cols % group:
            raise GGUFWeightError("matrix row length is not quantization-block aligned")
        row_bytes=cols//group*block_bytes
        if rows<=0 or cols<=0 or row_bytes<=0:
            raise GGUFWeightError("bad matrix dimensions")
        tensor_bytes=rows*row_bytes
        if self.gguf.data_start + spec.offset + tensor_bytes > self.gguf.file_bytes:
            raise GGUFWeightError("GGUF matrix extends beyond file")
        return {
            "name":name,
            "input_width":int(cols),
            "output_width":int(rows),
            "ggml_type":spec.ggml_type,
            "row_bytes":row_bytes,
            "tensor_bytes":tensor_bytes,
            "offset":spec.offset,
        }

    def rows(self,name,start=0,count=1):
        """Return CPU float32 array [count, input_width] from checkpoint.

        Every call is capped; no whole-model allocations or silent swapping.
        """
        import numpy as np
        info=self.tensor_info(name)
        if type(start)!=int or type(count)!=int:
            raise GGUFWeightError("row start/count must be integers")
        if start<0 or count<1 or start+count>info["output_width"]:
            raise GGUFWeightError("requested matrix rows out of range")
        if count*info["input_width"]>_MAX_ELEMENTS:
            raise GGUFWeightError("requested tensor window exceeds 16 MiB decoded budget")
        nbytes=count*info["row_bytes"]
        offset=self.gguf.data_start+info["offset"]+start*info["row_bytes"]
        raw=self.gguf._read(offset,nbytes)
        kind=info["ggml_type"]
        if kind in (Q4_K,Q6_K):
            values=dequantize_k(raw,kind).reshape(count,info["input_width"])
        elif kind==0:
            values=np.frombuffer(raw,dtype="<f4").reshape(count,info["input_width"])
        elif kind==1:
            values=np.frombuffer(raw,dtype="<f2").astype(np.float32).reshape(
                count,info["input_width"])
        else:
            raise GGUFWeightError("unsupported tensor codec")
        if not bool(np.isfinite(values).all()):
            raise GGUFWeightError("nonfinite decoded pretrained tensor")
        return values.copy()

    def matvec_rows(self,name,x,start=0,count=1,*,device="cpu"):
        """Compute selected output-channel rows, directly from GGUF weights."""
        import torch
        if device not in ("cpu","cuda"):
            raise GGUFWeightError("unsupported device")
        v=torch.as_tensor(x,dtype=torch.float32,device=device)
        shape=self.tensor_info(name)
        if v.ndim!=1 or v.numel()!=shape["input_width"]:
            raise GGUFWeightError("activation must match GGUF input width")
        if not bool(torch.isfinite(v).all()):
            raise GGUFWeightError("nonfinite input")
        rows=torch.from_numpy(self.rows(name,start,count)).to(device)
        result=rows@v
        if result.shape!=(count,) or not bool(torch.isfinite(result).all()):
            raise GGUFWeightError("invalid partial matvec result")
        return result
