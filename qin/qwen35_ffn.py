"""Native QIN qwen35 pretrained SwiGLU feedforward sublayer.

The input is a pre-FFN 5120-dimensional hidden vector. This uses the
real Qwen3.8 post-attention RMSNorm, gate/up/down pretrained GGUF weights,
and residual addition. Tensor weights are streamed in bounded row chunks
from read-only B: staging: no model duplication, no Ollama inference.

The shared memory provider is optional here so the original streamed
projection remains available as an independent numerical reference.
"""
from __future__ import annotations
from pathlib import Path
import math

from .gguf_native import NativeGGUF,GGUFWeightError
from .gguf_matrix import GGUFMatrixRows
from .validation import require_finite
from .qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS

MODEL_WIDTH=5120
FFN_WIDTH=17408
RMS_EPS=1e-6
MAX_BLOCK_ROWS=256

def qwen35_rmsnorm(x,gamma,eps=RMS_EPS):
    import torch
    if x.ndim!=1 or gamma.ndim!=1 or x.numel()!=gamma.numel():
        raise GGUFWeightError("RMSNorm expects matching one-dimensional vectors")
    require_finite(x, "nonfinite normalization tensor")
    require_finite(gamma, "nonfinite normalization tensor")
    if not math.isfinite(eps) or eps<=0:
        raise GGUFWeightError("invalid qwen35 RMSNorm epsilon")
    # The pre-normalization variance is computed in float32 even on GPU.
    return x * torch.rsqrt(torch.mean(x.float()*x.float())+eps) * gamma

def swiglu(gate,up):
    import torch
    import torch.nn.functional as F
    if gate.shape!=up.shape or gate.ndim!=1:
        raise GGUFWeightError("SwiGLU requires equal 1D gate and up")
    return F.silu(gate)*up

class Qwen35NativeFFN:
    def __init__(self,checkpoint=None):
        if checkpoint is None:
            checkpoint=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
        self.checkpoint=Path(checkpoint)
        self.gguf=NativeGGUF(self.checkpoint)
        if self.gguf.metadata.get("general.architecture")!="qwen35":
            raise GGUFWeightError("expected qwen35 language checkpoint")
        self.matrices=GGUFMatrixRows(self.checkpoint,architecture="qwen35")
        self.weight_memory=None

    def norm_vector(self,name,*,device="cpu"):
        import torch
        import numpy as np
        spec=self.gguf.tensors.get(name)
        if spec is None or len(spec.dims)!=1 or spec.dims[0]!=MODEL_WIDTH or spec.ggml_type!=0:
            raise GGUFWeightError("incorrect qwen35 RMSNorm tensor "+name)
        if self.weight_memory is not None:
            return self.weight_memory.tensor(name,device=device)
        start=self.gguf.data_start+spec.offset
        raw=self.gguf._read(start,MODEL_WIDTH*4)
        gamma=torch.from_numpy(
            np.frombuffer(raw,dtype="<f4").copy()
        ).to(device)
        require_finite(gamma, "invalid pretrained RMSNorm")
        return gamma

    def projection(self,name,x,*,device="cpu",block_rows=MAX_BLOCK_ROWS):
        """Matvec of a real pretrained GGUF projection using bounded windows."""
        import torch
        if self.weight_memory is not None:
            return self.weight_memory.projection(name,x,device=device)
        if device not in ("cpu","cuda"):
            raise GGUFWeightError("device must be cpu or cuda")
        meta=self.matrices.tensor_info(name)
        vec=torch.as_tensor(x,dtype=torch.float32,device=device)
        if vec.ndim!=1 or vec.numel()!=meta["input_width"]:
            raise GGUFWeightError("matrix input size mismatch for "+name)
        require_finite(vec, "nonfinite projection input")
        if type(block_rows)!=int or not 1<=block_rows<=1024:
            raise GGUFWeightError("invalid row-window limit")
        max_rows=min(block_rows,4_194_304//meta["input_width"])
        if max_rows<=0:
            raise GGUFWeightError("input dimension exceeds window budget")
        result=torch.empty(meta["output_width"],dtype=torch.float32,device=device)
        for start in range(0,meta["output_width"],max_rows):
            count=min(max_rows,meta["output_width"]-start)
            value=self.matrices.matvec_rows(name,vec,start=start,count=count,device=device)
            result[start:start+count]=value
        return result

    def forward(self,hidden,layer=0,*,device="cpu",block_rows=MAX_BLOCK_ROWS,
                add_residual=True):
        """FFN sublayer from pre-FFN hidden input, not full decoder."""
        import torch
        if type(layer)!=int or not 0<=layer<64:
            raise GGUFWeightError("only 64 main text layers supported")
        x=torch.as_tensor(hidden,dtype=torch.float32,device=device)
        if x.ndim!=1 or x.numel()!=MODEL_WIDTH:
            raise GGUFWeightError("expected finite hidden vector of size 5120")
        require_finite(x, "expected finite hidden vector of size 5120")
        gamma=self.norm_vector(f"blk.{layer}.post_attention_norm.weight",device=device)
        normed=qwen35_rmsnorm(x,gamma)
        gate=self.projection(f"blk.{layer}.ffn_gate.weight",normed,
                             device=device,block_rows=block_rows)
        up=self.projection(f"blk.{layer}.ffn_up.weight",normed,
                           device=device,block_rows=block_rows)
        joined=swiglu(gate,up)
        result=self.projection(f"blk.{layer}.ffn_down.weight",joined,
                               device=device,block_rows=block_rows)
        if add_residual:
            result=result+x
        require_finite(result, "qwen35 FFN output nonfinite")
        return result

