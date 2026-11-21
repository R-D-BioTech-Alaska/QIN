"""QIN-native fixed-budget GPU cache for a real Qwen3.8 FFN sublayer.

This is an optional, bounded **one-layer** optimization experiment. The
unmodified GGUF remains on B:; no shared model checkpoints are overwritten.
It uses FP16 cached projections, not SubBit-encoded weights; total model
streaming, DeltaNet and autoregressive token execution remain unimplemented.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from .qwen35_ffn import Qwen35NativeFFN,qwen35_rmsnorm,swiglu,MODEL_WIDTH,FFN_WIDTH
from .gguf_native import GGUFWeightError

@dataclass
class CachedSwiGLU:
    gate: object
    up: object
    down: object
    gamma: object
    eps: float = 1e-6
    def __post_init__(self):
        if (self.gate.ndim!=2 or self.up.shape!=self.gate.shape
            or self.down.ndim!=2 or self.gamma.ndim!=1
            or self.down.shape!=(self.gate.shape[1],self.gate.shape[0])
            or self.gamma.shape[0]!=self.gate.shape[1]):
            raise GGUFWeightError("Cached SwiGLU matrices do not match")
        devices={str(t.device) for t in (self.gate,self.up,self.down,self.gamma)}
        if len(devices)!=1:
            raise GGUFWeightError("cached tensors must share a device")
    @property
    def allocated_weight_bytes(self):
        return sum(t.numel()*t.element_size()
                   for t in (self.gate,self.up,self.down,self.gamma))
    def forward(self,hidden,*,add_residual=True):
        import torch
        import torch.nn.functional as F
        x=torch.as_tensor(hidden,dtype=torch.float32,device=self.gate.device)
        if x.ndim!=1 or x.numel()!=self.gamma.numel():
            raise GGUFWeightError("cached SwiGLU requires 1D hidden input")
        normed=qwen35_rmsnorm(x,self.gamma.float(),self.eps).to(self.gate.dtype)
        gate=self.gate@normed
        up=self.up@normed
        activated=swiglu(gate.float(),up.float()).to(self.gate.dtype)
        z=self.down@activated
        result=z.float()
        if add_residual:
            result=result+x
        if not bool(torch.isfinite(result).all()):
            raise GGUFWeightError("nonfinite cached SwiGLU result")
        return result

def cache_qwen35_ffn(
    model: Qwen35NativeFFN,
    layer:int=0,
    *,
    device="cuda",
    dtype=None,
    max_cache_bytes=768*1024**2,
    reserve_free_bytes=384*1024**2,
    block_rows=256,
):
    """Copy precisely one FFN layer from read-only GGUF into a fixed GPU budget.

    No CUDA memory allocation is started when the admission check fails.
    """
    import torch
    if type(layer)!=int or not 0<=layer<64:
        raise GGUFWeightError("invalid cached FFN layer")
    if device!="cuda" or not torch.cuda.is_available():
        raise GGUFWeightError("cached FFN requires available CUDA")
    dtype=dtype or torch.float16
    if dtype not in (torch.float16,torch.bfloat16,torch.float32):
        raise GGUFWeightError("unsupported cached weight precision")
    if type(block_rows)!=int or not 1<=block_rows<=512:
        raise GGUFWeightError("invalid GGUF row chunk")
    names={
        "gate":f"blk.{layer}.ffn_gate.weight",
        "up":f"blk.{layer}.ffn_up.weight",
        "down":f"blk.{layer}.ffn_down.weight",
    }
    infos={k:model.matrices.tensor_info(v) for k,v in names.items()}
    required=sum(d["input_width"]*d["output_width"]*torch.tensor([],dtype=dtype).element_size()
                 for d in infos.values())+MODEL_WIDTH*4
    if required>max_cache_bytes:
        raise GGUFWeightError("cached FFN exceeds explicit VRAM admission budget")
    free,total=torch.cuda.mem_get_info()
    if free<required+reserve_free_bytes:
        raise GGUFWeightError(
            f"insufficient GPU memory: free={free}, required={required}, reserve={reserve_free_bytes}"
        )
    weights={}
    for kind,name in names.items():
        info=infos[kind]
        tensor=torch.empty((info["output_width"],info["input_width"]),
                           dtype=dtype,device=device)
        max_rows=min(block_rows,4_194_304//info["input_width"])
        if max_rows<=0:raise GGUFWeightError("matrix too wide")
        for start in range(0,info["output_width"],max_rows):
            count=min(max_rows,info["output_width"]-start)
            tensor[start:start+count].copy_(
                torch.from_numpy(model.matrices.rows(name,start,count)).to(
                    device=device,dtype=dtype)
            )
        weights[kind]=tensor
    norm=model.norm_vector(f"blk.{layer}.post_attention_norm.weight",device=device)
    result=CachedSwiGLU(weights["gate"],weights["up"],weights["down"],norm)
    if result.allocated_weight_bytes>max_cache_bytes:
        raise GGUFWeightError("cached FFN exceeded budget after loading")
    return result
