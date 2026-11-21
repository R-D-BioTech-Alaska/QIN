"""QIN-native, read-only GGUF Q4_K/Q6_K MoE weight extraction.

Original QIN implementation. Supports selected experts from the installed
abliterated Qwen3-Coder 30B-A3B GGUF; it is not a complete transformer runtime.
No external inference backend is used for tensor decoding or expert execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import struct

import numpy as np

Q4_K = 12
Q6_K = 14
F32 = 0
BLOCK_LENGTH = 256
BLOCK_SIZE = {Q4_K:144, Q6_K:210}
MAX_METADATA_BYTES = 128*1024*1024

class GGUFWeightError(ValueError):
    pass

@dataclass(frozen=True)
class TensorSpec:
    name: str
    dims: tuple[int,...]
    ggml_type: int
    offset: int

class NativeGGUF:
    """Bounded GGUF v3 index; only reads requested tensor/expert bytes."""
    def __init__(self, path: str | Path):
        self.path=Path(path)
        if not self.path.is_file():
            raise GGUFWeightError("GGUF not found")
        self.file_bytes=self.path.stat().st_size
        self.tensors={}
        self.metadata={}
        with self.path.open("rb") as f:
            def read(n):
                if n<0 or n>MAX_METADATA_BYTES or f.tell()+n>self.file_bytes:
                    raise GGUFWeightError("GGUF directory read out of bounds")
                b=f.read(n)
                if len(b)!=n:raise GGUFWeightError("short GGUF directory")
                return b
            def unpack(fmt):
                return struct.unpack("<"+fmt,read(struct.calcsize("<"+fmt)))[0]
            def text(want=False):
                length=unpack("Q")
                if length>16*1024*1024:
                    raise GGUFWeightError("GGUF metadata string too large")
                b=read(length)
                return b.decode("utf-8","replace") if want else None
            def skip(kind):
                if kind==8:
                    text()
                elif kind==9:
                    subtype=unpack("I")
                    n=unpack("Q")
                    if n>10_000_000:raise GGUFWeightError("GGUF metadata array too large")
                    for _ in range(n):skip(subtype)
                elif kind in (0,1,7):
                    read(1)
                elif kind in (2,3):
                    read(2)
                elif kind in (4,5,6):
                    read(4)
                elif kind in (10,11,12):
                    read(8)
                else:raise GGUFWeightError("GGUF metadata type not supported")
            if read(4)!=b"GGUF":
                raise GGUFWeightError("bad GGUF magic")
            version=unpack("I")
            tensors=unpack("Q")
            fields=unpack("Q")
            if version not in (2,3) or tensors>100000 or fields>100000:
                raise GGUFWeightError("invalid GGUF format or counts")
            for _ in range(fields):
                key=text(True)
                kind=unpack("I")
                if key=="general.architecture" and kind==8:
                    self.metadata[key]=text(True)
                elif key in (
                    "qwen3moe.block_count", "qwen3moe.expert_count",
                    "qwen3moe.expert_used_count", "general.alignment"
                ) and kind==4:
                    self.metadata[key]=unpack("I")
                else:
                    skip(kind)
                if f.tell()>MAX_METADATA_BYTES:
                    raise GGUFWeightError("GGUF metadata budget exceeded")
            for _ in range(tensors):
                name=text(True)
                ndim=unpack("I")
                if not 1<=ndim<=8:raise GGUFWeightError("bad GGUF rank")
                dims=tuple(unpack("Q") for _ in range(ndim))
                if any(not 0<d<1_000_000_000 for d in dims):
                    raise GGUFWeightError("bad GGUF dimension")
                kind=unpack("I")
                offset=unpack("Q")
                if name in self.tensors:raise GGUFWeightError("duplicate tensor")
                self.tensors[name]=TensorSpec(name,dims,kind,offset)
                if f.tell()>MAX_METADATA_BYTES:
                    raise GGUFWeightError("GGUF index budget exceeded")
            alignment=self.metadata.get("general.alignment",32)
            if alignment<1 or alignment>4096 or alignment&(alignment-1):
                raise GGUFWeightError("invalid GGUF alignment")
            self.data_start=(f.tell()+alignment-1)//alignment*alignment

    def _read(self,start,nbytes):
        if nbytes<=0 or nbytes>64*1024*1024:
            raise GGUFWeightError("tensor read exceeds QIN single-fetch cap")
        if start<self.data_start or start+nbytes>self.file_bytes:
            raise GGUFWeightError("tensor read beyond GGUF file")
        with self.path.open("rb") as f:
            f.seek(start)
            value=f.read(nbytes)
        if len(value)!=nbytes:raise GGUFWeightError("short expert tensor")
        return value

    def expert(self, layer: int, expert_id: int, kind: str):
        """Return a real pretrained expert matrix, shape [out, in], float32."""
        if kind not in ("gate","up","down"):
            raise GGUFWeightError("unknown expert tensor kind")
        if not isinstance(layer,int) or not 0<=layer<48 or not isinstance(expert_id,int) or not 0<=expert_id<128:
            raise GGUFWeightError("expert/layer outside expected Qwen3-Coder range")
        name=f"blk.{layer}.ffn_{kind}_exps.weight"
        spec=self.tensors.get(name)
        if spec is None:raise GGUFWeightError("checkpoint missing "+name)
        if len(spec.dims)!=3 or spec.dims[2]!=128:
            raise GGUFWeightError("expert count does not match local model")
        cols,rows,_=spec.dims
        if cols*rows%BLOCK_LENGTH:
            raise GGUFWeightError("expert span not divisible by quant group")
        expected_type=Q6_K if kind=="down" else Q4_K
        if spec.ggml_type!=expected_type:
            raise GGUFWeightError("expert quantization type mismatch")
        bytes_per_expert=(cols*rows//BLOCK_LENGTH)*BLOCK_SIZE[expected_type]
        absolute=self.data_start+spec.offset+expert_id*bytes_per_expert
        data=self._read(absolute,bytes_per_expert)
        result=dequantize_k(data,expected_type)
        if result.size!=cols*rows or not np.isfinite(result).all():
            raise GGUFWeightError("expert decode nonfinite or wrong size")
        return result.reshape(rows,cols)

    def router(self,layer: int):
        if not isinstance(layer,int) or not 0<=layer<48:
            raise GGUFWeightError("router layer invalid")
        name=f"blk.{layer}.ffn_gate_inp.weight"
        spec=self.tensors.get(name)
        if spec is None or spec.ggml_type!=F32 or spec.dims!=(2048,128):
            raise GGUFWeightError("unexpected router tensor")
        data=self._read(self.data_start+spec.offset,2048*128*4)
        matrix=np.frombuffer(data,dtype="<f4").reshape(128,2048).copy()
        if not np.isfinite(matrix).all():raise GGUFWeightError("router has nonfinite weights")
        return matrix

    def forward_expert(self,hidden,layer:int,expert_id:int,*,device="cpu"):
        """Run *one* real Qwen3 MoE expert, without the transformer/attention.

        Matrix orientation follows GGUF's fastest-varying dimension convention.
        """
        import torch
        import torch.nn.functional as F
        if device not in ("cpu","cuda"):raise GGUFWeightError("device not supported")
        vec=torch.as_tensor(hidden,dtype=torch.float32,device=device)
        if vec.ndim!=1 or vec.numel()!=2048:
            raise GGUFWeightError("Qwen3-Coder expert requires 2048-channel hidden vector")
        gate=torch.from_numpy(self.expert(layer,expert_id,"gate")).to(device)
        up=torch.from_numpy(self.expert(layer,expert_id,"up")).to(device)
        down=torch.from_numpy(self.expert(layer,expert_id,"down")).to(device)
        value=down@(F.silu(gate@vec)*(up@vec))
        if value.shape!=(2048,) or not bool(torch.isfinite(value).all()):
            raise GGUFWeightError("invalid decoded expert forward")
        return value

    def forward_routed(self,hidden,layer:int,*,top_k=None,device="cpu",normalize_topk=True):
        """One real pretrained MoE layer's routing and expert sum.

        This is intentionally only the MoE component, not a complete Qwen3
        transformer layer (no attention, normalization, residual or tokens).
        """
        import torch
        if device not in ("cpu","cuda"):
            raise GGUFWeightError("device not supported")
        vec=torch.as_tensor(hidden,dtype=torch.float32,device=device)
        if vec.ndim!=1 or vec.numel()!=2048 or not bool(torch.isfinite(vec).all()):
            raise GGUFWeightError("expected finite Qwen3-Coder hidden vector of width 2048")
        if not isinstance(layer,int) or not 0<=layer<48:
            raise GGUFWeightError("invalid Qwen3 layer")
        k=top_k if top_k is not None else self.metadata.get("qwen3moe.expert_used_count",8)
        if type(k)!=int or not 1<=k<=128:
            raise GGUFWeightError("invalid expert top-k")
        router=torch.from_numpy(self.router(layer)).to(device)
        logits=router@vec
        if not bool(torch.isfinite(logits).all()):
            raise GGUFWeightError("nonfinite Qwen3 router scores")
        scores=torch.softmax(logits,dim=0)
        weights,ids=torch.topk(scores,k)
        if normalize_topk:
            weights=weights/weights.sum().clamp(min=1e-12)
        output=torch.zeros_like(vec)
        for index,score in zip(ids.tolist(),weights):
            output+=score*self.forward_expert(vec,layer,int(index),device=device)
        if not bool(torch.isfinite(output).all()):
            raise GGUFWeightError("nonfinite routed MoE output")
        return output,{
            "layer":layer,
            "expert_ids":[int(i) for i in ids.tolist()],
            "expert_weights":[float(w) for w in weights.tolist()],
            "normalize_topk":bool(normalize_topk),
            "checkpoint_modified":False,
            "complete_transformer_layer":False,
        }

def _half(raw:np.ndarray,start:int):
    return np.frombuffer(raw[:,start:start+2].copy().tobytes(),dtype="<f2").astype(np.float32)

def _scale_min(scales,j):
    if j<4:
        return scales[:,j]&63,scales[:,j+4]&63
    return ((scales[:,j+4]&15)|((scales[:,j-4]>>6)<<4),
            (scales[:,j+4]>>4)|((scales[:,j]>>6)<<4))

def dequantize_k(raw: bytes, ggml_type:int) -> np.ndarray:
    """Independent vectorized decode of GGUF Q4_K or Q6_K; output float32."""
    if ggml_type not in BLOCK_SIZE:
        raise GGUFWeightError("only Q4_K and Q6_K supported")
    stride=BLOCK_SIZE[ggml_type]
    if not raw or len(raw)%stride:
        raise GGUFWeightError("quantized stream is not block aligned")
    b=np.frombuffer(raw,dtype=np.uint8).reshape(-1,stride)
    n=len(b)
    out=np.empty((n,BLOCK_LENGTH),dtype=np.float32)
    if ggml_type==Q4_K:
        d=_half(b,0)
        dmin=_half(b,2)
        scales=b[:,4:16]
        qs=b[:,16:144]
        for block in range(4):
            index=2*block
            scale1,min1=_scale_min(scales,index)
            scale2,min2=_scale_min(scales,index+1)
            q=qs[:,block*32:(block+1)*32]
            out[:,block*64:block*64+32]=(
                d[:,None]*scale1[:,None]*np.bitwise_and(q,15)
                -dmin[:,None]*min1[:,None]
            )
            out[:,block*64+32:block*64+64]=(
                d[:,None]*scale2[:,None]*(q>>4)
                -dmin[:,None]*min2[:,None]
            )
    else:
        d=_half(b,208)
        ql=b[:,:128]
        qh=b[:,128:192]
        scales=b[:,192:208].view(np.int8).astype(np.float32)
        for half in range(2):
            lo=ql[:,half*64:(half+1)*64]
            hi=qh[:,half*32:(half+1)*32]
            sc=scales[:,half*8:(half+1)*8]
            left=lo[:,:32]
            right=lo[:,32:64]
            vals=[
                ((left&15)|((hi&3)<<4)).astype(np.int16)-32,
                ((right&15)|(((hi>>2)&3)<<4)).astype(np.int16)-32,
                ((left>>4)|(((hi>>4)&3)<<4)).astype(np.int16)-32,
                ((right>>4)|(((hi>>6)&3)<<4)).astype(np.int16)-32,
            ]
            for k,val in enumerate(vals):
                factor=np.repeat(sc[:,2*k:2*k+2],16,axis=1)
                out[:,half*128+k*32:half*128+(k+1)*32]=(d[:,None]*factor)*val
    if not np.isfinite(out).all():
        raise GGUFWeightError("quantized weights decoded to nonfinite values")
    return out.reshape(-1)
