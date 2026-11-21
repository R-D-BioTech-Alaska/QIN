"""QIN-native pretrained Qwen3.8 full-attention block, text-token path.

Implements the 16 full-attention qwen35 layers with interleaved Q/output
gating, Q/K RMSNorm, partial RoPE on 64 dimensions, GQA, causal key/value
cache, attention output projection, residual, and real pretrained SwiGLU.

The shared runtime retains the KV state and weight cache between tokens.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from pathlib import Path

from .gguf_native import GGUFWeightError
from .validation import require_finite
from .qwen35_ffn import Qwen35NativeFFN,qwen35_rmsnorm,MODEL_WIDTH,RMS_EPS
from .qwen35_ffn import qwen35_batch_hidden
from .qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from .qwen35_topology import Qwen35Topology

Q_HEADS=24
KV_HEADS=4
HEAD_DIM=256
ROTARY_DIM=64
ROPE_BASE=10_000_000
MAX_NATIVE_CONTEXT=2048

def partial_rope(x,position,*,dimension=ROTARY_DIM,base=ROPE_BASE):
    """Rotate the first 64 channels, preserving the tail."""
    import torch
    if x.ndim!=2 or x.shape[1]<dimension or dimension%2:
        raise GGUFWeightError("RoPE dimensions invalid")
    if type(position)!=int or position<0 or position>=MAX_NATIVE_CONTEXT:
        raise GGUFWeightError("native position outside bounded cache")
    half=dimension//2
    indices=torch.arange(half,dtype=torch.float32,device=x.device)
    angle=position*torch.pow(torch.tensor(float(base),device=x.device),-indices/half)
    co=torch.cos(angle)
    si=torch.sin(angle)
    a=x[:,:half]
    b=x[:,half:dimension]
    front=torch.cat((a*co-b*si,a*si+b*co),dim=1)
    return torch.cat((front,x[:,dimension:]),dim=1)

@dataclass(frozen=True)
class Qwen35AttentionCache:
    keys: object
    values: object

    @classmethod
    def empty(cls,device="cpu"):
        import torch
        shape=(0,KV_HEADS,HEAD_DIM)
        return cls(torch.empty(shape,dtype=torch.float32,device=device),
                   torch.empty(shape,dtype=torch.float32,device=device))

    @property
    def length(self):
        return self.keys.shape[0]

    def validate(self,device):
        import torch
        if (self.keys.ndim!=3 or self.keys.shape[1:]!=(KV_HEADS,HEAD_DIM)
            or self.values.shape!=self.keys.shape):
            raise GGUFWeightError("attention KV cache mismatch")
        if self.length>=MAX_NATIVE_CONTEXT:
            raise GGUFWeightError("QIN attention context allocation cap exceeded")
        if str(self.keys.device)!=str(device) or str(self.values.device)!=str(device):
            raise GGUFWeightError("attention KV cache device mismatch")
        require_finite(self.keys, "nonfinite attention cache")
        require_finite(self.values, "nonfinite attention cache")

def gqa_attention_step(q,k,v,gate,cache):
    """Causal GQA at the current token, with optional past KV cache."""
    import torch
    if (q.ndim!=2 or k.ndim!=2 or v.shape!=k.shape or gate.shape!=q.shape
        or q.shape[1]!=k.shape[1] or q.shape[0]%k.shape[0]
        or cache.keys.shape[1:]!=k.shape or cache.values.shape!=cache.keys.shape):
        raise GGUFWeightError("invalid GQA shapes")
    ratio=q.shape[0]//k.shape[0]
    keys=torch.cat((cache.keys,k.unsqueeze(0)),dim=0)
    values=torch.cat((cache.values,v.unsqueeze(0)),dim=0)
    all_heads=[]
    for head in range(q.shape[0]):
        group=head//ratio
        logits=torch.matmul(keys[:,group,:],q[head])/math.sqrt(q.shape[1])
        probabilities=torch.softmax(logits.float(),dim=0)
        context=torch.matmul(probabilities,values[:,group,:])
        all_heads.append(context*torch.sigmoid(gate[head]))
    output=torch.stack(all_heads,dim=0)
    return output,Qwen35AttentionCache(keys,values)

class Qwen35NativeAttentionBlock:
    def __init__(self,checkpoint=None):
        if checkpoint is None:
            checkpoint=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
        self.model=Qwen35NativeFFN(checkpoint)
        self.gguf=self.model.gguf
        self.topology=Qwen35Topology()

    def _vector(self,name,size,device):
        import torch
        import numpy as np
        spec=self.gguf.tensors.get(name)
        if spec is None or spec.dims!=(size,) or spec.ggml_type!=0:
            raise GGUFWeightError("missing Qwen35 real FP32 norm vector "+name)
        if self.model.weight_memory is not None:
            return self.model.weight_memory.tensor(name,device=device)
        raw=self.gguf._read(self.gguf.data_start+spec.offset,size*4)
        return torch.from_numpy(
            np.frombuffer(raw,dtype="<f4").copy()
        ).to(device)

    def attention_step(self,hidden,cache,layer=3,*,device="cpu"):
        import torch
        if self.topology.block_kind(layer)!="causal_attention":
            raise GGUFWeightError("Qwen35 attention called on non-attention block")
        x=torch.as_tensor(hidden,dtype=torch.float32,device=device)
        if x.shape!=(MODEL_WIDTH,):
            raise GGUFWeightError("Qwen35 attention expects finite width-5120 vector")
        require_finite(x, "Qwen35 attention expects finite width-5120 vector")
        cache.validate(x.device)
        root=f"blk.{layer}."
        norm=self._vector(root+"attn_norm.weight",MODEL_WIDTH,device)
        pre=qwen35_rmsnorm(x,norm)
        joint=self.model.projection(root+"attn_q.weight",pre,device=device)
        q_and_gate=joint.reshape(Q_HEADS,2,HEAD_DIM)
        q=q_and_gate[:,0,:]
        gate=q_and_gate[:,1,:]
        k=self.model.projection(root+"attn_k.weight",pre,device=device).reshape(KV_HEADS,HEAD_DIM)
        v=self.model.projection(root+"attn_v.weight",pre,device=device).reshape(KV_HEADS,HEAD_DIM)
        qweight=self._vector(root+"attn_q_norm.weight",HEAD_DIM,device)
        kweight=self._vector(root+"attn_k_norm.weight",HEAD_DIM,device)
        q=q*torch.rsqrt(q.square().mean(dim=1,keepdim=True)+RMS_EPS)*qweight
        k=k*torch.rsqrt(k.square().mean(dim=1,keepdim=True)+RMS_EPS)*kweight
        q=partial_rope(q,cache.length)
        k=partial_rope(k,cache.length)
        context,newcache=gqa_attention_step(q,k,v,gate,cache)
        z=self.model.projection(root+"attn_output.weight",context.reshape(-1),device=device)
        output=x+z
        require_finite(output, "nonfinite real pretrained full attention")
        return output,newcache

    def forward_step(self,hidden,cache,layer=3,*,device="cpu"):
        attention_out,updated=self.attention_step(hidden,cache,layer,device=device)
        return self.model.forward(attention_out,layer,device=device),updated

    def forward_batch(self,hidden,cache,layer=3,*,device="cpu"):
        """Share projection windows while inserting causal K/V rows in order."""
        import torch
        if self.topology.block_kind(layer)!="causal_attention":
            raise GGUFWeightError("Qwen35 attention called on non-attention block")
        x=qwen35_batch_hidden(hidden,device=device)
        cache.validate(x.device)
        if cache.length+x.shape[0]>MAX_NATIVE_CONTEXT:
            raise GGUFWeightError("QIN attention context allocation cap exceeded")
        root=f"blk.{layer}."
        norm=self._vector(root+"attn_norm.weight",MODEL_WIDTH,device)
        pre=torch.stack([qwen35_rmsnorm(row,norm) for row in x],dim=0)
        joint=self.model.projection_batch(root+"attn_q.weight",pre,device=device)
        keys=self.model.projection_batch(root+"attn_k.weight",pre,device=device)
        values=self.model.projection_batch(root+"attn_v.weight",pre,device=device)
        qweight=self._vector(root+"attn_q_norm.weight",HEAD_DIM,device)
        kweight=self._vector(root+"attn_k_norm.weight",HEAD_DIM,device)
        current=cache
        contexts=[]
        for index in range(x.shape[0]):
            if index:
                current.validate(x.device)
            q_and_gate=joint[index].reshape(Q_HEADS,2,HEAD_DIM)
            q=q_and_gate[:,0,:]
            gate=q_and_gate[:,1,:]
            k=keys[index].reshape(KV_HEADS,HEAD_DIM)
            v=values[index].reshape(KV_HEADS,HEAD_DIM)
            q=q*torch.rsqrt(q.square().mean(dim=1,keepdim=True)+RMS_EPS)*qweight
            k=k*torch.rsqrt(k.square().mean(dim=1,keepdim=True)+RMS_EPS)*kweight
            q=partial_rope(q,current.length)
            k=partial_rope(k,current.length)
            context,current=gqa_attention_step(q,k,v,gate,current)
            contexts.append(context.reshape(-1))
        projected=self.model.projection_batch(root+"attn_output.weight",torch.stack(contexts),device=device)
        output=torch.stack([x[index]+projected[index] for index in range(x.shape[0])],dim=0)
        require_finite(output, "nonfinite real pretrained full attention")
        return self.model.forward_batch(output,layer,device=device),current

