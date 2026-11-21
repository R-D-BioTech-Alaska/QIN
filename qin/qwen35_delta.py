"""QIN-native one-token Qwen3.8 Gated DeltaNet + pretrained SwiGLU block.

Implements the 48 recurrent (linear attention) layers' single-token
mathematical components with explicit state, using staged real GGUF weights.
Initial state is zero (beginning of sequence), then can be carried forward.

Per-layer output: pre-attn RMSNorm -> QKV, causal depthwise conv, recurrent
delta update, gated RMSNorm, output projection -> residual -> pretrained FFN.

The surrounding decoder supplies a shared memory-managed weight provider.
The streamed implementation remains available for numerical comparisons.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math

from .gguf_native import NativeGGUF,GGUFWeightError
from .validation import require_finite, require_true
from .qwen35_ffn import Qwen35NativeFFN,qwen35_rmsnorm,MODEL_WIDTH,RMS_EPS
from .qwen35_ffn import qwen35_batch_hidden
from .qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from .qwen35_topology import Qwen35Topology

HEADS_K=16
HEADS_V=48
HEAD_WIDTH=128
INNER_WIDTH=6144
CONV_WIDTH=10240
CONV_KERNEL=4

@dataclass
class Qwen35DeltaState:
    """Explicit state for one recurrent Qwen3.8 layer/sequence."""
    conv: object
    memory: object

    @classmethod
    def zero(cls,device="cpu"):
        import torch
        return cls(
            conv=torch.zeros((CONV_KERNEL-1,CONV_WIDTH),
                             dtype=torch.float32,device=device),
            memory=torch.zeros((HEADS_V,HEAD_WIDTH,HEAD_WIDTH),
                               dtype=torch.float32,device=device)
        )
    def validate(self,device):
        import torch
        if self.conv.shape!=(3,10240) or self.memory.shape!=(48,128,128):
            raise GGUFWeightError("qwen35 delta state shape mismatch")
        if str(self.conv.device)!=str(device) or str(self.memory.device)!=str(device):
            raise GGUFWeightError("qwen35 delta state device mismatch")
        require_finite(self.conv, "nonfinite delta memory")
        require_finite(self.memory, "nonfinite delta memory")

def delta_rule_step(q,k,v,beta,decay,memory):
    """Per-head gated delta recurrence with explicit outer-product update.

    Shapes: q,k,v [H,D], beta,decay [H], memory [H,D,D].
    The normalized q/k vectors are inputs. The caller handles normalization.
    """
    import torch
    if (q.shape!=k.shape or q.shape!=v.shape or q.ndim!=2
        or beta.shape!=(q.shape[0],)
        or decay.shape!=(q.shape[0],)
        or memory.shape!=(q.shape[0],q.shape[1],q.shape[1])):
        raise GGUFWeightError("delta recurrence shapes mismatch")
    s=memory*decay[:,None,None]
    prediction=torch.einsum("hkv,hk->hv",s,k)
    corrected=beta[:,None]*(v-prediction)
    s=s+k[:,:,None]*corrected[:,None,:]
    result=torch.einsum("hkv,hk->hv",s,q)/math.sqrt(q.shape[1])
    return result,s

def map_recurrent_qk_to_value_heads(q,k,value_heads=HEADS_V):
    """Map recurrent query/key heads by the GGML GatedDeltaNet contract.

    The independent llama.cpp CUDA implementation indexes q/k with
    fastmodulo(h_idx, neqk1_magic): head_index % qk_head_count.
    This is cyclic repetition, NOT consecutive repeat_interleave.
    """
    import torch
    if q.ndim!=2 or k.shape!=q.shape or q.shape[0]<1 or value_heads%q.shape[0]:
        raise GGUFWeightError("invalid recurrent head-mapping dimensions")
    indices=torch.arange(value_heads,device=q.device)%q.shape[0]
    return q.index_select(0,indices),k.index_select(0,indices)

def gdn_l2_norm(x,eps=RMS_EPS):
    """Qwen GDN normalization: x / sqrt(sum(x*x) + eps).

    Unlike torch.normalize's minimum-norm clamp, epsilon is inside the
    squared norm. This follows the checkpoint's GDN normalization contract.
    """
    import torch
    return x*torch.rsqrt(x.square().sum(dim=-1,keepdim=True)+eps)

def causal_depthwise_step(qkv,weights,conv_state):
    """One-token causal depthwise convolution, oldest to newest."""
    import torch
    if qkv.shape!=(CONV_WIDTH,) or weights.shape!=(CONV_WIDTH,CONV_KERNEL) or conv_state.shape!=(3,CONV_WIDTH):
        raise GGUFWeightError("invalid depthwise causal conv dimensions")
    history=torch.cat((conv_state,qkv.unsqueeze(0)),dim=0)
    raw=torch.sum(history.transpose(0,1)*weights,dim=1)
    next_history=history[1:,:].contiguous()
    return torch.nn.functional.silu(raw),next_history

class Qwen35NativeDeltaBlock:
    def __init__(self,checkpoint=None):
        import torch
        if checkpoint is None:
            checkpoint=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
        self.checkpoint=Path(checkpoint)
        self.base=Qwen35NativeFFN(self.checkpoint)
        self.reader=self.base.gguf
        self.topology=Qwen35Topology()
        if self.reader.metadata.get("general.architecture")!="qwen35":
            raise GGUFWeightError("not Qwen3.8 GGUF")
    def vector(self,name,size,*,device="cpu"):
        import torch
        import numpy as np
        spec=self.reader.tensors.get(name)
        if spec is None or tuple(spec.dims)!=(size,) or spec.ggml_type!=0:
            raise GGUFWeightError("missing real qwen35 F32 vector "+name)
        if self.base.weight_memory is not None:
            return self.base.weight_memory.tensor(name,device=device)
        start=self.reader.data_start+spec.offset
        values=np.frombuffer(self.reader._read(start,size*4),dtype="<f4").copy()
        result=torch.from_numpy(values).to(device)
        require_finite(result, "nonfinite pretrained parameter vector")
        return result
    def conv_weights(self,layer,*,device="cpu"):
        import torch
        import numpy as np
        name=f"blk.{layer}.ssm_conv1d.weight"
        spec=self.reader.tensors.get(name)
        if spec is None or spec.dims!=(4,10240) or spec.ggml_type!=0:
            raise GGUFWeightError("Qwen35 conv kernel absent/mismatched")
        if self.base.weight_memory is not None:
            return self.base.weight_memory.tensor(name,device=device)
        raw=self.reader._read(self.reader.data_start+spec.offset,4*10240*4)
        weights=torch.from_numpy(
            np.frombuffer(raw,dtype="<f4").copy().reshape(10240,4)
        ).to(device)
        return weights
    def attention_step(self,hidden,state,layer=0,*,device="cpu"):
        import torch
        import torch.nn.functional as F
        if self.topology.block_kind(layer)!="gated_deltanet":
            raise GGUFWeightError("use Gated DeltaNet only on recurrent layers")
        vec=torch.as_tensor(hidden,dtype=torch.float32,device=device)
        if vec.shape!=(5120,):
            raise GGUFWeightError("Qwen35 recurrent block expects finite 5120-vector")
        require_finite(vec, "Qwen35 recurrent block expects finite 5120-vector")
        state.validate(vec.device)
        root=f"blk.{layer}."
        norm=self.vector(root+"attn_norm.weight",MODEL_WIDTH,device=device)
        pre=qwen35_rmsnorm(vec,norm)
        qkv=self.base.projection(root+"attn_qkv.weight",pre,device=device)
        z=self.base.projection(root+"attn_gate.weight",pre,device=device)
        alpha=self.base.projection(root+"ssm_alpha.weight",pre,device=device)
        beta=self.base.projection(root+"ssm_beta.weight",pre,device=device)
        A=self.vector(root+"ssm_a",HEADS_V,device=device)
        dt=self.vector(root+"ssm_dt.bias",HEADS_V,device=device)
        g=torch.exp(F.softplus(alpha+dt)*A)
        beta=torch.sigmoid(beta)
        require_true((g>=0).all(), "invalid decay factors")
        require_finite(g, "invalid decay factors")
        conv=self.conv_weights(layer,device=device)
        mixed,new_conv=causal_depthwise_step(qkv,conv,state.conv)
        # GGUF Q and K have 16 heads; 48 V heads reuse them cyclically.
        # llama.cpp CUDA reference: iq1 = h_idx % neqk1.
        raw_q=mixed[:2048].reshape(HEADS_K,HEAD_WIDTH)
        raw_k=mixed[2048:4096].reshape(HEADS_K,HEAD_WIDTH)
        v=mixed[4096:].reshape(HEADS_V,HEAD_WIDTH)
        q=gdn_l2_norm(raw_q)
        k=gdn_l2_norm(raw_k)
        q,k=map_recurrent_qk_to_value_heads(q,k,HEADS_V)
        result,new_memory=delta_rule_step(q,k,v,beta,g,state.memory)
        norm_v=self.vector(root+"ssm_norm.weight",HEAD_WIDTH,device=device)
        normalized=result*torch.rsqrt(result.square().mean(dim=-1,keepdim=True)+RMS_EPS)*norm_v
        gated=normalized*F.silu(z.reshape(HEADS_V,HEAD_WIDTH))
        out=self.base.projection(root+"ssm_out.weight",gated.reshape(-1),device=device)
        after_attention=vec+out
        return after_attention,Qwen35DeltaState(new_conv,new_memory)
    def forward_step(self,hidden,state,layer=0,*,device="cpu"):
        after_attention,next_state=self.attention_step(hidden,state,layer,device=device)
        out=self.base.forward(after_attention,layer,device=device)
        return out,next_state

    def forward_batch(self,hidden,state,layer=0,*,device="cpu"):
        """Batch independent projections, then advance the original recurrence."""
        import torch
        import torch.nn.functional as F
        if self.topology.block_kind(layer)!="gated_deltanet":
            raise GGUFWeightError("use Gated DeltaNet only on recurrent layers")
        x=qwen35_batch_hidden(hidden,device=device)
        state.validate(x.device)
        root=f"blk.{layer}."
        norm=self.vector(root+"attn_norm.weight",MODEL_WIDTH,device=device)
        pre=torch.stack([qwen35_rmsnorm(row,norm) for row in x],dim=0)
        qkv=self.base.projection_batch(root+"attn_qkv.weight",pre,device=device)
        z=self.base.projection_batch(root+"attn_gate.weight",pre,device=device)
        alpha=self.base.projection_batch(root+"ssm_alpha.weight",pre,device=device)
        beta=self.base.projection_batch(root+"ssm_beta.weight",pre,device=device)
        A=self.vector(root+"ssm_a",HEADS_V,device=device)
        dt=self.vector(root+"ssm_dt.bias",HEADS_V,device=device)
        conv=self.conv_weights(layer,device=device)
        norm_v=self.vector(root+"ssm_norm.weight",HEAD_WIDTH,device=device)
        current=state
        gated_rows=[]
        for index in range(x.shape[0]):
            if index:
                current.validate(x.device)
            g=torch.exp(F.softplus(alpha[index]+dt)*A)
            beta_row=torch.sigmoid(beta[index])
            require_true((g>=0).all(), "invalid decay factors")
            require_finite(g, "invalid decay factors")
            mixed,new_conv=causal_depthwise_step(qkv[index],conv,current.conv)
            raw_q=mixed[:2048].reshape(HEADS_K,HEAD_WIDTH)
            raw_k=mixed[2048:4096].reshape(HEADS_K,HEAD_WIDTH)
            v=mixed[4096:].reshape(HEADS_V,HEAD_WIDTH)
            q=gdn_l2_norm(raw_q)
            k=gdn_l2_norm(raw_k)
            q,k=map_recurrent_qk_to_value_heads(q,k,HEADS_V)
            result,new_memory=delta_rule_step(q,k,v,beta_row,g,current.memory)
            normalized=result*torch.rsqrt(result.square().mean(dim=-1,keepdim=True)+RMS_EPS)*norm_v
            gated=normalized*F.silu(z[index].reshape(HEADS_V,HEAD_WIDTH))
            gated_rows.append(gated.reshape(-1))
            current=Qwen35DeltaState(new_conv,new_memory)
        projected=self.base.projection_batch(root+"ssm_out.weight",torch.stack(gated_rows),device=device)
        after_attention=torch.stack([x[index]+projected[index] for index in range(x.shape[0])],dim=0)
        output=self.base.forward_batch(after_attention,layer,device=device)
        current.validate(x.device)
        return output,current

