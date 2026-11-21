"""QIN's bounded native Qwen3.8 text-decoder integration harness.

Staged GGUF: exact abliterated 27B qwen35 model. The harness joins
token embeddings, 48 recurrent Gated DeltaNet layers, 16 full-attention
layers, real pretrained SwiGLU FFNs, final RMSNorm, and output logits.

Performance is intentionally research-grade: selected matrices are read
and dequantized anew per invocation. No Ollama inference is used.

Scientific limitation: CPU/CUDA component parity does NOT imply reference
token/logit parity; qwen35 recurrent and RoPE behavior still need an
independent same-weight reference comparison before calling this a
certified native language model.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from .gguf_native import GGUFWeightError
from .qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from .qwen35_ffn import qwen35_rmsnorm,MODEL_WIDTH
from .qwen35_delta import Qwen35DeltaState,Qwen35NativeDeltaBlock
from .qwen35_attention import Qwen35AttentionCache,Qwen35NativeAttentionBlock
from .qwen35_topology import Qwen35Topology

LANGUAGE_BLOCKS=64

@dataclass
class Qwen35NativeTextState:
    layers: list
    position: int=0

class Qwen35NativeTextDecoder:
    def __init__(self,checkpoint=None,*,device="cpu",block_rows=256):
        import torch
        if device not in ("cpu","cuda"):
            raise GGUFWeightError("QIN text decoder supports cpu/cuda only")
        if device=="cuda" and not torch.cuda.is_available():
            raise GGUFWeightError("no CUDA device")
        self.device=device
        self.checkpoint=Path(checkpoint or (
            STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])))
        self.delta=Qwen35NativeDeltaBlock(self.checkpoint)
        self.attention=Qwen35NativeAttentionBlock(self.checkpoint)
        self.reader=self.delta.base.matrices
        self.topology=Qwen35Topology()
        if not 1<=block_rows<=512:
            raise GGUFWeightError("invalid bounded matrix-row window")
        self.block_rows=block_rows
        info=self.reader.tensor_info("token_embd.weight")
        output=self.reader.tensor_info("output.weight")
        if info["input_width"]!=MODEL_WIDTH or output["input_width"]!=MODEL_WIDTH:
            raise GGUFWeightError("Qwen35 embedding/output head dimensional mismatch")
        if info["output_width"]!=output["output_width"]:
            raise GGUFWeightError("input vocab and output vocab differ")
        self.vocab_size=info["output_width"]

    def new_state(self):
        result=[]
        for layer in range(LANGUAGE_BLOCKS):
            kind=self.topology.block_kind(layer)
            if kind=="gated_deltanet":
                result.append(Qwen35DeltaState.zero(self.device))
            elif kind=="causal_attention":
                result.append(Qwen35AttentionCache.empty(self.device))
            else:
                raise GGUFWeightError("invalid main transformer block type")
        return Qwen35NativeTextState(result)

    def embed_token(self,token_id):
        import torch
        if type(token_id)!=int or not 0<=token_id<self.vocab_size:
            raise GGUFWeightError("token ID outside Qwen35 vocabulary")
        row=self.reader.rows("token_embd.weight",start=token_id,count=1)[0]
        v=torch.from_numpy(row).to(self.device)
        if v.shape!=(MODEL_WIDTH,) or not bool(torch.isfinite(v).all()):
            raise GGUFWeightError("invalid pretrained token embedding")
        return v

    def logits(self,hidden):
        """Read and multiply the full real GGUF output projection in chunks."""
        import torch
        x=torch.as_tensor(hidden,dtype=torch.float32,device=self.device)
        if x.shape!=(MODEL_WIDTH,):
            raise GGUFWeightError("invalid hidden for output logits")
        norm=self.delta.vector("output_norm.weight",MODEL_WIDTH,device=self.device)
        x=qwen35_rmsnorm(x,norm)
        return self.delta.base.projection(
            "output.weight",x,device=self.device,block_rows=self.block_rows)

    def forward_token(self,token_id,state=None,*,max_layers=LANGUAGE_BLOCKS,
                      on_block=None,include_logits=True):
        """Process one token, optionally bounded to an initial block prefix.

        For max_layers less than 64 this is a component probe only: logits
        are not produced, and the returned states are not a full decoder run.
        """
        if type(max_layers)!=int or not 1<=max_layers<=LANGUAGE_BLOCKS:
            raise GGUFWeightError("requested block prefix invalid")
        if state is None:
            state=self.new_state()
        if not isinstance(state,Qwen35NativeTextState) or len(state.layers)!=LANGUAGE_BLOCKS:
            raise GGUFWeightError("invalid native Qwen35 layer state")
        x=self.embed_token(token_id)
        updates=list(state.layers)
        for layer in range(max_layers):
            kind=self.topology.block_kind(layer)
            if kind=="gated_deltanet":
                x,updated=self.delta.forward_step(
                    x,updates[layer],layer,device=self.device)
            else:
                x,updated=self.attention.forward_step(
                    x,updates[layer],layer,device=self.device)
            updates[layer]=updated
            if on_block is not None:
                on_block(layer,x,kind)
        if max_layers<LANGUAGE_BLOCKS:
            return x,Qwen35NativeTextState(updates,state.position),None
        output_logits=self.logits(x) if include_logits else None
        return x,Qwen35NativeTextState(updates,state.position+1),output_logits
