"""QIN's bounded native Qwen3.8 text-decoder integration harness.

Staged GGUF: exact abliterated 27B qwen35 model. The harness joins
token embeddings, 48 recurrent Gated DeltaNet layers, 16 full-attention
layers, real pretrained SwiGLU FFNs, final RMSNorm, and output logits.

The memory_config option connects all model projections to one persistent
SSD/RAM/VRAM weight store. Without it, the original streamed reference path
is retained. No Ollama inference is used by either path.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from .gguf_native import GGUFWeightError
from .validation import require_finite, validate_cuda_before_return, validate_pending
from .qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from .qwen35_ffn import qwen35_rmsnorm,MODEL_WIDTH
from .qwen35_delta import Qwen35DeltaState,Qwen35NativeDeltaBlock
from .qwen35_attention import Qwen35AttentionCache,Qwen35NativeAttentionBlock
from .qwen35_topology import Qwen35Topology

LANGUAGE_BLOCKS=64
MAX_PREFILL_TOKENS=16


class QINPrefillCancelled(RuntimeError):
    """A bounded prompt chunk was discarded before publishing its state."""

@dataclass
class Qwen35NativeTextState:
    layers: list
    position: int=0
    checkpoint_key: tuple|None=None
    completed_layers: int=LANGUAGE_BLOCKS

class Qwen35NativeTextDecoder:
    def __init__(self,checkpoint=None,*,device="cpu",block_rows=256,
                 memory_config=None):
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
        stat=self.checkpoint.stat()
        self.checkpoint_key=(str(self.checkpoint.resolve()),stat.st_size,stat.st_mtime_ns)
        self.weight_memory=None
        if memory_config is not None:
            from .weight_memory import WeightMemory
            self.weight_memory=WeightMemory(self.reader,device=device,**memory_config)
            self.delta.base.weight_memory=self.weight_memory
            self.attention.model.weight_memory=self.weight_memory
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
        return Qwen35NativeTextState(result,checkpoint_key=self.checkpoint_key)

    def embed_token(self,token_id):
        import torch
        if type(token_id)!=int or not 0<=token_id<self.vocab_size:
            raise GGUFWeightError("token ID outside Qwen35 vocabulary")
        if self.weight_memory is not None:
            v=self.weight_memory.row("token_embd.weight",token_id,device=self.device)
        else:
            row=self.reader.rows("token_embd.weight",start=token_id,count=1)[0]
            v=torch.from_numpy(row).to(self.device)
        if v.shape!=(MODEL_WIDTH,):
            raise GGUFWeightError("invalid pretrained token embedding")
        require_finite(v, "invalid pretrained token embedding")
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

    @validate_cuda_before_return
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
        if state.checkpoint_key!=self.checkpoint_key:
            raise GGUFWeightError("decoder state belongs to a different checkpoint")
        if state.completed_layers!=LANGUAGE_BLOCKS:
            raise GGUFWeightError("a partial layer probe cannot resume as a complete sequence")
        if type(state.position)!=int or not 0<=state.position<2048:
            raise GGUFWeightError("sequence position exceeds the bounded context")
        for layer in range(LANGUAGE_BLOCKS):
            if self.topology.block_kind(layer)=="causal_attention":
                if state.layers[layer].length!=state.position:
                    raise GGUFWeightError("attention cache length differs from sequence position")
        if self.weight_memory is not None:
            begin_token=getattr(self.weight_memory,"begin_token",None)
            if callable(begin_token):
                begin_token()
            else:
                self.weight_memory.assert_source()  # Legacy reference/test providers.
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
                # Diagnostic callbacks retain the original validated boundary.
                validate_pending()
                on_block(layer,x,kind)
        if max_layers<LANGUAGE_BLOCKS:
            return x,Qwen35NativeTextState(updates,state.position,
                self.checkpoint_key,max_layers),None
        output_logits=self.logits(x) if include_logits else None
        return x,Qwen35NativeTextState(updates,state.position+1,
            self.checkpoint_key,LANGUAGE_BLOCKS),output_logits

    @validate_cuda_before_return
    def forward_tokens(self,token_ids,state=None,*,include_logits=True,
                       cancel=None,on_block=None):
        """Process at most 16 causal prompt tokens while sharing weight windows.

        Each layer consumes the complete bounded chunk before the next layer.
        Recurrent updates and KV insertion remain sequential within the layer;
        only independent packed-weight projections share their transfer. The
        existing single-token method remains the decode and reference path.
        No partial chunk state is published on cancellation or failure.
        """
        import torch
        if not isinstance(token_ids,(list,tuple)) or not 1<=len(token_ids)<=MAX_PREFILL_TOKENS:
            raise GGUFWeightError("prompt chunk must contain 1..16 token IDs")
        if any(type(token)!=int or not 0<=token<self.vocab_size for token in token_ids):
            raise GGUFWeightError("token ID outside Qwen35 vocabulary")
        if cancel is not None and not callable(cancel):
            raise GGUFWeightError("prompt cancellation must be callable")
        def check_cancel():
            if cancel is not None and cancel():
                raise QINPrefillCancelled("prompt processing cancelled at a layer boundary")
        check_cancel()
        if state is None:
            state=self.new_state()
        if not isinstance(state,Qwen35NativeTextState) or len(state.layers)!=LANGUAGE_BLOCKS:
            raise GGUFWeightError("invalid native Qwen35 layer state")
        if state.checkpoint_key!=self.checkpoint_key:
            raise GGUFWeightError("decoder state belongs to a different checkpoint")
        if state.completed_layers!=LANGUAGE_BLOCKS:
            raise GGUFWeightError("a partial layer probe cannot resume as a complete sequence")
        if type(state.position)!=int or state.position<0 or state.position+len(token_ids)>2048:
            raise GGUFWeightError("sequence position exceeds the bounded context")
        for layer in range(LANGUAGE_BLOCKS):
            if self.topology.block_kind(layer)=="causal_attention":
                if state.layers[layer].length!=state.position:
                    raise GGUFWeightError("attention cache length differs from sequence position")
        if self.weight_memory is not None:
            self.weight_memory.assert_source()
        x=torch.stack([self.embed_token(token) for token in token_ids])
        updates=list(state.layers)
        for layer in range(LANGUAGE_BLOCKS):
            check_cancel()
            # Refresh physical headroom at every layer because a chunk spans
            # several native tokens. All existing per-projection guards remain.
            if self.weight_memory is not None:
                begin_token=getattr(self.weight_memory,"begin_token",None)
                if callable(begin_token):
                    begin_token()
                else:
                    self.weight_memory.assert_source()
            kind=self.topology.block_kind(layer)
            block=self.delta if kind=="gated_deltanet" else self.attention
            x,updates[layer]=block.forward_batch(x,updates[layer],layer,device=self.device)
            if on_block is not None:
                validate_pending()
                on_block(layer,x,kind)
            check_cancel()
        output_logits=self.logits(x[-1]) if include_logits else None
        if self.weight_memory is not None:
            self.weight_memory.assert_source()
        check_cancel()
        return x[-1],Qwen35NativeTextState(updates,state.position+len(token_ids),
            self.checkpoint_key,LANGUAGE_BLOCKS),output_logits

    def close(self):
        if self.weight_memory is not None:
            self.weight_memory.close()

