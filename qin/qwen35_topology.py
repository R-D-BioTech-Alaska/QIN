"""Verified qwen35 topology of the owner's abliterated Qwen3.8 27B model.

This maps the existing checkpoint's metadata to required inference components.
It is a topology/acceptance plan, not a weight decoder or a language runtime.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter

class Qwen35TopologyError(ValueError):
    pass

@dataclass(frozen=True)
class Qwen35Topology:
    total_blocks: int =65  # 64 text + optional MTP
    main_blocks: int =64
    hidden_width: int =5120
    ffn_width: int =17408
    query_heads: int =24
    kv_heads: int =4
    head_width: int =256
    rope_dimensions: int =64
    full_attention_interval: int =4
    ssm_inner_size: int =6144
    ssm_state_size: int =128
    ssm_conv_kernel: int =4
    ssm_group_count: int =16
    ssm_time_step_rank: int =48

    def block_kind(self, index: int)->str:
        if type(index)!=int or not 0<=index<self.total_blocks:
            raise Qwen35TopologyError("block index outside checkpoint")
        if index>=self.main_blocks:
            return "auxiliary_mtp"
        if (index+1)%self.full_attention_interval==0:
            return "causal_attention"
        return "gated_deltanet"

    def report(self):
        counts=Counter(self.block_kind(i) for i in range(self.total_blocks))
        return {
            "architecture":"qwen35",
            "main_blocks":self.main_blocks,
            "auxiliary_mtp_blocks":counts["auxiliary_mtp"],
            "gated_deltanet_blocks":counts["gated_deltanet"],
            "causal_attention_blocks":counts["causal_attention"],
            "hidden_width":self.hidden_width,
            "ffn_width":self.ffn_width,
            "query_heads":self.query_heads,
            "kv_heads":self.kv_heads,
            "head_width":self.head_width,
            "rope_dimensions":self.rope_dimensions,
            "ssm_inner_size":self.ssm_inner_size,
            "ssm_state_size":self.ssm_state_size,
            "ssm_conv_kernel":self.ssm_conv_kernel,
            "ssm_group_count":self.ssm_group_count,
            "ssm_time_step_rank":self.ssm_time_step_rank,
            "full_model_decoder_implemented":False,
            "pretrained_layer_parity_verified":False
        }

    def validate_ollama_metadata(self, metadata: dict)->bool:
        expected={
            "general.architecture":"qwen35",
            "qwen35.block_count":self.total_blocks,
            "qwen35.embedding_length":self.hidden_width,
            "qwen35.feed_forward_length":self.ffn_width,
            "qwen35.attention.head_count":self.query_heads,
            "qwen35.attention.head_count_kv":self.kv_heads,
            "qwen35.attention.key_length":self.head_width,
            "qwen35.rope.dimension_count":self.rope_dimensions,
            "qwen35.full_attention_interval":self.full_attention_interval,
            "qwen35.ssm.inner_size":self.ssm_inner_size,
            "qwen35.ssm.state_size":self.ssm_state_size,
            "qwen35.ssm.conv_kernel":self.ssm_conv_kernel,
            "qwen35.ssm.group_count":self.ssm_group_count,
            "qwen35.ssm.time_step_rank":self.ssm_time_step_rank
        }
        mismatches={k:(v,metadata.get(k)) for k,v in expected.items()
                    if metadata.get(k)!=v}
        if mismatches:raise Qwen35TopologyError("metadata mismatches: "+repr(mismatches))
        return True
