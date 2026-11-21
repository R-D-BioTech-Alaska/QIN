"""QIN's exact target topology tests."""
import pytest
from qin.qwen35_topology import Qwen35Topology,Qwen35TopologyError

def test_abliterated_qwen38_layout_is_64_language_plus_one_mtp():
    m=Qwen35Topology()
    kinds=[m.block_kind(i) for i in range(65)]
    assert kinds.count("gated_deltanet")==48
    assert kinds.count("causal_attention")==16
    assert kinds.count("auxiliary_mtp")==1
    assert kinds[:4]==["gated_deltanet"]*3+["causal_attention"]
    assert kinds[64]=="auxiliary_mtp"
    with pytest.raises(Qwen35TopologyError):m.block_kind(65)

def test_validate_complete_real_model_metadata():
    info={
        "general.architecture":"qwen35",
        "qwen35.block_count":65,
        "qwen35.embedding_length":5120,
        "qwen35.feed_forward_length":17408,
        "qwen35.attention.head_count":24,
        "qwen35.attention.head_count_kv":4,
        "qwen35.attention.key_length":256,
        "qwen35.rope.dimension_count":64,
        "qwen35.full_attention_interval":4,
        "qwen35.ssm.inner_size":6144,
        "qwen35.ssm.state_size":128,
        "qwen35.ssm.conv_kernel":4,
        "qwen35.ssm.group_count":16,
        "qwen35.ssm.time_step_rank":48,
    }
    topology=Qwen35Topology()
    assert topology.validate_ollama_metadata(info)
    info["qwen35.ssm.state_size"]=64
    with pytest.raises(Qwen35TopologyError):
        topology.validate_ollama_metadata(info)

def test_qwen35_is_not_moe_and_is_not_earlier_qwen4exp():
    r=Qwen35Topology().report()
    assert r["causal_attention_blocks"]==16
    assert r["gated_deltanet_blocks"]==48
    assert r["full_model_decoder_implemented"] is False
    assert r["pretrained_layer_parity_verified"] is False
