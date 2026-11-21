"""QIN Qwen3.8 full-attention branch: RoPE, GQA and cache tests."""
import pytest
torch=pytest.importorskip("torch")
from qin.qwen35_attention import (
    Qwen35AttentionCache,Qwen35NativeAttentionBlock,
    partial_rope,gqa_attention_step,MAX_NATIVE_CONTEXT
)
from qin.gguf_native import GGUFWeightError
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS

def test_partial_rope_position_zero_is_identity_and_tail_preserved():
    torch.manual_seed(42)
    x=torch.randn(3,256)
    torch.testing.assert_close(partial_rope(x,0),x,atol=1e-7,rtol=1e-7)
    p1=partial_rope(x,1)
    torch.testing.assert_close(p1[:,64:],x[:,64:])
    assert not torch.allclose(p1[:,:64],x[:,:64])
    torch.testing.assert_close(p1[:,:64].norm(dim=-1),x[:,:64].norm(dim=-1),atol=1e-5,rtol=1e-5)

def test_grouped_query_single_token_matches_sigmoid_gate_times_value():
    torch.manual_seed(7)
    q=torch.randn(4,4)
    k=torch.randn(2,4)
    v=torch.randn(2,4)
    gate=torch.randn(4,4)
    empty=Qwen35AttentionCache(torch.empty((0,2,4)),torch.empty((0,2,4)))
    result,cache=gqa_attention_step(q,k,v,gate,empty)
    expected=torch.stack([
        v[h//2]*torch.sigmoid(gate[h]) for h in range(4)
    ])
    torch.testing.assert_close(result,expected,atol=1e-7,rtol=1e-7)
    assert cache.length==1

def test_grouped_query_two_tokens_uses_both_keys_and_values():
    q=torch.ones(4,4)
    k0=torch.zeros(2,4)
    k1=torch.ones(2,4)
    v0=torch.zeros(2,4)
    v1=torch.ones(2,4)
    gate=torch.zeros(4,4)
    cache=Qwen35AttentionCache(k0.unsqueeze(0),v0.unsqueeze(0))
    result,updated=gqa_attention_step(q,k1,v1,gate,cache)
    softmax=torch.softmax(torch.tensor([0.,2.]),dim=0)[1]
    torch.testing.assert_close(result,torch.full((4,4),float(softmax)/2),atol=1e-6,rtol=1e-6)
    assert updated.length==2

def test_full_attention_cache_stays_bounded():
    cache=Qwen35AttentionCache.empty()
    cache.validate(torch.device("cpu"))
    invalid=Qwen35AttentionCache(torch.zeros(MAX_NATIVE_CONTEXT,4,256),
                                 torch.zeros(MAX_NATIVE_CONTEXT,4,256))
    with pytest.raises(GGUFWeightError):
        invalid.validate(torch.device("cpu"))

def test_real_staged_qwen35_layer3_metadata_when_available():
    file=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
    if not file.is_file():pytest.skip("real Qwen3.8 GGUF only on owner Windows machine")
    model=Qwen35NativeAttentionBlock(file)
    assert model.model.matrices.tensor_info("blk.3.attn_q.weight")["output_width"]==12288
    assert model.model.matrices.tensor_info("blk.3.attn_k.weight")["output_width"]==1024
    assert model.model.matrices.tensor_info("blk.3.attn_output.weight")["input_width"]==6144
    with pytest.raises(GGUFWeightError):
        model.attention_step(torch.zeros(5120),Qwen35AttentionCache.empty(),layer=0)
