"""Gated DeltaNet mathematical correctness and model metadata gates."""
import pytest
torch=pytest.importorskip("torch")
from qin.qwen35_delta import (
    delta_rule_step,causal_depthwise_step,map_recurrent_qk_to_value_heads,Qwen35DeltaState,
    Qwen35NativeDeltaBlock
)
from qin.gguf_native import GGUFWeightError
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS

def test_delta_rule_matches_independent_per_head_python_loop():
    torch.manual_seed(971)
    q=torch.randn(3,4,dtype=torch.float64)
    k=torch.randn(3,4,dtype=torch.float64)
    v=torch.randn(3,4,dtype=torch.float64)
    beta=torch.sigmoid(torch.randn(3,dtype=torch.float64))
    decay=torch.sigmoid(torch.randn(3,dtype=torch.float64))
    memory=torch.randn(3,4,4,dtype=torch.float64)
    result,updated=delta_rule_step(q,k,v,beta,decay,memory)
    ys=[];states=[]
    for h in range(3):
        s=memory[h]*decay[h]
        prediction=s.T@k[h]
        correction=beta[h]*(v[h]-prediction)
        s=s+torch.outer(k[h],correction)
        y=s.T@q[h]/2.
        ys.append(y);states.append(s)
    torch.testing.assert_close(result,torch.stack(ys),atol=1.e-12,rtol=1.e-12)
    torch.testing.assert_close(updated,torch.stack(states),atol=1.e-12,rtol=1.e-12)

def test_first_token_causal_conv_uses_latest_slot():
    x=torch.linspace(-1,1,10240)
    weights=torch.zeros(10240,4)
    weights[:,3]=2.
    conv=torch.zeros(3,10240)
    result,next_conv=causal_depthwise_step(x,weights,conv)
    torch.testing.assert_close(result,torch.nn.functional.silu(2*x))
    assert torch.allclose(next_conv[-1],x)
    assert torch.count_nonzero(next_conv[:2])==0
    weights[:,2]=.5
    y=torch.linspace(1,-1,10240)
    second,_=causal_depthwise_step(y,weights,next_conv)
    torch.testing.assert_close(second,torch.nn.functional.silu(.5*x+2*y))

def test_recurrent_head_mapping_matches_llama_cuda_modulo_contract():
    # GGML CUDA q_t/k_t selects iq1=fastmodulo(h_idx, neqk1_magic).
    # A wrong repeat_interleave(3) would map head 1 to qk group 0;
    # the reference requires group 1.
    import torch
    q=torch.arange(16,dtype=torch.float64).view(16,1).repeat(1,128)
    k=(100+torch.arange(16,dtype=torch.float64)).view(16,1).repeat(1,128)
    full_q,full_k=map_recurrent_qk_to_value_heads(q,k,48)
    expected=[i%16 for i in range(48)]
    assert full_q.shape==(48,128)
    assert full_k.shape==(48,128)
    assert full_q[:,0].tolist()==expected
    assert full_k[:,0].tolist()==[100+i for i in expected]
    assert full_q[1,0]==1  # regression gate against 3x interleaved
    assert full_q[16,0]==0
    assert full_q[32,0]==0

def test_recurrent_state_shape_and_device_gate():
    state=Qwen35DeltaState.zero()
    state.validate(torch.device("cpu"))
    state.memory[0,0,0]=float("nan")
    with pytest.raises(GGUFWeightError):
        state.validate(torch.device("cpu"))

def test_actual_qwen35_first_layer_specs_when_staged():
    file=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
    if not file.is_file():
        pytest.skip("local real model staged only on the owner workstation")
    block=Qwen35NativeDeltaBlock(file)
    assert block.topology.block_kind(0)=="gated_deltanet"
    assert block.reader.tensors["blk.0.attn_qkv.weight"].dims==(5120,10240)
    assert block.reader.tensors["blk.0.ssm_conv1d.weight"].dims==(4,10240)
    assert block.reader.tensors["blk.0.ssm_a"].dims==(48,)
    assert block.reader.tensors["blk.0.ssm_norm.weight"].dims==(128,)
    with pytest.raises(GGUFWeightError):
        block.attention_step(torch.zeros(5120),Qwen35DeltaState.zero(),layer=3)
