"""Gated DeltaNet mathematical correctness and model metadata gates."""
import pytest
torch=pytest.importorskip("torch")
from qin.qwen35_delta import (
    delta_rule_step,causal_depthwise_step,Qwen35DeltaState,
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
