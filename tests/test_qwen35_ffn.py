"""Numerical and admission tests for QIN native Qwen3.8 SwiGLU FFN."""
import pytest
torch=pytest.importorskip("torch")
from qin.qwen35_ffn import qwen35_rmsnorm,swiglu,Qwen35NativeFFN
from qin.gguf_native import GGUFWeightError
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS

def test_rmsnorm_matches_independent_torch_reference():
    torch.manual_seed(13)
    x=torch.randn(32,dtype=torch.float32)
    gamma=torch.randn(32,dtype=torch.float32)
    expected=gamma*x/torch.sqrt((x*x).mean()+1.e-6)
    torch.testing.assert_close(qwen35_rmsnorm(x,gamma),expected,atol=1.e-6,rtol=1.e-6)

def test_swiglu_matches_independent_math_formula():
    torch.manual_seed(14)
    gate=torch.randn(128)
    up=torch.randn(128)
    expected=gate/(1+torch.exp(-gate))*up
    torch.testing.assert_close(swiglu(gate,up),expected,atol=1.e-6,rtol=1.e-6)

def test_ffn_rejects_invalid_norm_and_gate_shapes():
    with pytest.raises(GGUFWeightError):
        qwen35_rmsnorm(torch.ones(4),torch.ones(5))
    with pytest.raises(GGUFWeightError):
        swiglu(torch.ones(4),torch.ones(5))
    with pytest.raises(GGUFWeightError):
        qwen35_rmsnorm(torch.ones(4),torch.ones(4),eps=-1.)
    with pytest.raises(GGUFWeightError):
        qwen35_rmsnorm(torch.full((4,),float("nan")),torch.ones(4))

def test_staged_qwen35_ffn_tensor_shapes_and_layer_boundaries():
    main=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
    if not main.is_file():
        pytest.skip("real Qwen3.8 checkpoint staged only on authorized Windows machine")
    model=Qwen35NativeFFN(main)
    assert model.matrices.tensor_info("blk.0.ffn_gate.weight")["input_width"]==5120
    assert model.matrices.tensor_info("blk.0.ffn_gate.weight")["output_width"]==17408
    assert model.matrices.tensor_info("blk.0.ffn_down.weight")["input_width"]==17408
    assert model.matrices.tensor_info("blk.0.ffn_down.weight")["output_width"]==5120
    assert tuple(model.norm_vector("blk.0.post_attention_norm.weight").shape)==(5120,)
    with pytest.raises(GGUFWeightError):
        model.forward(torch.zeros(5120),layer=64)
    with pytest.raises(GGUFWeightError):
        model.forward(torch.zeros(5120),layer=0,block_rows=0)
