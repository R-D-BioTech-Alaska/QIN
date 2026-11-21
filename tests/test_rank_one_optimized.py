"""Regression tests for QIN's optimized rank-one contraction.

Keep the independent dense reference small and keep higher-rank fallback intact.
"""
import pytest
torch=pytest.importorskip("torch")
from qin.subbit import SubBitOperator

def _kron_reference(factors):
    result=factors[0]
    for factor in factors[1:]:
        result=torch.kron(result,factor)
    return result

def test_rank_one_forward_batched_matches_dense_reference():
    factors=[
        torch.tensor([[1.0+0.01*i,0.1],[-0.2,1.1-0.01*i]],dtype=torch.float64)
        for i in range(4)
    ]
    op=SubBitOperator.from_kron(factors)
    dense=_kron_reference(factors)
    x=torch.linspace(-0.6,0.7,16,dtype=torch.float64)
    batch=torch.stack([x,1.3*x,-0.7*x])
    assert torch.allclose(op.matvec(x),dense@x,atol=1.e-12,rtol=1.e-12)
    assert torch.allclose(op.matvec(batch),batch@dense.T,atol=1.e-12,rtol=1.e-12)

def test_rank_one_backward_preserves_factor_gradients():
    factors=[
        torch.nn.Parameter(torch.tensor(
            [[0.9+0.01*i,0.06],[-0.04,1.03-0.01*i]],dtype=torch.float64))
        for i in range(4)
    ]
    op=SubBitOperator.from_kron(factors)
    x=torch.linspace(-0.6,0.4,16,dtype=torch.float64)
    optimized=op.matvec(x).square().sum()
    new_grads=torch.autograd.grad(optimized,factors,retain_graph=True)
    reference=(_kron_reference(factors)@x).square().sum()
    ref_grads=torch.autograd.grad(reference,factors)
    assert torch.allclose(optimized,reference,atol=1.e-12,rtol=1.e-12)
    for computed,ref in zip(new_grads,ref_grads):
        assert torch.allclose(computed,ref,atol=1.e-11,rtol=1.e-11)

def test_higher_rank_mpo_uses_general_path_without_regression():
    torch.manual_seed(41)
    a=torch.randn(1,2,2,2,dtype=torch.float64)
    b=torch.randn(2,2,2,1,dtype=torch.float64)
    op=SubBitOperator([a,b])
    x=torch.randn(4,dtype=torch.float64)
    assert torch.allclose(op.matvec(x),op.dense()@x,atol=1.e-12,rtol=1.e-12)
    xb=torch.stack([x,2*x])
    assert torch.allclose(op.matvec(xb),xb@op.dense().T,atol=1.e-12,rtol=1.e-12)

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA hardware not available")
def test_cuda_fast_rank_one_matches_dense_reference():
    device="cuda"
    factors=[
        torch.tensor([[1.0,0.02],[0.01,1.0-0.004*i]],device=device,dtype=torch.float32)
        for i in range(8)
    ]
    op=SubBitOperator.from_kron(factors)
    x=torch.randn(256,device=device,dtype=torch.float32)
    ref=_kron_reference(factors)@x
    actual=op.matvec(x)
    assert torch.allclose(ref,actual,atol=5.e-5,rtol=1.e-5)
