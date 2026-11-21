import math
import pytest
from qin.subbit import SubBitOperator,SubBitError,compress_dense_mpo
from qin.tripair import TripairProgram,TripairRoutingHead
from qin.lexical_subbit import byte_to_trits,trits_to_byte,encode_bytes,tripair_slices,LexicalSubBitError
from qin.structured_moe import StructuredExpert,TripairSubBitBank,routed_structured_moe

def test_trillion_coefficients_without_dense():
    import torch
    op=SubBitOperator.from_kron([torch.eye(2,dtype=torch.float64)]*20)
    assert op.virtual_coefficients==1099511627776
    assert op.stored_scalars==80
    assert op.coefficient(42,42)==1
    assert op.coefficient(42,43)==0
    with pytest.raises(SubBitError):op.dense()

def test_rank_one_matches_dense_and_batched():
    import torch
    torch.manual_seed(10)
    matrices=[torch.randn(2,2,dtype=torch.float64) for _ in range(3)]
    op=SubBitOperator.from_kron(matrices)
    dense=matrices[0]
    for factor in matrices[1:]:dense=torch.kron(dense,factor)
    x=torch.randn(8,dtype=torch.float64)
    assert torch.allclose(op.dense(),dense,atol=1e-12)
    assert torch.allclose(op.matvec(x),dense@x,atol=1e-12)
    assert torch.allclose(op.matvec(torch.stack([x,2*x])),torch.stack([dense@x,2*(dense@x)]))

def test_nonseparable_mpo_and_autograd():
    import torch
    torch.manual_seed(2)
    a=torch.randn(1,2,2,2,dtype=torch.float64,requires_grad=True)
    b=torch.randn(2,2,2,1,dtype=torch.float64,requires_grad=True)
    op=SubBitOperator([a,b])
    x=torch.randn(4,dtype=torch.float64)
    assert torch.allclose(op.matvec(x),op.dense()@x,atol=1e-12)
    op.matvec(x).square().sum().backward()
    assert a.grad is not None and b.grad is not None

def test_full_dense_tt_svd_and_rank_rejection():
    import torch
    factor=torch.tensor([[1.,.3],[.2,.7]],dtype=torch.float64)
    reference=factor
    for _ in range(2):reference=torch.kron(reference,factor)
    op,receipt=compress_dense_mpo(reference,max_rank=2,tolerance=1e-10)
    assert receipt["full_tensor_verified"] and receipt["max_absolute_error"]<1e-10
    assert torch.allclose(op.dense(),reference,atol=1e-10)
    torch.manual_seed(19)
    with pytest.raises(SubBitError):compress_dense_mpo(torch.randn(8,8,dtype=torch.float64),max_rank=1,tolerance=1e-8)

def test_all_byte_trits_are_reversible():
    codes=[byte_to_trits(v) for v in range(256)]
    assert len(set(codes))==256
    assert [trits_to_byte(x) for x in codes]==list(range(256))
    with pytest.raises(LexicalSubBitError):trits_to_byte((1,1,1,1,1,0))

def test_three_byte_tripair_slices():
    raw=b"Brain!" + bytes([0,243,255])
    frame=encode_bytes(raw)
    assert frame.decode()==raw and len(frame.cells)==3
    for cell in frame.cells:
        slices=tripair_slices(cell)
        assert len(slices)==6 and sum(len(s.observables) for s in slices)==84
        assert all(s.normalization_error<1e-10 for s in slices)

def test_tripair_phase_and_neutral_routing():
    state=TripairProgram().evaluate((.25,.5,.75),(.33,.66,.99))
    ablation=TripairProgram(mode="phase_ablation").evaluate((.25,.5,.75),(.33,.66,.99))
    assert state.observables!=pytest.approx(ablation.observables)
    head=TripairRoutingHead([[1.]*14,[-1.]*14],gain=0)
    assert head.logits([.1,.2],state)==(.1,.2)

def test_bank_two_trillion_and_routed_matvec():
    import torch
    huge=SubBitOperator.from_kron([torch.eye(2,dtype=torch.float64)]*20)
    bank=TripairSubBitBank([huge,huge],TripairRoutingHead([[0.]*14,[0.]*14]))
    assert bank.virtual_coefficients==2199023255552
    assert bank.coefficient(0,42,42)==1
    assert bank.routing((0,0,0),(0,0,0),(0.,1.))[0][0]==1
    small=SubBitOperator.from_kron([torch.eye(2,dtype=torch.float64)]*2)
    scaled=SubBitOperator.from_kron([2*torch.eye(2,dtype=torch.float64)]*2)
    selectable=TripairSubBitBank([small,scaled],TripairRoutingHead([[0.]*14,[0.]*14]))
    x=torch.tensor([.1,.2,.3,.4],dtype=torch.float64)
    assert torch.allclose(selectable.matvec(x,(0,0,0),(0,0,0),(0.,1.)),4*x)

def test_qwen_shaped_moe_operator():
    import torch
    t=SubBitOperator.from_kron([torch.eye(2,dtype=torch.float64)]*2)
    expert=StructuredExpert(t,t,t,hidden=4,intermediate=2)
    x=torch.tensor([[.2,.3,.4,.5],[.3,.2,.1,.9]],dtype=torch.float64)
    expected=expert(x)
    ids=torch.tensor([[0],[0]])
    scores=torch.tensor([[1.],[1.]],dtype=torch.float64)
    got=routed_structured_moe(x,ids,scores,lambda layer,expert_idx:expert,0)
    assert torch.allclose(got,expected,atol=1e-12)


def test_recursive_unbounded_addresses_and_tripair_selection():
    from qin.recursive_subbit import RecursiveSubBitField,TripairRecursiveBank
    patterns=(((1.,.25),(.5,.97)),((1.,.2),(.1,1.03)))
    field=RecursiveSubBitField(patterns)
    assert field.report()["unbounded_address_queries"]
    assert field.coefficient(0,0)==1.
    assert field.coefficient(1<<4096,1<<4096)==pytest.approx(.97)
    for bits in (1,2,5,7):
        mpo=field.as_finite_mpo(bits)
        addresses=[0,1,1<<(bits-1),(1<<bits)-1]
        for r in addresses:
            for c in addresses:
                assert field.coefficient(r,c)==pytest.approx(mpo.coefficient(r,c).item(),rel=1e-12)
    other=RecursiveSubBitField([((1.,.1),(.3,1.1))])
    bank=TripairRecursiveBank([field,other],TripairRoutingHead([[0.]*14,[0.]*14]))
    result=bank.coefficient(1<<4096,1<<4096,(0,0,0),(0,0,0),(0.,1.))
    assert result["bank"]==1
    assert result["coefficient"]==pytest.approx(1.1)
