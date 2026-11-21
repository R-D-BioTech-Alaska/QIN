"""Quality-gated SubBit adoption protects pretrained weights from bad codecs."""
import pytest
torch=pytest.importorskip("torch")
from qin.subbit import SubBitOperator,SubBitError
from qin.admission import admit_subbit_tensor

def test_accepts_exact_structured_tensor_without_expansion():
    factors=[
        torch.tensor([[1.0+.01*i,.05],[-.02,.93+.02*i]],dtype=torch.float64)
        for i in range(5)
    ]
    teacher=SubBitOperator.from_kron(factors).dense(max_bits=5)
    decision=admit_subbit_tensor(teacher,max_relative_l2_error=1.e-9,
        candidate_ranks=(1,2,4,8,16),min_scalar_reduction=1.1,max_bits=5)
    assert decision.accepted
    assert decision.operator.stored_scalars==20
    assert decision.evidence["trials"][0]["accepted"]
    assert torch.allclose(decision.operator.dense(max_bits=5),teacher,atol=1.e-10)

def test_rejects_random_dense_pretrained_like_matrix():
    torch.manual_seed(552)
    original=torch.randn(32,32,dtype=torch.float64)
    decision=admit_subbit_tensor(original,max_relative_l2_error=.05,
        candidate_ranks=(1,4,8,16),min_scalar_reduction=1.1,max_bits=5)
    assert not decision.accepted
    assert decision.selected=="dense"
    assert decision.operator is None
    assert len(decision.evidence["trials"])==4

def test_invalid_admission_controls_are_refused():
    x=torch.eye(8,dtype=torch.float64)
    with pytest.raises(SubBitError):
        admit_subbit_tensor(x,max_relative_l2_error=float("nan"))
    with pytest.raises(SubBitError):
        admit_subbit_tensor(x,min_scalar_reduction=.5)
    with pytest.raises(SubBitError):
        admit_subbit_tensor(x,candidate_ranks=(4,1))
