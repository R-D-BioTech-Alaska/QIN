"""Synthetic structural checks; none establishes real learned-model fidelity."""
from copy import deepcopy
import json
import math

import pytest

from qin import learned_projection as learned
from qin.rectangular_subbit import RectangularSubBitOperator
from qin.structured_moe import TripairSubBitBank
from qin.subbit import SubBitError, SubBitOperator
from qin.tripair import TripairRoutingHead


INPUT_MODES = [5] + [2]*10
OUTPUT_MODES = [1]*6 + [3] + [2]*4


def core_shapes(input_modes, output_modes, rank):
    left = 1
    result = []
    for site, (input_mode, output_mode) in enumerate(zip(input_modes, output_modes)):
        right = 1 if site == len(input_modes)-1 else rank
        result.append([left, output_mode, input_mode, right])
        left = right
    return result


def rectangular_artifact(input_modes=(5, 2), output_modes=(3, 2), rank=2):
    shapes = core_shapes(input_modes, output_modes, rank)
    banks = [[dict(shape=shape, values=[(.03+bank*.01)*(1+i % 7)
              for i in range(math.prod(shape))]) for shape in shapes] for bank in range(2)]
    n_in, n_out = math.prod(input_modes), math.prod(output_modes)
    artifact = dict(schema=learned.SCHEMA, input_width=n_in, output_width=n_out,
        source=dict(checkpoint_file_name="synthetic-rectangular-fixture.gguf",
            checkpoint_size_bytes=4*n_in*n_out, checkpoint_mtime_ns=1,
            tensor_name="fixture.projection", tensor_offset=0, tensor_ggml_type=0,
            tensor_dims=[n_in, n_out], tensor_packed_bytes=4*n_in*n_out,
            tensor_packed_sha256="a"*64),
        candidate=dict(representation=learned.RECTANGULAR_REPRESENTATION,
            mode="full_phase", input_modes=list(input_modes), output_modes=list(output_modes),
            banks=banks, head=[[.01*i for i in range(14)], [-.01*i for i in range(14)]],
            biases=[.1, -.2], stored_scalars=2*sum(math.prod(s) for s in shapes)+30),
        limits=dict(max_relative_error=.02, max_absolute_error=.02))
    artifact["candidate_sha256"] = learned.candidate_digest(artifact)
    return artifact


def test_full_shape_parameter_accounting_requires_no_torch_or_padding():
    artifact = rectangular_artifact(INPUT_MODES, OUTPUT_MODES, rank=4)
    assert learned.validate_artifact(artifact) is artifact
    assert (artifact["input_width"], artifact["output_width"]) == (5120, 48)
    assert artifact["candidate"]["stored_scalars"] == 998
    assert sum(len(c["values"]) for c in artifact["candidate"]["banks"][0]) == 484
    assert 4*artifact["candidate"]["stored_scalars"] == 3992
    assert not learned.activation_qualified(artifact)
    assert not learned.model_qualified(artifact)
    assert artifact["limits"] == dict(max_relative_error=.02, max_absolute_error=.02)


@pytest.mark.parametrize("mutate", [
    lambda a: a["candidate"].update(representation="unknown"),
    lambda a: a["candidate"].update(bits=13),
    lambda a: a["candidate"].update(input_modes=[2, 5, 1]),
    lambda a: a["candidate"].update(output_modes=[2, 2]),
    lambda a: a["candidate"].update(input_modes=[True, 10]),
    lambda a: a["candidate"].update(input_modes=[0, 10]),
    lambda a: a["candidate"].update(output_modes=[17, 1]),
    lambda a: a["candidate"]["banks"][0][0].update(shape=[1, 2, 5, 2]),
    lambda a: a["candidate"]["banks"][0][1].update(shape=[3, 2, 2, 1]),
    lambda a: a["candidate"]["banks"][0][0]["values"].__setitem__(0, float("inf")),
    lambda a: a["candidate"].update(stored_scalars=1),
])
def test_rectangular_artifact_rejects_ambiguous_or_unbounded_layout(mutate):
    artifact = rectangular_artifact()
    mutate(artifact)
    with pytest.raises(learned.LearnedProjectionError):
        learned.validate_artifact(artifact)


def test_rectangular_json_roundtrip_and_shape_digest(tmp_path):
    artifact = rectangular_artifact()
    path = tmp_path / "synthetic_rectangular.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    assert learned.load_artifact(path) == artifact
    tampered = deepcopy(artifact)
    tampered["candidate"]["banks"][0][0]["values"][0] += .01
    with pytest.raises(learned.LearnedProjectionError, match="digest mismatch"):
        learned.validate_artifact(tampered)


def test_legacy_square_artifact_without_representation_is_unchanged():
    artifact = rectangular_artifact(input_modes=[2]*3, output_modes=[2]*3, rank=1)
    artifact["candidate"].pop("representation")
    artifact["candidate"].pop("input_modes")
    artifact["candidate"].pop("output_modes")
    artifact["candidate"]["bits"] = 3
    artifact["candidate_sha256"] = learned.candidate_digest(artifact)
    original_json = json.dumps(artifact, sort_keys=True)
    assert learned.validate_artifact(artifact) is artifact
    assert json.dumps(artifact, sort_keys=True) == original_json
    torch = pytest.importorskip("torch")
    loaded = learned.LearnedProjection(artifact)
    assert loaded.bits == 3
    assert all(type(op) is SubBitOperator for op in loaded.operators)
    assert loaded(torch.ones(8)).shape == (8,)


def test_rank_one_mixed_radix_matches_independent_kronecker_reference():
    torch = pytest.importorskip("torch")
    a = torch.tensor([[.2, .5, .8, -.1, .7]], dtype=torch.float64)
    b = torch.tensor([[.3, .1], [.4, .6], [.8, -.2]], dtype=torch.float64)
    c = torch.tensor([[.9], [.2]], dtype=torch.float64)
    op = RectangularSubBitOperator.from_kron([a, b, c])
    dense = torch.kron(torch.kron(a, b), c)
    x = torch.arange(1., 11., dtype=torch.float64)
    assert (op.input_width, op.output_width) == (10, 6)
    torch.testing.assert_close(op.dense(), dense, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(op.matvec(x), dense @ x, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(op.matvec(torch.stack([x, -x])),
                               torch.stack([dense @ x, -(dense @ x)]), atol=1e-12, rtol=1e-12)
    for row in range(6):
        for column in range(10):
            torch.testing.assert_close(op.coefficient(row, column), dense[row, column])
    for row, column in ((6, 0), (0, 10), (-1, 0), (True, 0)):
        with pytest.raises(IndexError):
            op.coefficient(row, column)


def test_nonseparable_contraction_and_core_input_gradients():
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(732)
    cores = [torch.randn(*shape, dtype=torch.float64, generator=generator, requires_grad=True)
             for shape in core_shapes([5, 2], [3, 2], 2)]
    x = torch.randn(10, dtype=torch.float64, generator=generator, requires_grad=True)
    op = RectangularSubBitOperator(cores)
    independent = torch.stack([torch.stack([
        sum(cores[0][0, row//2, column//2, bond] * cores[1][bond, row % 2, column % 2, 0]
            for bond in range(2)) for column in range(10)]) for row in range(6)])
    torch.testing.assert_close(op.dense(), independent, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(op.matvec(x), independent @ x, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(lambda a, b, value: RectangularSubBitOperator([a, b]).matvec(value),
                                    (*cores, x), eps=1e-6, atol=1e-5, rtol=1e-3)


def test_actual_target_shape_has_no_unreachable_core_entries_or_dense_expansion():
    torch = pytest.importorskip("torch")
    shapes = core_shapes(INPUT_MODES, OUTPUT_MODES, 4)
    cores = [torch.full(shape, .1, dtype=torch.float32, requires_grad=True) for shape in shapes]
    op = RectangularSubBitOperator(cores)
    x = torch.ones(5120, dtype=torch.float32, requires_grad=True)
    output = op.matvec(x)
    assert output.shape == (48,)
    output.sum().backward()
    assert all(core.grad is not None and bool(torch.isfinite(core.grad).all())
               and bool((core.grad > 0).all()) for core in cores)
    assert x.grad is not None and bool((x.grad > 0).all())
    assert op.stored_scalars == 484 and op.raw_core_bytes == 1936
    assert op.virtual_coefficients == 5120*48
    report = op.report()
    assert report["logical_shape"] == ["48", "5120"]
    assert report["structurally_unreachable_mode_scalars"] == 0
    assert not report["independent_dense_weights_preserved"]
    assert not report["language_quality_verified"]
    with pytest.raises(SubBitError, match="dense expansion prohibited"):
        op.dense(max_elements=1 << 30)


def test_workspace_rejection_happens_before_contraction(monkeypatch):
    torch = pytest.importorskip("torch")
    op = RectangularSubBitOperator.from_kron([torch.ones(3, 5), torch.ones(2, 2)])
    x = torch.ones(10)
    budget = op.workspace_estimate_bytes()
    expected = op.matvec(x, max_workspace_bytes=budget)
    assert expected.shape == (6,)
    monkeypatch.setattr(torch, "tensordot", lambda *a, **kw: pytest.fail("overbudget contraction executed"))
    with pytest.raises(SubBitError, match="workspace budget"):
        op.matvec(x, max_workspace_bytes=budget-1)
    with pytest.raises(SubBitError, match="activation/output memory budget"):
        op.matvec(x, max_vector_bytes=63)


def test_core_and_activation_bounds():
    torch = pytest.importorskip("torch")
    for bad in (torch.ones(1, 17, 2, 1), torch.ones(1, 2, 2, 2),
                torch.full((1, 2, 2, 1), float("nan")), torch.ones(1, 2, 2, 1, dtype=torch.float16)):
        with pytest.raises(SubBitError):
            RectangularSubBitOperator([bad])
    op = RectangularSubBitOperator.from_kron([torch.ones(3, 5)])
    for x in (torch.ones(4), torch.ones(5, dtype=torch.float64), torch.full((5,), float("inf")),
              torch.empty(0, 5)):
        with pytest.raises(SubBitError):
            op.matvec(x)


def test_tripair_bank_uses_exact_rectangular_shape_and_accepts_legacy_squares():
    torch = pytest.importorskip("torch")
    a = RectangularSubBitOperator.from_kron([torch.ones(3, 5), torch.eye(2)])
    b = RectangularSubBitOperator.from_kron([2*torch.ones(3, 5), torch.eye(2)])
    head = TripairRoutingHead([[0.]*14, [0.]*14])
    bank = TripairSubBitBank([a, b], head)
    x = torch.arange(10, dtype=torch.float32)
    expected = .5*(a.matvec(x)+b.matvec(x))
    torch.testing.assert_close(bank.matvec(x, (0., 0., 0.), (0., 0., 0.), (0., 0.), top_k=2), expected)
    mismatch = RectangularSubBitOperator.from_kron([torch.ones(5, 3), torch.eye(2)])
    with pytest.raises(SubBitError, match="matching shape"):
        TripairSubBitBank([a, mismatch], head)
    square = SubBitOperator.from_kron([torch.eye(2)]*3)
    rectangular_square = RectangularSubBitOperator.from_kron([torch.eye(2)]*3)
    legacy_compatible = TripairSubBitBank([square, rectangular_square], head)
    torch.testing.assert_close(legacy_compatible.matvec(torch.ones(8), (0., 0., 0.),
                               (0., 0., 0.), (0., 0.), top_k=2), torch.ones(8))


@pytest.mark.parametrize("mode", learned.MODES)
def test_rectangular_artifact_loading_matches_same_control_without_padding(mode):
    torch = pytest.importorskip("torch")
    artifact = rectangular_artifact()
    artifact["candidate"]["mode"] = mode
    artifact["candidate_sha256"] = learned.candidate_digest(artifact)
    loaded = learned.LearnedProjection(artifact)
    assert loaded.bits is None
    assert all(type(op) is RectangularSubBitOperator for op in loaded.operators)
    assert all(op.input_width == 10 and op.output_width == 6 for op in loaded.operators)
    x = torch.tensor([.1, .2, -.4, .8, .3, -.6, .5, .4, -.9, .7])
    features = torch.tensor(learned.routing_features(x.double().tolist(), mode))
    gates = torch.softmax(torch.tensor(artifact["candidate"]["head"]) @ features
                          + torch.tensor(artifact["candidate"]["biases"]), dim=0)
    expected = sum(op.matvec(x)*gates[index] for index, op in enumerate(loaded.operators))
    torch.testing.assert_close(loaded(x), expected, atol=1e-6, rtol=1e-5)
    assert not learned.activation_qualified(artifact)
    assert not learned.model_qualified(artifact)
