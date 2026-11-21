"""Synthetic diagnostic checks; no checkpoint, trained artifact, or GPU reads."""
import importlib.util
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/diagnose_subbit_shared_cut_20261121.py"
SPEC = importlib.util.spec_from_file_location("qin_shared_cut_diagnostic", SCRIPT)
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


def test_shared_cut_preserves_every_observed_coefficient_without_padding():
    weight = torch.arange(48*5120, dtype=torch.float64).reshape(48, 5120)
    actual = diagnostic.unfold_cut(weight)
    prefix = torch.arange(960, dtype=torch.int64)[:, None]
    suffix = torch.arange(256, dtype=torch.int64)[None, :]
    # Independent mixed-radix index identity, not a reshape reference.
    output_index = (prefix//320)*16 + suffix//16
    input_index = (prefix % 320)*16 + suffix % 16
    expected = output_index*5120 + input_index
    assert tuple(actual.shape) == (960, 256)
    assert torch.equal(actual, expected.double())
    assert torch.equal(diagnostic.fold_cut(actual, (48, 5120)), weight)
    rectangular_input = [5]+[2]*10
    rectangular_output = [1]*6+[3]+[2]*4
    assert (math.prod(rectangular_output[:7]), math.prod(rectangular_input[:7])) == (3, 320)
    assert (math.prod(rectangular_output[7:]), math.prod(rectangular_input[7:])) == (16, 16)
    assert (48//(2**4), 5120//(2**4)) == (3, 320)


def test_known_spectrum_bounds_are_fixed_and_distinct_from_activation_errors():
    matrix = torch.zeros(960, 256, dtype=torch.float64)
    diagonal = torch.arange(12., 0., -1., dtype=torch.float64)
    matrix[torch.arange(12), torch.arange(12)] = diagonal
    weight = diagnostic.fold_cut(matrix, (48, 5120))
    inputs = torch.randn(3, 5120, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    targets = inputs @ weight.T
    stages = []
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        result = diagnostic.analyze_cut(weight, inputs, targets, 2, stages.append)
    finally:
        torch.set_num_threads(old_threads)
    assert [case["rank"] for case in result["cases"]] == [4, 8]
    for case in result["cases"]:
        rank = case["rank"]
        expected = math.sqrt(sum(k*k for k in range(1, 13-rank))/sum(k*k for k in range(1, 13)))
        assert case["global_relative_frobenius_lower_bound"] == pytest.approx(expected, abs=1e-12)
        assert case["relaxed_reconstruction_relative_frobenius"] == pytest.approx(expected, abs=1e-12)
        assert case["dynamic_tripair_mixture_bound"] is False
        assert case["activation_errors_are_lower_bounds"] is False
        assert case["relaxed_reconstruction_is_an_mpo"] is False
        assert set(case["validation_activation_errors"]) == {
            "max_relative_error", "mean_relative_error", "max_absolute_error", "normalized_mse"}
    assert "constant input-independent" in result["cases"][1]["bound_scope"]
    assert result["global_weight_bound_is_not_activation_admission_bound"]
    assert result["svd_uses_full_teacher_operator"]
    assert result["rectangular_bank_is_untrained"]
    assert "before shared-cut SVD" in stages and "after shared-cut SVD" in stages


def test_coverage_uses_only_training_labels_and_measures_unseen_input_span():
    x = torch.tensor([[1., 0., 0.], [0., 1., 0.], [1., 0., 0.], [0., 0., 2.]], dtype=torch.float64)
    y = x @ torch.tensor([[2.], [3.], [5.]], dtype=torch.float64)
    result = diagnostic.analyze_coverage(x, y, 2, lambda _: None)
    assert result["numerical_training_span_rank"] == 2
    assert result["validation_input_energy_in_training_span"] == pytest.approx(
        dict(mean=.5, minimum=0., maximum=1.), abs=1e-12)
    assert result["minimum_norm_train_errors"]["max_absolute_error"] < 1e-12
    assert result["minimum_norm_validation_errors"]["max_absolute_error"] == pytest.approx(10.)
    assert result["minimum_norm_validation_errors"]["max_relative_error"] == pytest.approx(1.)
    changed_validation_labels = y.clone()
    changed_validation_labels[2:] += 100.
    changed = diagnostic.analyze_coverage(x, changed_validation_labels, 2, lambda _: None)
    assert result["validation_input_energy_in_training_span"] == changed["validation_input_energy_in_training_span"]
    assert result["minimum_norm_train_errors"] == changed["minimum_norm_train_errors"]
    assert result["structural_model_error_lower_bound"] is False
    assert result["predictor_saved"] is False


def test_rank_deficient_training_span_is_not_forced_full_rank():
    x = torch.tensor([[1., 0.], [2., 0.], [3., 0.], [0., 1.]], dtype=torch.float64)
    y = torch.tensor([[2.], [4.], [6.], [9.]], dtype=torch.float64)
    result = diagnostic.analyze_coverage(x, y, 2, lambda _: None)
    assert result["numerical_training_span_rank"] == 1
    assert result["validation_input_energy_in_training_span"]["mean"] == pytest.approx(.5, abs=1e-12)
    assert result["minimum_norm_train_errors"]["max_absolute_error"] < 1e-12


@pytest.mark.parametrize("arguments", [
    (321, 256), (320, 257), (256, 256), (320, 0), (True, 1),
    (320, 256, 0), (320, 256, 5121), (320, 256, 5120, 49),
    (320, 256, 5120., 48), (320, 256, 5120, True),
])
def test_resource_bound_rejects_unbounded_or_ambiguous_dimensions(arguments):
    with pytest.raises(ValueError):
        diagnostic.workspace_estimate(*arguments)


def test_fixed_workload_storage_budget_and_fail_closed_guards():
    assert diagnostic.workspace_estimate(320, 256) == 124_780_544
    assert diagnostic.workspace_estimate(320, 256) < 128 << 20
    with pytest.raises(ValueError):
        diagnostic.unfold_cut(torch.empty(0, 5120))
    with pytest.raises(ValueError):
        diagnostic.unfold_cut(torch.ones(48, 5120), output_suffix=5)
    with pytest.raises(ValueError):
        diagnostic.fold_cut(torch.ones(960, 256), (48, 5121))
    with pytest.raises(ValueError, match="finite"):
        diagnostic.analyze_coverage(torch.tensor([[1.], [float("nan")]]), torch.ones(2, 1), 1, lambda _: None)
    with pytest.raises(ValueError, match="matched"):
        diagnostic.analyze_coverage(torch.ones(2, 2), torch.ones(3, 1), 1, lambda _: None)
    with pytest.raises(RuntimeError, match="covariance"):
        diagnostic.analyze_coverage(torch.zeros(2, 2), torch.ones(2, 1), 1, lambda _: None)


def test_source_hashes_cover_helper_script_and_all_current_qin_modules():
    hashes = diagnostic.source_hashes()
    expected = {path.relative_to(diagnostic.ROOT).as_posix()
                for path in (diagnostic.ROOT / "qin").glob("*.py")}
    assert expected <= hashes.keys()
    assert "benchmarks/distill_learned_projection.py" in hashes
    assert "benchmarks/diagnose_subbit_shared_cut_20261121.py" in hashes
    assert all(len(value) == 64 for value in hashes.values())
