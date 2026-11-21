"""Tiny independent capacity/provenance checks; no model, Torch, or CUDA."""
from __future__ import annotations

import importlib.util
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("full_ffn_source_capacity",
    ROOT / "benchmarks/diagnose_full_ffn_source_capacity_20261121.py")
capacity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capacity)


def independent_mpo_matrix(cores, input_modes, output_modes):
    result = np.empty((math.prod(output_modes), math.prod(input_modes)))
    for row in range(len(result)):
        out_index = np.unravel_index(row, output_modes)
        for column in range(result.shape[1]):
            in_index = np.unravel_index(column, input_modes)
            value = np.ones(1)
            for index, core in enumerate(cores):
                value = value @ core[:, out_index[index], in_index[index], :]
            result[row, column] = value[0]
    return result


class PairingTests(unittest.TestCase):
    def test_index_permutation_matches_independent_mixed_radix_addresses(self):
        inputs, outputs = (2, 3), (2, 2)
        weight = np.arange(24, dtype=np.float64).reshape(4, 6)
        paired = capacity.paired_tensor(weight, inputs, outputs)
        self.assertEqual(paired.shape, (4, 6))
        for row in range(4):
            for column in range(6):
                expected_row = (row//2)*2+column//3
                expected_column = (row % 2)*3+column % 3
                self.assertEqual(paired[expected_row, expected_column], weight[row, column])
        np.testing.assert_array_equal(capacity.unpair_tensor(paired, inputs, outputs), weight)

    def test_actual_layout_cuts_have_declared_complete_shapes(self):
        shape = tuple(left*right for left, right in zip(capacity.INPUT_MODES, capacity.OUTPUT_MODES))
        self.assertEqual(shape, (5, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4))
        cuts = [(math.prod(shape[:index]), math.prod(shape[index:])) for index in range(1, 11)]
        self.assertEqual(cuts[5], (1280, 1024))
        self.assertEqual([min(value) for value in cuts], [5, 10, 20, 80, 320, 1024, 256, 64, 16, 4])
        self.assertTrue(all(left*right == 256*5120 for left, right in cuts))

    def test_independent_rank_two_mpo_obeys_every_cut_rank(self):
        generator = np.random.default_rng(32)
        inputs = outputs = (2, 2, 2)
        cores = [generator.normal(size=shape) for shape in ((1, 2, 2, 2), (2, 2, 2, 2), (2, 2, 2, 1))]
        weight = independent_mpo_matrix(cores, inputs, outputs)
        paired = capacity.paired_tensor(weight, inputs, outputs)
        np.testing.assert_array_equal(capacity.unpair_tensor(paired, inputs, outputs), weight)
        for cut in (1, 2):
            matrix = paired.reshape(4**cut, -1)
            measured = capacity.cut_analysis(matrix)
            self.assertLess(capacity.residual_energy_lower_bound(measured, 2), 1e-10)
            self.assertLessEqual(capacity.necessary_cut_rank(measured), 2)

    def test_invalid_layout_nonfinite_or_cropped_shape_rejected(self):
        for matrix, inputs, outputs in ((np.ones((4, 5)), (2, 3), (2, 2)),
                                        (np.full((4, 6), np.nan), (2, 3), (2, 2)),
                                        (np.ones((4, 6)), (2, 3), (2, 0))):
            with self.assertRaises(ValueError):
                capacity.paired_tensor(matrix, inputs, outputs)


class SpectrumTests(unittest.TestCase):
    def test_gram_spectrum_matches_independent_singular_values(self):
        generator = np.random.default_rng(71)
        for shape in ((4, 9), (9, 4)):
            matrix = generator.normal(size=shape)
            measured = capacity.cut_analysis(matrix)
            expected = np.linalg.svd(matrix, compute_uv=False)**2
            np.testing.assert_allclose(measured["eigenvalues"], expected, rtol=1e-12, atol=1e-12)
            for rank in range(5):
                exact_tail = float(expected[rank:].sum())
                bounded = capacity.residual_energy_lower_bound(measured, rank)
                self.assertLessEqual(bounded, exact_tail+1e-12)
                self.assertLessEqual(exact_tail-bounded, 2*measured["numerical_energy_margin"]+1e-12)

    def test_moment_certificate_is_conservative_against_exact_spectrum(self):
        matrix = np.diag([3., 2., 1., 0.])
        exact = capacity.cut_analysis(matrix)
        moments = capacity.cut_analysis(matrix, moments_only=True)
        self.assertFalse(moments["eigensolve_performed"])
        self.assertNotIn("eigenvalues", moments)
        self.assertAlmostEqual(moments["energy"], 14.)
        self.assertAlmostEqual(moments["gram_trace_squared_sum"], 98.)
        for rank in range(5):
            self.assertLessEqual(capacity.residual_energy_lower_bound(moments, rank),
                                 capacity.residual_energy_lower_bound(exact, rank)+1e-10)
        self.assertLessEqual(capacity.necessary_cut_rank(moments), capacity.necessary_cut_rank(exact))

    def test_isotropic_rank_floor_and_near_threshold_guard(self):
        matrix = np.eye(4)
        moments = capacity.cut_analysis(matrix, moments_only=True)
        expected = math.sqrt(1-math.sqrt(2/4))
        actual = math.sqrt(capacity.residual_energy_lower_bound(moments, 2)/4)
        self.assertAlmostEqual(actual, expected, places=12)
        self.assertEqual(capacity.necessary_cut_rank(moments, tolerance=.02), 4)
        # A rank-one matrix must not need a second rank because of roundoff.
        matrix = np.outer(np.array([.1, .3, .7]), np.array([.2, .9]))
        exact = capacity.cut_analysis(matrix)
        self.assertEqual(capacity.necessary_cut_rank(exact, tolerance=0), 1)

    def test_zero_nonfinite_and_excessive_cuts_rejected(self):
        for matrix in (np.zeros((2, 3)), np.array([[np.inf]]), np.ones((1025, 1025))):
            with self.assertRaises(ValueError):
                capacity.cut_analysis(matrix)
        with self.assertRaises(ValueError):
            capacity.residual_energy_lower_bound(capacity.cut_analysis(np.eye(2)), -1)


class CapacityAccountingTests(unittest.TestCase):
    def groups(self, count=2):
        result = []
        for group in range(count):
            record = capacity.cut_analysis(np.eye(40)*(group+1))
            cuts = [dict(record, cut_after_sites=cut) for cut in range(1, 11)]
            result.append(dict(group=group, energy=record["energy"], cuts=cuts))
        return result

    def test_existing_two_bank_storage_is_exact(self):
        self.assertEqual(capacity.family_bytes(16), 4_534_904)
        budget = capacity.PACKED_BYTES*10//11
        self.assertLessEqual(capacity.family_bytes(51), budget)
        self.assertGreater(capacity.family_bytes(52), budget)
        self.assertEqual(capacity.family_bytes(1), 4*(136*41+30))

    def test_aggregate_uses_disjoint_group_energy_and_does_not_sum_cuts(self):
        groups = self.groups()
        result = capacity.aggregate_capacity(groups, expected_groups=2)
        expected = math.sqrt((40-32)/40)
        self.assertAlmostEqual(result["current_constant_two_bank_rank16_floor"], expected, places=11)
        self.assertEqual(result["necessary_uniform_bank_rank"], 20)
        self.assertFalse(result["dynamic_tripair_mixture_bound"])
        self.assertFalse(result["activation_error_lower_bound"])
        self.assertFalse(result["arbitrary_subbit_architecture_bound"])
        self.assertFalse(result["necessary_rank_is_sufficient"])

    def test_incomplete_or_nonconsecutive_scan_cannot_issue_a_decision(self):
        groups = self.groups()
        with self.assertRaises(ValueError):
            capacity.aggregate_capacity(groups)
        groups[1]["group"] = 9
        with self.assertRaises(ValueError):
            capacity.aggregate_capacity(groups, expected_groups=2)
        groups = self.groups(); groups[0]["cuts"].pop()
        with self.assertRaises(ValueError):
            capacity.aggregate_capacity(groups, expected_groups=2)


class HistoricalProvenanceTests(unittest.TestCase):
    def fixture(self, root):
        source = dict(tensor_name=capacity.TARGET, tensor_dims=[5120, 17408], tensor_ggml_type=12,
                      tensor_packed_bytes=capacity.PACKED_BYTES, tensor_packed_sha256=capacity.PACKED_SHA)
        old_code = {"qin/weight_memory.py": "historical_teacher_source_not_current_runtime"}
        identity = dict(source=source, source_code_sha256=old_code)
        identity_sha = capacity.value_digest(identity)
        manifest = dict(schema="qin.ffn_up_replay.v1", identity=identity, identity_sha256=identity_sha)
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        manifest_sha = capacity.digest(path)
        prior = dict(data_identity=dict(teacher_identity_sha256=identity_sha, teacher_source=source,
            teacher_code_sha256=old_code, file_sha256={"manifest.json": manifest_sha}))
        return path, prior, manifest_sha, identity_sha

    def test_historical_identity_is_preserved_without_current_source_rebinding(self):
        with tempfile.TemporaryDirectory() as directory:
            path, prior, manifest_sha, identity_sha = self.fixture(Path(directory))
            before = path.read_bytes()
            with patch.object(capacity, "MANIFEST_SHA", manifest_sha), patch.object(capacity, "TEACHER_IDENTITY_SHA", identity_sha):
                source, old_code = capacity.replay_provenance(path, prior)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(source["tensor_name"], capacity.TARGET)
            self.assertEqual(old_code, prior["data_identity"]["teacher_code_sha256"])

    def test_changed_manifest_or_teacher_binding_rejected_without_writes(self):
        for changed in ("manifest", "binding"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                path, prior, manifest_sha, identity_sha = self.fixture(Path(directory))
                if changed == "manifest":
                    path.write_text(path.read_text()+" ", encoding="utf-8")
                else:
                    prior["data_identity"]["teacher_source"] = {"different": True}
                before = path.read_bytes()
                with patch.object(capacity, "MANIFEST_SHA", manifest_sha), patch.object(capacity, "TEACHER_IDENTITY_SHA", identity_sha), self.assertRaises(ValueError):
                    capacity.replay_provenance(path, prior)
                self.assertEqual(path.read_bytes(), before)

    def test_failed_preflight_writes_failure_only_and_preserves_existing_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sentinel = root / "preserved_source.bin"
            sentinel.write_bytes(b"existing work")
            argv = ["capacity", "--dataset", "fixed_replay", "--output", "failure.json"]
            with patch.object(capacity, "ROOT", root), patch.object(sys, "argv", argv), \
                    patch.object(capacity, "source_snapshot", side_effect=ValueError("synthetic identity mismatch")), \
                    redirect_stdout(io.StringIO()):
                result = capacity.main()
            receipt = json.loads((root / "benchmarks/results/failure.json").read_text())
            self.assertEqual(result, 1)
            self.assertFalse(receipt["completed"])
            self.assertFalse(receipt["teacher_weights_decoded"])
            self.assertEqual(receipt["packed_bytes_read"], 0)
            self.assertNotIn("capacity", receipt)
            self.assertEqual(sentinel.read_bytes(), b"existing work")


if __name__ == "__main__":
    unittest.main(verbosity=2)
