"""Independent tiny numerical/protocol checks; no pretrained data or Torch needed."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("frozen_full_ffn_diagnostic",
    ROOT / "benchmarks/diagnose_frozen_full_ffn_20261121.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def independent_errors(prediction, truth):
    difference = prediction-truth
    relative = np.linalg.norm(difference, axis=1)/np.maximum(np.linalg.norm(truth, axis=1), 1e-12)
    return dict(max_relative_error=float(relative.max()), mean_relative_error=float(relative.mean()),
        max_absolute_error=float(np.abs(difference).max()),
        normalized_mse=float(np.square(difference).mean()/max(np.square(truth).mean(), 1e-12)))


class FrozenOracleTests(unittest.TestCase):
    def test_interior_and_endpoint_l2_optima(self):
        first = np.array([[2., 4.], [2., 0.]])
        second = np.array([[0., 0.], [0., 0.]])
        truth = np.array([[.5, 1.], [3., 0.]])
        prediction, alpha, feasibility = diagnostic.convex_oracle(first, second, truth)
        np.testing.assert_allclose(alpha, [.25, 1.], rtol=0, atol=1e-15)
        np.testing.assert_allclose(prediction, [[.5, 1.], [2., 0.]], rtol=0, atol=1e-15)
        self.assertTrue(feasibility[0]["feasible"])
        self.assertTrue(feasibility[1]["infeasible"])

    def test_l2_oracle_absolute_failure_is_not_joint_infeasibility(self):
        first, second, truth = np.array([[11., .1]]), np.array([[10., 0.]]), np.array([[10.5, .0715]])
        prediction, _, possibility = diagnostic.convex_oracle(first, second, truth)
        self.assertGreater(np.max(np.abs(prediction-truth)), .02)
        self.assertTrue(possibility[0]["feasible"])
        alpha = possibility[0]["witness_alpha"]
        witness = second+alpha*(first-second)
        self.assertLessEqual(np.max(np.abs(witness-truth)), .02)
        self.assertLessEqual(np.linalg.norm(witness-truth)/np.linalg.norm(truth), .02)

    def test_identical_banks_and_zero_target(self):
        first = np.array([[0., 0.], [.02, .02], [1., 2.]])
        truth = np.array([[0., 0.], [.01, .01], [1., 2.]])
        prediction, alpha, records = diagnostic.convex_oracle(first, first, truth)
        np.testing.assert_array_equal(prediction, first)
        np.testing.assert_array_equal(alpha, [.5, .5, .5])
        self.assertEqual([item["feasible"] for item in records], [True, False, True])
        self.assertTrue(records[1]["infeasible"])  # absolute cap passes; relative cap fails.

    def test_disjoint_coordinate_intervals_are_infeasible(self):
        _, _, records = diagnostic.convex_oracle(np.array([[1., 1.]]), np.array([[0., 0.]]),
                                                np.array([[0., 1.]]))
        self.assertTrue(records[0]["infeasible"])

    def test_direction_sign_swap_preserves_prediction_and_feasibility(self):
        first, second = np.array([[1., -2., 4.]]), np.array([[-1., 3., 0.]])
        truth = .37*first+.63*second
        prediction, alpha, records = diagnostic.convex_oracle(first, second, truth)
        other, reverse, reversed_records = diagnostic.convex_oracle(second, first, truth)
        np.testing.assert_allclose(prediction, other, rtol=0, atol=1e-14)
        np.testing.assert_allclose(alpha, 1-reverse, rtol=0, atol=1e-14)
        self.assertTrue(records[0]["feasible"] and reversed_records[0]["feasible"])

    def test_l2_optimum_against_independent_dense_alpha_grid(self):
        generator = np.random.default_rng(1701)
        first, second, truth = (generator.normal(size=(5, 9)) for _ in range(3))
        prediction, _, _ = diagnostic.convex_oracle(first, second, truth)
        grid = np.linspace(0, 1, 10001)
        grid_sse = np.square(second[:, None, :]+grid[None, :, None]*(first-second)[:, None, :]
                             -truth[:, None, :]).sum(axis=2).min(axis=1)
        exact_sse = np.square(prediction-truth).sum(axis=1)
        self.assertTrue(np.all(exact_sse <= grid_sse+1e-12))
        np.testing.assert_allclose(exact_sse, grid_sse, rtol=0, atol=1e-6)

    def test_nonfinite_values_and_invalid_limits_rejected(self):
        for values in (np.array([[np.nan]]), np.array([[np.inf]])):
            with self.assertRaises(ValueError):
                diagnostic.convex_oracle(values, np.zeros((1, 1)), np.ones((1, 1)))
        with self.assertRaises(ValueError):
            diagnostic.convex_oracle(np.ones((1, 1)), np.zeros((1, 1)), np.ones((1, 1)), relative=-.1)

    def test_tangent_relative_boundary_is_not_falsely_proved_impossible(self):
        relative = .02
        tangent = relative/math.sqrt(1-relative*relative)
        first, second = np.array([[2., 0.]]), np.array([[0., 0.]])
        _, _, records = diagnostic.convex_oracle(first, second,
            np.array([[1., tangent]]), relative=relative, absolute=.1)
        self.assertFalse(records[0]["infeasible"])
        self.assertTrue(records[0]["feasible"] or records[0]["boundary_undetermined"])
        _, _, separated = diagnostic.convex_oracle(first, second,
            np.array([[1., tangent*(1+1e-8)]]), relative=relative, absolute=.1)
        self.assertTrue(separated[0]["infeasible"])


class FrozenCoverageTests(unittest.TestCase):
    def test_chunked_metrics_equal_full_vector_reference(self):
        generator = np.random.default_rng(82)
        truth = generator.normal(size=(7, 513))
        prediction = truth+generator.normal(size=truth.shape)*.03
        accumulator = diagnostic.RowErrors(7)
        for start in range(0, 513, 256):
            accumulator.add(prediction[:, start:start+256], truth[:, start:start+256])
        measured = accumulator.summary()
        expected = independent_errors(prediction, truth)
        for key, value in expected.items():
            self.assertAlmostEqual(measured[key], value, places=13)
        for key, value in independent_errors(prediction[[1, 3]], truth[[1, 3]]).items():
            self.assertAlmostEqual(accumulator.summary(np.array([False, True, False, True, False, False, False]))[key], value, places=13)

    def test_training_only_baseline_matches_independent_pseudoinverse(self):
        generator = np.random.default_rng(55)
        train_x = generator.normal(size=(4, 7))
        val_x = generator.normal(size=(3, 7))
        weight = generator.normal(size=(7, 513))
        train_y, val_y = train_x @ weight, val_x @ weight
        result = diagnostic.coverage_baseline(train_x, train_y, val_x, val_y)
        fitted_weight = np.linalg.pinv(train_x) @ train_y  # Tiny independent test only.
        for key, value in independent_errors(val_x @ fitted_weight, val_y).items():
            self.assertAlmostEqual(result["minimum_norm_validation_errors"][key], value, places=10)
        projected = val_x @ np.linalg.pinv(train_x) @ train_x
        fraction = np.square(projected).sum(axis=1)/np.square(val_x).sum(axis=1)
        self.assertAlmostEqual(result["validation_input_energy_in_training_span"]["mean"], fraction.mean(), places=12)
        self.assertEqual(result["numerical_training_span_rank"], 4)
        self.assertFalse(result["dense_weight_matrix_materialized"])

    def test_rank_deficiency_and_outside_span_are_measured(self):
        train_x = np.array([[1., 0., 0.], [2., 0., 0.], [-1., 0., 0.]])
        val_x = np.array([[0., 1., 0.], [1., 1., 0.]])
        weight = np.array([[2., 3.], [4., 5.], [7., 9.]])
        result = diagnostic.coverage_baseline(train_x, train_x @ weight, val_x, val_x @ weight)
        self.assertEqual(result["numerical_training_span_rank"], 1)
        self.assertAlmostEqual(result["validation_input_energy_in_training_span"]["mean"], .25, places=13)
        self.assertLess(result["minimum_norm_train_errors"]["max_absolute_error"], 1e-12)
        self.assertGreater(result["minimum_norm_validation_errors"]["max_relative_error"], .9)
        self.assertFalse(result["structural_model_error_lower_bound"])

    def test_zero_gram_and_excessive_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            diagnostic.coverage_baseline(np.zeros((2, 3)), np.ones((2, 1)), np.ones((1, 3)), np.ones((1, 1)))
        with self.assertRaises(ValueError):
            diagnostic.coverage_baseline(np.ones((513, 1)), np.ones((513, 1)), np.ones((1, 1)), np.ones((1, 1)))

    def test_training_tree_snapshot_preserves_pending_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "full_phase").mkdir()
            pending = root / "full_phase/pending-unpublished.npz"
            pending.write_bytes(b"must survive read-only diagnosis")
            before = pending.read_bytes()
            first = diagnostic.tree_snapshot(root)
            self.assertEqual(pending.read_bytes(), before)
            self.assertEqual(diagnostic.tree_snapshot(root), first)
            self.assertIn("full_phase/pending-unpublished.npz", first)


class FrozenCheckpointReaderTests(unittest.TestCase):
    def fixture(self, root):
        from qin.activation_replay import value_digest
        control = root / "full_phase"
        control.mkdir()
        array_path = control / "slot0.npz"
        np.savez(array_path, best__p=np.array([1., 2.], dtype=np.float32),
                 rng_state=np.array([1, 2, 3, 4], dtype=np.uint8))
        data = {"fixture": "synthetic-only"}
        recipe = {"fixture": "bounded-reader"}
        identity = dict(data=data, recipe=recipe, training_code=diagnostic.EXPECTED_TRAINING)
        run_sha = value_digest(identity)
        metadata = dict(status="completed", step=200, spent_seconds=1., best_at_step=160,
                        candidate_sha256=diagnostic.CANDIDATE_SHA)
        record = dict(schema="qin.ffn_replay_checkpoint.v1", control="full_phase",
            run_sha256=run_sha, generation=1, metadata=metadata,
            arrays_sha256=diagnostic.digest(array_path), arrays_bytes=array_path.stat().st_size,
            array_count=2, tensor_payload_bytes=12)
        meta_path = control / "slot0.json"
        meta_path.write_text(json.dumps(record), encoding="utf-8")
        pointer = dict(schema="qin.ffn_replay_checkpoint_pointer.v1", control="full_phase",
            run_sha256=run_sha, current=dict(slot=0, generation=1,
                metadata_sha256=diagnostic.digest(meta_path)))
        (control / "state.json").write_text(json.dumps(pointer), encoding="utf-8")
        (root / "run.json").write_text(json.dumps(dict(schema="qin.ffn_replay_training_run.v1",
            identity=identity, identity_sha256=run_sha)), encoding="utf-8")
        # These noncurrent bytes must be ignored and preserved by the reader.
        (control / "slot1.npz").write_bytes(b"preserved previous slot")
        (control / "pending-unpublished.npz").write_bytes(b"preserved unpublished bytes")
        return dict(recipe=recipe, control_result=dict(metadata=metadata)), data, run_sha

    def test_actual_checkpoint_reader_preserves_all_current_previous_pending_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior, data, run_sha = self.fixture(root)
            before = diagnostic.tree_snapshot(root)
            with patch.object(diagnostic, "RUN_SHA", run_sha):
                metadata, arrays, binding = diagnostic.read_frozen_checkpoint(root, prior, data)
            self.assertEqual(diagnostic.tree_snapshot(root), before)
            self.assertEqual(metadata, prior["control_result"]["metadata"])
            self.assertEqual(set(arrays), {"best__p", "rng_state"})
            np.testing.assert_array_equal(arrays["best__p"], np.array([1., 2.], dtype=np.float32))
            self.assertEqual(binding["arrays_sha256"], diagnostic.digest(root / "full_phase/slot0.npz"))

    def test_actual_checkpoint_reader_rejects_pointer_or_arrays_without_cleanup(self):
        for changed in ("pointer", "arrays"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                prior, data, run_sha = self.fixture(root)
                if changed == "pointer":
                    path = root / "full_phase/state.json"
                    pointer = json.loads(path.read_text())
                    pointer["current"]["metadata_sha256"] = "0"*64
                    path.write_text(json.dumps(pointer), encoding="utf-8")
                else:
                    with (root / "full_phase/slot0.npz").open("ab") as handle:
                        handle.write(b"tamper")
                before = diagnostic.tree_snapshot(root)
                with patch.object(diagnostic, "RUN_SHA", run_sha), self.assertRaises(ValueError):
                    diagnostic.read_frozen_checkpoint(root, prior, data)
                self.assertEqual(diagnostic.tree_snapshot(root), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
