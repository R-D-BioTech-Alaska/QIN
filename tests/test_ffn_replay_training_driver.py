"""Protocol checks plus small CPU-only optimizer/resume references.

Numerical tests skip explicitly when Torch is unavailable. No installed model,
real replay, GPU, or production provider is touched.
"""
from contextlib import ExitStack
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import time
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import distill_ffn_up_replay_20261121 as driver
from ffn_output_local_student import layout_record, make_student

HAS_TORCH = importlib.util.find_spec("torch") is not None


class MemoryStore:
    def __init__(self, value=None):
        self.value, self.writes = deepcopy(value), 0

    def read(self, _):
        return deepcopy(self.value)

    def write(self, _, metadata, arrays):
        if self.value is not None:
            assert self.value[0]["status"] not in driver.TERMINAL
            assert metadata["step"] >= self.value[0]["step"]
            assert metadata["spent_seconds"] >= self.value[0]["spent_seconds"]
        self.value = deepcopy((metadata, arrays))
        self.writes += 1


class DriverProtocolTests(unittest.TestCase):
    def call(self, store):
        return driver.run_control(None, store, "full_phase", time.perf_counter()+30,
                                  lambda *args, **kwargs: None, None, 0, expected_code={})

    def test_recipe_is_fixed_full_target_and_preserves_both_error_caps(self):
        recipe = driver.recipe()
        self.assertEqual((recipe["steps"], recipe["batch"], recipe["control_seconds"]), (200, 4, 300))
        self.assertEqual(recipe["layout"]["output_width"], 17408)
        self.assertEqual(recipe["limits"], dict(max_relative_error=.02, max_absolute_error=.02))
        self.assertEqual(len(recipe["controls"]), 4)
        self.assertFalse(recipe["production_loader_available"])
        self.assertFalse(recipe["model_qualification"])

    def test_relative_aggregate_cannot_hide_a_failed_absolute_coordinate(self):
        self.assertFalse(driver.heldout_gate(dict(max_relative_error=.001, max_absolute_error=.03), 4_534_904))
        self.assertFalse(driver.heldout_gate(dict(max_relative_error=.03, max_absolute_error=.001), 4_534_904))
        self.assertTrue(driver.heldout_gate(dict(max_relative_error=.02, max_absolute_error=.02), 4_534_904))
        self.assertFalse(driver.heldout_gate(dict(max_relative_error=.001, max_absolute_error=.001), 50_135_040))
        for invalid in (float("nan"), float("inf"), -.001, True):
            self.assertFalse(driver.heldout_gate(dict(max_relative_error=invalid, max_absolute_error=.001), 4_534_904))

    def test_terminal_controls_are_reused_without_new_fit_or_mutation(self):
        for status in driver.TERMINAL:
            with self.subTest(status=status):
                store = MemoryStore((dict(status=status, step=10, spent_seconds=50.), {}))
                with mock.patch.object(driver, "make_student", side_effect=AssertionError("must not fit")):
                    result = self.call(store)
                self.assertTrue(result["reused_terminal"])
                self.assertEqual(result["metadata"]["status"], status)
                self.assertEqual(store.writes, 0)

    def test_unclean_previous_job_is_preserved_as_failure_without_retry(self):
        arrays = {"rng_state": np.arange(4, dtype=np.uint8)}
        store = MemoryStore((dict(status="running", step=10, spent_seconds=70.), arrays))
        result = self.call(store)
        self.assertEqual(result["metadata"]["status"], "failed")
        self.assertEqual(result["metadata"]["step"], 10)
        self.assertFalse(result["metadata"]["activation_gate_passed"])
        np.testing.assert_array_equal(store.value[1]["rng_state"], arrays["rng_state"])

    def test_exhausted_cumulative_allowance_cannot_restart_student(self):
        store = MemoryStore((dict(status="paused", step=30, spent_seconds=300.01), {}))
        with mock.patch.object(driver, "make_student", side_effect=AssertionError("budget already spent")):
            result = self.call(store)
        self.assertEqual(result["metadata"]["status"], "budget_exhausted")
        self.assertEqual(result["metadata"]["spent_seconds"], 300.01)
        self.assertFalse(result["metadata"]["activation_gate_passed"])

    def test_candidate_identity_binds_mode_data_shapes_and_learned_values(self):
        values = {"banks.0.0.0": np.ones((1, 2, 2, 1), np.float32)}
        baseline = driver.candidate_digest(values, "full_phase", {"data": "a"})
        self.assertEqual(baseline, driver.candidate_digest(deepcopy(values), "full_phase", {"data": "a"}))
        self.assertNotEqual(baseline, driver.candidate_digest(values, "phase_ablation", {"data": "a"}))
        self.assertNotEqual(baseline, driver.candidate_digest(values, "full_phase", {"data": "b"}))
        values["banks.0.0.0"][0, 0, 0, 0] += .01
        self.assertNotEqual(baseline, driver.candidate_digest(values, "full_phase", {"data": "a"}))


@unittest.skipUnless(HAS_TORCH, "Torch is unavailable in this scratch environment")
class DriverOptimizerTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(4)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.layout = layout_record((2, 2), (2, 1), 2, 3)
        self.stack.enter_context(mock.patch.object(driver, "make_student",
            side_effect=lambda seed: make_student(seed, input_modes=(2, 2), output_modes=(2, 1), rank=2, groups=3)))
        self.stack.enter_context(mock.patch.object(driver, "layout_record", return_value=self.layout))
        self.stack.enter_context(mock.patch.object(driver, "EXPECTED_SCALARS", self.layout["stored_scalars"]))
        self.stack.enter_context(mock.patch.object(driver, "STEPS", 20))
        self.stack.enter_context(mock.patch.object(driver, "training_code_hashes", return_value={"test": "fixed"}))
        self.stack.enter_context(mock.patch.object(driver, "feature_tensor",
            side_effect=lambda values, mode, check: torch.from_numpy(np.tile(values, (1, 4))[:, :14].copy())))
        self.process = types.SimpleNamespace(memory_info=lambda: types.SimpleNamespace(rss=0))

    def dataset(self):
        rng = np.random.default_rng(42)
        weight = rng.normal(size=(6, 4)).astype(np.float32)
        values = {}
        for split, size in (("train", 256), ("validation", 64), ("heldout", 64)):
            x = rng.normal(size=(size, 4)).astype(np.float32)
            values[split] = (x, x @ weight.T, [dict(split=split, row=i) for i in range(size)])
        data = types.SimpleNamespace(identity={"synthetic_data": 1}, loaded=[], verifications=0)
        def load(split):
            data.loaded.append(split)
            return values[split]
        def verify():
            data.verifications += 1
        data.load_split, data.verify_unchanged = load, verify
        return data

    def run_control_case(self, data, store):
        return driver.run_control(data, store, "full_phase", time.perf_counter()+300,
            lambda *args, **kwargs: None, self.process, 0, expected_code={"test": "fixed"})

    def assert_same_checkpoint_values(self, a, b):
        self.assertEqual(set(a.value[1]), set(b.value[1]))
        for key in a.value[1]:
            np.testing.assert_array_equal(a.value[1][key], b.value[1][key], err_msg=key)
        for key in ("step", "best_at_step", "heldout", "best_validation_errors", "candidate_sha256"):
            self.assertEqual(a.value[0][key], b.value[0][key])

    def test_mid_group_pause_resumes_identical_optimizer_rng_and_selected_candidate(self):
        baseline, paused = MemoryStore(), MemoryStore()
        self.run_control_case(self.dataset(), baseline)
        data, original = self.dataset(), driver.backward_full_output
        def interrupt(student, x, features, targets, scale, check):
            def stop_after_group(stage):
                check(stage)
                if stage == "after output group":
                    raise driver.PauseTraining("synthetic interruption after one group's backward")
            return original(student, x, features, targets, scale, stop_after_group)
        with mock.patch.object(driver, "backward_full_output", side_effect=interrupt):
            result = self.run_control_case(data, paused)
        self.assertEqual((result["metadata"]["status"], result["metadata"]["step"]), ("paused", 0))
        self.assertNotIn("heldout", data.loaded)
        self.assertFalse(result["metadata"]["activation_gate_passed"])
        self.run_control_case(data, paused)
        self.assert_same_checkpoint_values(baseline, paused)

    def test_pending_validation_resumes_before_another_minibatch(self):
        baseline, paused = MemoryStore(), MemoryStore()
        self.run_control_case(self.dataset(), baseline)
        data = self.dataset()
        with mock.patch.object(driver, "predict", side_effect=driver.PauseTraining("synthetic validation pause")):
            result = self.run_control_case(data, paused)
        self.assertEqual(result["metadata"]["step"], 10)
        self.assertEqual(result["metadata"]["last_validated_step"], 0)
        self.assertNotIn("heldout", data.loaded)
        self.run_control_case(data, paused)
        self.assert_same_checkpoint_values(baseline, paused)

    def test_changed_training_code_prevents_terminal_qualification(self):
        data, store = self.dataset(), MemoryStore()
        with mock.patch.object(driver, "training_code_hashes", return_value={"test": "changed"}):
            with self.assertRaisesRegex(RuntimeError, "training code changed"):
                self.run_control_case(data, store)
        self.assertEqual(store.value[0]["status"], "failed")
        self.assertFalse(store.value[0]["activation_gate_passed"])
        self.assertFalse(store.value[0]["training_completed"])


if __name__ == "__main__":
    unittest.main()
