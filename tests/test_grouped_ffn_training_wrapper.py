"""Pure wrapper identity/dispatch/preservation tests; no real fit or Torch."""
from contextlib import nullcontext, redirect_stderr
from copy import deepcopy
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import distill_grouped_ffn_replay_20261121 as wrapper
from ffn_replay_training_store import ControlStore
from qin.activation_replay import ReplayError, file_digest, store_lock, value_digest


class GroupedWrapperTests(unittest.TestCase):
    def setUp(self):
        self.original = wrapper.original
        self.hooks = {name: getattr(self.original, name) for name in wrapper.OVERRIDES}
        self.recipe = self.original.recipe()

    def assert_restored(self):
        for name, function in self.hooks.items():
            self.assertIs(getattr(self.original, name), function, name)
        self.assertFalse(wrapper._active)

    def test_recipe_keeps_all_original_fields_and_binds_grouping(self):
        identities = []
        for group in (4, 8):
            with wrapper.grouped_execution(group):
                value = self.original.recipe()
                self.assertEqual({key: value[key] for key in self.recipe}, self.recipe)
                self.assertEqual(value["execution"]["group_size"], group)
                self.assertEqual(value["execution"]["workspace_cap_bytes"], 128 << 20)
                self.assertFalse(value["execution"]["bitwise_trajectory_equivalence"])
                self.assertFalse(value["execution"]["original_sequential_checkpoints_compatible"])
                self.assertEqual((self.original.STEPS, self.original.BATCH,
                                  self.original.CONTROL_SECONDS, self.original.SEED),
                                 (200, 4, 300., 20261121))
                self.assertEqual(value["limits"], dict(max_relative_error=.02, max_absolute_error=.02))
                identities.append(value_digest(value))
            self.assert_restored()
        self.assertNotEqual(*identities)

    def test_all_hooks_restore_after_normal_and_exceptional_exit(self):
        for fail in (False, True):
            try:
                with wrapper.grouped_execution(4):
                    self.assertTrue(wrapper._active)
                    for name, function in self.hooks.items():
                        self.assertIsNot(getattr(self.original, name), function)
                    if fail:
                        raise RuntimeError("injected after overrides")
            except RuntimeError as exc:
                self.assertEqual(str(exc), "injected after overrides")
            self.assert_restored()

    def test_nested_and_invalid_grouping_leave_outer_state_intact(self):
        for group in (True, 0, 2, 16, "4"):
            with self.subTest(group=group), self.assertRaises(ValueError):
                with wrapper.grouped_execution(group):
                    self.fail("invalid group entered")
            self.assert_restored()
        with wrapper.grouped_execution(4):
            installed = self.original.predict
            with self.assertRaisesRegex(RuntimeError, "nested"):
                with wrapper.grouped_execution(8):
                    self.fail("nested group entered")
            self.assertIs(self.original.predict, installed)
        self.assert_restored()

    def test_hashes_bind_every_frozen_dependency_and_the_wrapper(self):
        observed = wrapper.source_hashes()
        self.assertEqual({key: observed[key] for key in wrapper.FROZEN_FILES}, wrapper.FROZEN_FILES)
        self.assertEqual(observed[wrapper.SELF_PATH], file_digest(Path(wrapper.__file__)))
        self.assertEqual(len(observed), 6)
        with wrapper.grouped_execution(8):
            self.assertEqual(self.original.training_code_hashes(), observed)

    def test_changed_frozen_helper_is_rejected_before_any_override(self):
        original_digest = wrapper.file_digest
        def changed(path):
            return "0"*64 if Path(path).name == "ffn_grouped_contraction.py" else original_digest(path)
        with mock.patch.object(wrapper, "file_digest", side_effect=changed):
            with self.assertRaisesRegex(RuntimeError, "dependency changed"):
                with wrapper.grouped_execution(4):
                    self.fail("changed code entered")
        self.assert_restored()

    def test_backward_forwards_every_argument_and_actual_callback(self):
        args = tuple(object() for _ in range(6))
        with wrapper.grouped_execution(8), mock.patch.object(
                wrapper.grouped, "backward_grouped_full_output", return_value=12.5) as call:
            self.assertEqual(self.original.backward_full_output(*args), 12.5)
            call.assert_called_once_with(*args[:5], group_size=8,
                max_workspace_bytes=128 << 20, check=args[5])

    def test_prediction_preserves_batch_four_and_final_partial_batch(self):
        x, features = np.arange(18).reshape(9, 2), np.arange(126).reshape(9, 14)
        fake_torch = types.SimpleNamespace(inference_mode=nullcontext,
                                          cat=lambda values: np.concatenate(values, axis=0))
        callback, calls = mock.Mock(), []
        def prediction(student, values, current_features, **kwargs):
            calls.append((student, values.copy(), current_features.copy(), kwargs))
            return values+1
        sentinel = object()
        with wrapper.grouped_execution(4), mock.patch.dict(sys.modules, torch=fake_torch), \
                mock.patch.object(wrapper.grouped, "predict_grouped", side_effect=prediction):
            actual = self.original.predict(sentinel, x, features, callback)
        np.testing.assert_array_equal(actual, x+1)
        self.assertEqual([len(call[1]) for call in calls], [4, 4, 1])
        np.testing.assert_array_equal(np.concatenate([call[2] for call in calls]), features)
        self.assertEqual(callback.call_args_list, [mock.call("evaluate full target batch")]*3)
        for student, _, _, options in calls:
            self.assertIs(student, sentinel)
            self.assertEqual(options, dict(group_size=4, max_workspace_bytes=128 << 20, check=callback))
        self.assert_restored()

    def test_existing_legacy_and_different_group_stores_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"grouped_fixture"
            original_identity = dict(data={"synthetic": True}, recipe=deepcopy(self.recipe),
                                     training_code={"old": "fixed"})
            with store_lock(path):
                ControlStore(path, original_identity)
                before = file_digest(path/"run.json")
                with wrapper.grouped_execution(4):
                    identity = dict(original_identity, recipe=self.original.recipe(),
                                    training_code=self.original.training_code_hashes())
                    with self.assertRaisesRegex(ReplayError, "identity collision"):
                        ControlStore(path, identity)
                self.assertEqual(file_digest(path/"run.json"), before)
            new_path = Path(directory)/"grouped_new"
            with store_lock(new_path):
                with wrapper.grouped_execution(4):
                    identity = dict(data={"synthetic": True}, recipe=self.original.recipe(),
                                    training_code=self.original.training_code_hashes())
                    ControlStore(new_path, identity)
                    ControlStore(new_path, identity)  # Same execution identity may resume.
                before = file_digest(new_path/"run.json")
                with wrapper.grouped_execution(8):
                    changed = dict(identity, recipe=self.original.recipe())
                    with self.assertRaisesRegex(ReplayError, "identity collision"):
                        ControlStore(new_path, changed)
                self.assertEqual(file_digest(new_path/"run.json"), before)

    def test_terminal_budget_state_is_reused_without_new_training_or_budget(self):
        metadata = dict(status="budget_exhausted", step=130, spent_seconds=300.2477)
        store = types.SimpleNamespace(read=lambda mode: (deepcopy(metadata), {}),
                                      write=mock.Mock(side_effect=AssertionError("terminal state must remain immutable")))
        with wrapper.grouped_execution(8), mock.patch.object(self.original, "make_student",
                side_effect=AssertionError("must not initialize another student")):
            result = self.original.run_control(None, store, "full_phase", 0, None, None, 0, expected_code={})
        self.assertEqual(result["metadata"], metadata)
        self.assertTrue(result["reused_terminal"])
        store.write.assert_not_called()

    def test_main_forwards_fixed_options_and_restores_argv_on_failure(self):
        argv = ["--dataset", "fixed_replay", "--run", "grouped_test_r1", "--output", "result.json",
                "--control", "phase_ablation", "--group-size", "8", "--max-seconds", "330"]
        previous = sys.argv
        def execute():
            self.assertEqual(sys.argv[1:], ["--dataset", "fixed_replay", "--run", "grouped_test_r1",
                "--output", "result.json", "--control", "phase_ablation", "--max-seconds", "330"])
            self.assertEqual(self.original.recipe()["execution"]["group_size"], 8)
            raise RuntimeError("synthetic original-main failure")
        with mock.patch.object(self.original, "main", side_effect=execute):
            with self.assertRaisesRegex(RuntimeError, "original-main failure"):
                wrapper.main(argv)
        self.assertIs(sys.argv, previous)
        self.assert_restored()

    def test_legacy_run_name_and_missing_explicit_group_are_rejected(self):
        argv = ["--dataset", "fixed_replay", "--run", "legacy_run", "--output", "result.json",
                "--control", "full_phase"]
        with mock.patch.object(self.original, "main", side_effect=AssertionError("must not run")):
            for addition in ([], ["--group-size", "4"]):
                with self.subTest(addition=addition), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    wrapper.main(argv+addition)
        self.assert_restored()


if __name__ == "__main__":
    unittest.main()
