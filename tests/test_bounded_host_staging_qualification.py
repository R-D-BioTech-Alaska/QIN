"""Pure guard tests; these do not start a subprocess or touch CUDA/models."""
from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("bounded_host_staging_qualification",
    ROOT / "benchmarks/verify_bounded_host_staging_20261121.py")
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


class QualificationControls(unittest.TestCase):
    def test_only_new_plain_json_names_are_allowed(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)):
            for name in ("../receipt.json", "/receipt.json", "x\\y.json", "receipt", ".json", "x:receipt.json"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    driver.output_path(name)
            path = driver.output_path("new_r1.json")
            path.parent.mkdir(parents=True)
            path.write_text("preserve me")
            with self.assertRaises(FileExistsError):
                driver.output_path("new_r1.json")
            self.assertEqual(path.read_text(), "preserve me")

    def test_changed_critical_source_fails_before_torch_or_model_work(self):
        with mock.patch.object(driver, "hashes", return_value={}), \
             mock.patch.object(driver, "no_listener") as inspect, \
             mock.patch.dict(sys.modules, {"torch": None}):
            observed = driver.worker(time.perf_counter() + 1, {"output": "guard.json", "max_seconds": 120})
        self.assertFalse(observed["qualified"])
        self.assertFalse(observed["runtime_created"])
        self.assertFalse(observed["preserved"])
        self.assertIn("critical native source", observed["failure"]["message"])
        inspect.assert_not_called()

    def test_supervisor_refuses_listener_without_starting_worker(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)), \
             mock.patch.object(driver, "no_listener", side_effect=RuntimeError("listener present")), \
             mock.patch.object(driver.subprocess, "Popen") as spawn, redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--output", "refused.json"]), 1)
            spawn.assert_not_called()
            observed = json.loads((Path(directory) / "benchmarks/results/refused.json").read_bytes())
            self.assertFalse(observed["qualified"])
            self.assertFalse(observed["supervisor"]["worker_started"])

    def test_supervisor_kills_only_its_one_timed_out_worker_before_300_seconds(self):
        created = []

        class Process:
            pid = 10203
            returncode = None

            def __init__(self, command, **kwargs):
                created.append(self)
                self.waits, self.kills = [], 0

            def wait(self, timeout):
                self.waits.append(timeout)
                if self.kills == 0:
                    raise subprocess.TimeoutExpired("owned worker", timeout)
                self.returncode = -9

            def kill(self):
                self.kills += 1

            def poll(self):
                return self.returncode

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)), \
             mock.patch.object(driver, "no_listener"), mock.patch.object(driver.subprocess, "Popen", Process), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--output", "timeout.json", "--max-seconds", "270"]), 1)
            observed = json.loads((Path(directory) / "benchmarks/results/timeout.json").read_bytes())
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].kills, 1)
            self.assertLessEqual(created[0].waits[0], 290)
            self.assertTrue(observed["supervisor"]["worker_killed_after_timeout"])
            self.assertTrue(observed["supervisor"]["worker_exited"])
            self.assertTrue(observed["supervisor"]["temporary_files_removed"])
            self.assertFalse(observed["supervisor"]["service_processes_touched"])
            self.assertFalse(observed["qualified"])

    def test_completed_correct_but_slower_result_retains_its_measurement(self):
        class Process:
            pid = 10204
            returncode = None

            def __init__(self, command, **kwargs):
                target = Path(command[command.index("--worker-result") + 1])
                target.write_text(json.dumps({"schema": "qin.bounded_host_staging_qualification.v1",
                    "qualified": True, "performance_evaluated": True,
                    "performance": {"at_least_five_percent_faster_than_all_controls": False}}))

            def wait(self, timeout):
                self.returncode = 0

            def poll(self):
                return self.returncode

            def kill(self):
                raise AssertionError("completed worker must not be killed")

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)), \
             mock.patch.object(driver, "no_listener"), mock.patch.object(driver.subprocess, "Popen", Process), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--output", "slower.json"]), 0)
            observed = json.loads((Path(directory) / "benchmarks/results/slower.json").read_bytes())
            self.assertTrue(observed["qualified"])
            self.assertTrue(observed["performance_evaluated"])
            self.assertFalse(observed["performance"]["at_least_five_percent_faster_than_all_controls"])

    def test_failed_worker_exit_cannot_keep_a_qualified_receipt(self):
        class Process:
            pid = 10205
            returncode = None

            def __init__(self, command, **kwargs):
                target = Path(command[command.index("--worker-result") + 1])
                target.write_text(json.dumps({"schema": "qin.bounded_host_staging_qualification.v1",
                    "qualified": True}))

            def wait(self, timeout):
                self.returncode = 1

            def poll(self):
                return self.returncode

            def kill(self):
                raise AssertionError("exited worker must not be killed")

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)), \
             mock.patch.object(driver, "no_listener"), mock.patch.object(driver.subprocess, "Popen", Process), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--output", "failed.json"]), 1)
            observed = json.loads((Path(directory) / "benchmarks/results/failed.json").read_bytes())
            self.assertFalse(observed["qualified"])

    def test_overlong_work_budget_is_rejected_without_spawning(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)), \
             mock.patch.object(driver.subprocess, "Popen") as spawn:
            for value in ("119", "271", "300"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    driver.main(["--output", "invalid.json", "--max-seconds", value])
            spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
