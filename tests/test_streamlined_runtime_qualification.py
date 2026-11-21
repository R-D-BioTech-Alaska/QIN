"""No Torch, network, model access, subprocess or GPU use in these controls."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("streamlined_qualification",
    ROOT / "benchmarks/qualify_streamlined_runtime_20261121.py")
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def exact_pair(a, b):
    # This control uses the helper's stated full comparison contract; production
    # imports and source-pins the existing implementation before GPU creation.
    return all(a[k] == b[k] for k in ("final_state", "final_logits_sha256", "processed_token_ids")) and all(
        a["result"][k] == b["result"][k] for k in ("token_ids", "text", "finish_reason"))


def case(seconds=2.0):
    return {"request": {"prompt": "example", "max_new_tokens": 8}, "input_token_ids": [1],
        "result": {"token_ids": list(range(8)), "text": "example", "finish_reason": "length",
            "usage": {"prompt_tokens": 1, "completion_tokens": 8, "total_tokens": 9},
            "metrics": {"prefill_seconds": .2, "decode_step_seconds": [seconds/8]*7}},
        "final_state": {"position": 8, "completed_layers": 64,
                        "layers": [{"conv": "a"*64, "memory": "b"*64} for _ in range(64)]},
        "final_logits_sha256": "c"*64, "processed_token_ids": list(range(8)),
        "synchronized_wall_seconds": seconds,
        "memory_before": {k: 0 for k in driver.WORK_COUNTERS},
        "memory_after": {k: 1 for k in driver.WORK_COUNTERS}}


class QualificationControls(unittest.TestCase):
    def test_only_new_plain_json_names_are_allowed(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)):
            for name in ("../receipt.json", "../x", "/receipt.json", "x\\y.json", "x.json/other", "receipt", ".json", "x:receipt.json"):
                with self.subTest(name=name), self.assertRaises(ValueError): driver.output_path(name)
            path = driver.output_path("new_r1.json")
            path.parent.mkdir(parents=True)
            path.write_text("preserve me")
            with self.assertRaises(FileExistsError): driver.output_path("new_r1.json")
            self.assertEqual(path.read_text(), "preserve me")

    def test_listener_refusal_requires_no_torch_or_http(self):
        psutil = SimpleNamespace(CONN_LISTEN="LISTEN", net_connections=lambda **kw: [
            SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(port=8261))])
        with mock.patch.dict(sys.modules, {"psutil": psutil, "torch": None}), self.assertRaisesRegex(RuntimeError, "root must"):
            driver.no_listener()

    def test_blocking_provider_assertion_rejects_every_staging_signal(self):
        original = SimpleNamespace(stats=lambda: {})
        self.assertTrue(driver.blocking_provider_only(original))
        for key, value in (("host_transfer_mode", "staged_async"), ("_staging", object()), ("_staging_capacity", 1)):
            current = SimpleNamespace(stats=lambda: {}, **{key: value})
            with self.subTest(key=key): self.assertFalse(driver.blocking_provider_only(current))
        for key, value in (("host_transfer_mode", "staged_blocking"), ("packed_staging_resident_bytes", 1),
                           ("packed_staging_capacity_bytes", 1), ("staged_transfer_windows", 1),
                           ("asynchronous_transfer_windows", 1)):
            with self.subTest(key=key):
                self.assertFalse(driver.blocking_provider_only(SimpleNamespace(stats=lambda: {key: value})))

    def test_backend_restored_even_on_case_error(self):
        old, new = SimpleNamespace(name="old"), SimpleNamespace(name="new")
        memory = SimpleNamespace(_fused_backend=old)
        switches = []
        with self.assertRaisesRegex(RuntimeError, "case failed"):
            with driver.selected_backend(memory, new, switches, "test"):
                self.assertIs(memory._fused_backend, new)
                raise RuntimeError("case failed")
        self.assertIs(memory._fused_backend, old)
        self.assertTrue(switches[0]["restored"])

    def test_slower_exact_result_stays_numerically_exact(self):
        with mock.patch.dict(sys.modules, {"qualify_prompt_batching_20261121": SimpleNamespace(exact_pair=exact_pair)}):
            result = driver.pair_findings(case(2), case(4))
            self.assertTrue(result["numerically_exact"])
            self.assertTrue(result["matched_work_and_transfer_counters"])
            self.assertEqual(result["performance"]["synchronized_wall_speedup"], .5)
            self.assertFalse(result["performance"]["candidate_faster_in_this_pair"])
            changed = case(1); changed["final_logits_sha256"] = "d"*64
            result = driver.pair_findings(case(2), changed)
            self.assertFalse(result["numerically_exact"])
            self.assertTrue(result["performance"]["candidate_faster_in_this_pair"])

    def test_invalid_timing_does_not_claim_speed(self):
        with mock.patch.dict(sys.modules, {"qualify_prompt_batching_20261121": SimpleNamespace(exact_pair=exact_pair)}):
            for value in (0, float("nan"), float("inf")):
                candidate = case(value)
                result = driver.pair_findings(case(), candidate)
                self.assertFalse(result["timing_values_valid"])
                self.assertNotIn("performance", result)

    def test_full_state_shape_is_required(self):
        original = case()
        self.assertTrue(driver.valid_state(original))
        short = deepcopy(original); short["final_state"]["layers"].pop()
        self.assertFalse(driver.valid_state(short))
        bad = deepcopy(original); bad["final_state"]["layers"][0]["conv"] = "not a hash"
        self.assertFalse(driver.valid_state(bad))

    def test_supervisor_refuses_listener_without_starting_worker(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)), \
             mock.patch.object(driver, "no_listener", side_effect=RuntimeError("listener present")), \
             mock.patch.object(driver.subprocess, "Popen") as spawn, redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--output", "refused.json"]), 1)
            spawn.assert_not_called()
            observed = json.loads((Path(directory)/"benchmarks/results/refused.json").read_bytes())
            self.assertFalse(observed["numerically_qualified"])
            self.assertFalse(observed["supervisor"]["worker_started"])

    def test_supervisor_kills_only_owned_timed_out_worker(self):
        created = []
        class Process:
            pid = 10203
            returncode = None
            def __init__(self, command, **kwargs):
                created.append(self); self.waits = []; self.kills = 0
            def wait(self, timeout):
                self.waits.append(timeout)
                if self.kills == 0: raise subprocess.TimeoutExpired("owned worker", timeout)
                self.returncode = -9
            def kill(self): self.kills += 1
            def poll(self): return self.returncode
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)), \
             mock.patch.object(driver, "no_listener"), mock.patch.object(driver.subprocess, "Popen", Process), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--output", "timeout.json"]), 1)
            observed = json.loads((Path(directory)/"benchmarks/results/timeout.json").read_bytes())
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].kills, 1)
            self.assertLessEqual(created[0].waits[0], 290)
            self.assertTrue(observed["supervisor"]["worker_killed_after_timeout"])
            self.assertTrue(observed["supervisor"]["worker_exited"])
            self.assertTrue(observed["supervisor"]["temporary_files_removed"])
            self.assertFalse(observed["supervisor"]["service_processes_touched"])
            self.assertFalse(observed["numerically_qualified"])

    def test_supervisor_preserves_correct_but_slower_completed_result(self):
        class Process:
            pid = 10204
            returncode = None
            def __init__(self, command, **kwargs):
                target = Path(command[command.index("--worker-result") + 1])
                target.write_text(json.dumps({"schema": "qin.streamlined_runtime_qualification.v1",
                    "numerically_qualified": True, "performance_evaluated": True,
                    "candidate_faster_in_both_observed_pairs": False}))
            def wait(self, timeout): self.returncode = 0
            def poll(self): return self.returncode
            def kill(self): raise AssertionError("completed worker must not be killed")
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(driver, "ROOT", Path(directory)), \
             mock.patch.object(driver, "no_listener"), mock.patch.object(driver.subprocess, "Popen", Process), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--output", "slower.json"]), 0)
            observed = json.loads((Path(directory)/"benchmarks/results/slower.json").read_bytes())
            self.assertTrue(observed["numerically_qualified"])
            self.assertTrue(observed["performance_evaluated"])
            self.assertFalse(observed["candidate_faster_in_both_observed_pairs"])
            self.assertEqual(observed["status"], "numerically_qualified")


if __name__ == "__main__":
    unittest.main()
