"""Pure qualification guards; no Torch, checkpoint access, or GPU job."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import MethodType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import qualify_memory_improvements_20261121 as driver


def case():
    return dict(state=dict(position=12, completed_layers=64,
        layers=[dict(conv="a" * 64, memory="b" * 64) for _ in range(64)]),
        processed_ids=list(range(12)), final_logits_sha256="c" * 64,
        synchronized_seconds=10.0,
        result=dict(token_ids=list(range(8)), text="المط", finish_reason="length",
            metrics=dict(prefill_seconds=2.0, decode_step_seconds=[1.0] * 7)))


class Memory:
    def _cuda_available_bytes(self):
        return 42


class QualificationTests(unittest.TestCase):
    def test_original_and_candidate_selection_restore_class_method_on_exception(self):
        memory, switches = Memory(), []
        prior = memory._cuda_available_bytes
        for original in (True, False):
            with self.subTest(original=original):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    with driver.allocator_path(memory, original, switches, "case"):
                        expected = driver.original_allocator_lookup if original else Memory._cuda_available_bytes
                        self.assertIs(memory._cuda_available_bytes.__func__, expected)
                        raise RuntimeError("injected")
                self.assertEqual(memory._cuda_available_bytes, prior)
                self.assertNotIn("_cuda_available_bytes", memory.__dict__)
                self.assertTrue(switches[-1]["restored"])

    def test_existing_instance_override_is_restored_after_candidate(self):
        memory, switches = Memory(), []
        saved = MethodType(lambda self: 123, memory)
        memory._cuda_available_bytes = saved
        with driver.allocator_path(memory, False, switches, "candidate"):
            self.assertEqual(memory._cuda_available_bytes(), 42)
        self.assertIs(memory._cuda_available_bytes, saved)
        self.assertTrue(switches[0]["restored"])

    def test_full_state_requires_every_layer_and_processed_position(self):
        self.assertTrue(driver.full_state(case()))
        for field in ("layer", "position", "digest", "completed"):
            with self.subTest(field=field):
                value = case()
                if field == "layer": value["state"]["layers"].pop()
                if field == "position": value["state"]["position"] = 11
                if field == "digest": value["state"]["layers"][63]["memory"] = "bad"
                if field == "completed": value["state"]["completed_layers"] = 63
                self.assertFalse(driver.full_state(value))

    def test_exact_pair_detects_each_numerical_or_output_mismatch(self):
        left = case()
        self.assertTrue(driver.exact_pair(left, copy.deepcopy(left)))
        for field in ("state", "logits", "processed", "ids", "text", "finish"):
            with self.subTest(field=field):
                right = copy.deepcopy(left)
                if field == "state": right["state"]["layers"][63]["memory"] = "d" * 64
                if field == "logits": right["final_logits_sha256"] = "d" * 64
                if field == "processed": right["processed_ids"][-1] += 1
                if field == "ids": right["result"]["token_ids"][-1] += 1
                if field == "text": right["result"]["text"] += "\u200e"
                if field == "finish": right["result"]["finish_reason"] = "stop"
                self.assertFalse(driver.exact_pair(left, right))

    def test_reference_without_historical_state_still_checks_logits_and_utf8(self):
        value = case()
        reference = dict(result=copy.deepcopy(value["result"]), final_logits_sha256=value["final_logits_sha256"])
        self.assertTrue(driver.reference_matches(value, reference))
        reference["final_state"] = copy.deepcopy(value["state"])
        reference["final_state"]["layers"][63]["memory"] = "d" * 64
        self.assertFalse(driver.reference_matches(value, reference))
        del reference["final_state"]
        reference["result"]["text"] += "\u200e"
        self.assertFalse(driver.reference_matches(value, reference))

    def test_request_and_decode_ratios_remain_separate(self):
        before, candidate, after = case(), case(), case()
        candidate["synchronized_seconds"] = 5.0
        candidate["result"]["metrics"]["decode_step_seconds"] = [.25] * 7
        observed = driver.performance(before, candidate, after)
        self.assertEqual(observed["request_speedup_vs_before"], 2)
        self.assertEqual(observed["decode_speedup_vs_before"], 4)
        self.assertTrue(observed["at_least_five_percent_faster_than_both_controls"])
        self.assertFalse(observed["repeatable_speedup_established"])

    def test_timing_rejects_missing_steps_and_nonpositive_or_nonfinite_values(self):
        for invalid in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(value=invalid):
                value = case()
                value["result"]["metrics"]["decode_step_seconds"][3] = invalid
                with self.assertRaises(ValueError): driver.performance(case(), value, case())
        value = case()
        value["result"]["metrics"]["decode_step_seconds"].pop()
        with self.assertRaises(ValueError): driver.performance(case(), value, case())

    def run_supervisor(self, kind):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            class Process:
                pid = 123
                returncode = 1
                def __init__(self, command, **kwargs):
                    target = Path(command[command.index("--worker-result") + 1])
                    observed = dict(schema=driver.SCHEMA, qualified=False, partial=True,
                                    failure=dict(type="PrimaryFailure", message="retain this"))
                    if kind == "partial": target = target.with_name("partial.json")
                    if kind == "invalid_partial":
                        target = target.with_name("partial.json")
                        observed["qualified"] = True
                    target.write_text("" if kind == "empty" else json.dumps(observed), encoding="utf-8")
                def wait(self, timeout): return self.returncode
                def poll(self): return self.returncode
            with patch.object(driver, "ROOT", root), patch.object(driver.staging, "ROOT", root), \
                    patch.object(driver.staging, "no_listener"), patch.object(driver.subprocess, "Popen", Process):
                result = driver.main(["--output", "test.json"])
            return result, json.loads((root / "benchmarks/results/test.json").read_text())

    def test_partial_cannot_qualify_and_retains_primary_failure(self):
        result, receipt = self.run_supervisor("partial")
        self.assertEqual(result, 1)
        self.assertFalse(receipt["qualified"])
        self.assertEqual(receipt["failure"]["type"], "PrimaryFailure")
        self.assertEqual(receipt["missing_worker_receipt"]["type"], "MissingWorkerReceipt")
        self.assertTrue(receipt["partial_worker_receipt_recovered"])

    def test_invalid_or_empty_worker_receipt_fails_closed(self):
        for kind in ("empty", "invalid_partial"):
            with self.subTest(kind=kind):
                result, receipt = self.run_supervisor(kind)
                self.assertEqual(result, 1)
                self.assertFalse(receipt["qualified"])
                self.assertEqual(receipt["supervisor_failure"]["type"], "ValueError")


if __name__ == "__main__":
    unittest.main()
