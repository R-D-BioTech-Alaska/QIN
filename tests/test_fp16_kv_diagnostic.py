"""No GPU/model/process/HTTP execution: KV conversion and experiment gate tests."""
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks" / "diagnose_fp16_kv_compatibility.py"
SPEC = importlib.util.spec_from_file_location("qin_fp16_kv_diagnostic_tested", SOURCE)
diag = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diag)


class Tensor:
    def __init__(self, values, dtype=np.float32):
        self.values = np.asarray(values, dtype=dtype)
        self.dtype = self.values.dtype

    def to(self, *, dtype):
        return Tensor(self.values, dtype)

    def numel(self):
        return self.values.size


def distributions():
    reference_ids = [diag.REFERENCE_WINNER, diag.FP32_WINNER, *range(100, 118)]
    baseline_ids = [diag.FP32_WINNER, diag.REFERENCE_WINNER, *range(100, 116), 200, 201]
    reference = [{"id": token_id, "logprob": -2.65 - rank * 0.1}
                 for rank, token_id in enumerate(reference_ids)]
    indexed = {row["id"]: row for row in reference}
    baseline = {"native_top20": [
        {"id": token_id, "logprob": indexed.get(token_id, {"logprob": -5})["logprob"] + 0.2}
        for token_id in baseline_ids]}
    candidate = [{"id": token_id, "logprob": indexed[token_id]["logprob"] + 0.001}
                 for token_id in reference_ids]
    values = {row["id"]: dict(row) for row in candidate}
    values.update({token_id: {"id": token_id, "logprob": -5.2} for token_id in (200, 201)})
    return baseline, reference, candidate, values


class RoundingTests(unittest.TestCase):
    def test_only_current_kv_are_rounded_and_original_is_restored(self):
        original = Mock(return_value="original result")
        attention = SimpleNamespace(gqa_attention_step=original)
        torch = SimpleNamespace(float16=np.float16, float32=np.float32)
        q, gate, cache = object(), object(), object()
        k, v = Tensor([1.0003, -0.012345]), Tensor([3.14159, -7.0009])
        before_k, before_v = k.values.copy(), v.values.copy()
        with diag.fp16_kv_rounding(attention, torch) as counts:
            self.assertEqual(attention.gqa_attention_step(q, k, v, gate, cache), "original result")
            args = original.call_args.args
            self.assertIs(args[0], q)
            self.assertIs(args[3], gate)
            self.assertIs(args[4], cache)
            np.testing.assert_array_equal(args[1].values, before_k.astype(np.float16).astype(np.float32))
            np.testing.assert_array_equal(args[2].values, before_v.astype(np.float16).astype(np.float32))
            self.assertEqual(args[1].dtype, np.float32)
            np.testing.assert_array_equal(k.values, before_k)
            np.testing.assert_array_equal(v.values, before_v)
            self.assertEqual(counts["calls"], 1)
            self.assertEqual(counts["k_elements"], 2)
        self.assertIs(attention.gqa_attention_step, original)
        self.assertTrue(counts["restored"])

    def test_wrapper_restores_on_failure_and_refuses_non_fp32_inputs(self):
        original = Mock(side_effect=RuntimeError("controlled forward failure"))
        attention = SimpleNamespace(gqa_attention_step=original)
        torch = SimpleNamespace(float16=np.float16, float32=np.float32)
        with self.assertRaisesRegex(RuntimeError, "controlled forward failure"):
            with diag.fp16_kv_rounding(attention, torch):
                attention.gqa_attention_step(None, Tensor([1]), Tensor([2]), None, None)
        self.assertIs(attention.gqa_attention_step, original)
        original.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "FP32 insertion"):
            with diag.fp16_kv_rounding(attention, torch):
                attention.gqa_attention_step(None, Tensor([1], np.float16), Tensor([2]), None, None)
        original.assert_not_called()
        self.assertIs(attention.gqa_attention_step, original)


class ComparisonTests(unittest.TestCase):
    def test_fixed_common18_errors_and_full_candidate_sets_are_recorded(self):
        baseline, reference, candidate, values = distributions()
        report = diag.compare_candidates(baseline, reference, candidate, values)
        self.assertEqual(len(report["common18_ids"]), 18)
        self.assertAlmostEqual(report["fp32_common18_error"]["rmse"], 0.2)
        self.assertAlmostEqual(report["fp16_kv_common18_error"]["rmse"], 0.001)
        self.assertEqual(report["fp16_kv_reference20_error"]["count"], 20)
        self.assertEqual(len(report["candidate_union"]), 22)
        missing = next(row for row in report["candidate_union"] if row["id"] == 117)
        self.assertIsNone(missing["fp32"])
        self.assertTrue(report["qualification_allowed"])

    def test_choice_match_alone_and_rmse_gain_alone_cannot_enable_qualification(self):
        baseline, reference, candidate, values = distributions()
        bad = deepcopy(values)
        for row in bad.values():
            row["logprob"] += 1
        result = diag.compare_candidates(baseline, reference, candidate, bad)
        self.assertTrue(result["gates"]["sixth_token_matches"])
        self.assertFalse(result["qualification_allowed"])
        result = diag.compare_candidates(baseline, reference, [candidate[1], candidate[0], *candidate[2:]], values)
        self.assertTrue(result["gates"]["common18_rmse_improves"])
        self.assertFalse(result["qualification_allowed"])

    def test_changed_common_set_is_refused(self):
        baseline, reference, candidate, values = distributions()
        baseline["native_top20"][-3]["id"] = 300
        with self.assertRaisesRegex(RuntimeError, "18 tokens"):
            diag.compare_candidates(baseline, reference, candidate, values)


class PlanTests(unittest.TestCase):
    def plan(self, allowed, calls=96):
        receipt, runtime = {}, object()
        attention = SimpleNamespace(gqa_attention_step=Mock())
        original = attention.gqa_attention_step
        def measure(*unused):
            receipt["rounding_wrapper"]["calls"] = calls
            return {"comparison": {"qualification_allowed": allowed}}
        case = {"token_ids_match": True, "all_token_bytes_match": True, "response_text_matches": True}
        with (patch.object(diag, "sixth_token", side_effect=measure),
              patch.object(diag, "qualify_case", return_value=case) as qualify):
            diag.runtime_plan(runtime, {}, {}, [], {"arabic": [1], "english": [2]},
                              object(), attention, object(), 1000, receipt)
        self.assertIs(attention.gqa_attention_step, original)
        self.assertTrue(receipt["rounding_wrapper"]["restored"])
        return receipt, runtime, qualify

    def test_failed_gate_stops_without_any_full_generation(self):
        receipt, _, qualify = self.plan(False)
        qualify.assert_not_called()
        self.assertEqual(receipt["qualification_cases"], [])
        self.assertFalse(receipt["full_reference_acceptance_passed"])

    def test_passed_gate_runs_only_arabic_and_english_on_the_same_runtime(self):
        receipt, runtime, qualify = self.plan(True)
        self.assertEqual(qualify.call_count, 2)
        self.assertEqual([call.args[1] for call in qualify.call_args_list], ["arabic", "english"])
        self.assertTrue(all(call.args[0] is runtime for call in qualify.call_args_list))
        self.assertTrue(receipt["full_reference_acceptance_passed"])

    def test_unused_rounding_wrapper_cannot_claim_a_completed_control(self):
        with self.assertRaisesRegex(RuntimeError, "all 16 attention insertions"):
            self.plan(False, calls=0)


class PreflightAndReceiptTests(unittest.TestCase):
    def test_os_listener_check_fails_closed_on_any_listener_or_query_error(self):
        fake = SimpleNamespace(CONN_LISTEN="LISTEN", net_connections=Mock(return_value=[]))
        with patch.dict(sys.modules, {"psutil": fake}):
            diag.no_listener()
            fake.net_connections.return_value = [SimpleNamespace(status="LISTEN", laddr=("::", 8261))]
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                diag.no_listener()
            fake.net_connections.side_effect = PermissionError("query denied")
            with self.assertRaisesRegex(RuntimeError, "cannot verify"):
                diag.no_listener()

    def receipt_environment(self):
        temp = tempfile.TemporaryDirectory(prefix="qin_kv_receipt_")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "qin").mkdir()
        (root / "qin" / "runtime.py").write_text("# preserved fake source\n")
        artifact = root / diag.ARTIFACT
        artifact.parent.mkdir(parents=True)
        artifact.write_text("{}\n")
        results = root / "benchmarks" / "results"
        results.mkdir(parents=True)
        for name in (diag.FP32_RECEIPT, diag.REFERENCE_RECEIPT):
            (results / name).write_text("{}\n")
        checkpoint = root / "fake-checkpoint"
        checkpoint.write_bytes(b"preserved checkpoint placeholder")
        return root, checkpoint, results

    def test_failure_always_writes_identity_receipt_without_overwriting_old_result(self):
        root, checkpoint, results = self.receipt_environment()
        with (patch.object(diag, "ROOT", root), patch.object(diag, "selected_checkpoint", return_value=checkpoint),
              patch.object(diag, "load_inputs", return_value=({}, {})),
              patch.object(diag, "run_experiment", side_effect=RuntimeError("preflight refused")) as run,
              patch("sys.stdout", new=io.StringIO())):
            self.assertEqual(diag.main(["--output", "new.json"]), 1)
            saved = (results / "new.json").read_bytes()
            report = json.loads(saved)
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["source_and_artifact_unchanged"])
            self.assertFalse(report["full_reference_acceptance_passed"])
            with self.assertRaises(FileExistsError):
                diag.main(["--output", "new.json"])
            self.assertEqual((results / "new.json").read_bytes(), saved)
            self.assertEqual(run.call_count, 1)

    def test_source_change_invalidates_an_otherwise_completed_receipt(self):
        root, checkpoint, results = self.receipt_environment()
        def changed(*args):
            (root / "qin" / "runtime.py").write_text("# changed fake source\n")
            args[4]["full_reference_acceptance_passed"] = True
        with (patch.object(diag, "ROOT", root), patch.object(diag, "selected_checkpoint", return_value=checkpoint),
              patch.object(diag, "load_inputs", return_value=({}, {})),
              patch.object(diag, "run_experiment", side_effect=changed),
              patch("sys.stdout", new=io.StringIO())):
            self.assertEqual(diag.main(["--output", "changed.json"]), 1)
        report = json.loads((results / "changed.json").read_text())
        self.assertFalse(report["source_and_artifact_unchanged"])
        self.assertFalse(report["full_reference_acceptance_passed"])


class QualificationTests(unittest.TestCase):
    def test_qualification_uses_exact_prompt_eight_tokens_and_clears_sequence_only(self):
        expected = list(range(8))
        result = {"token_ids": expected, "finish_reason": "length", "text": "ABCDEFGH"}
        stats = {"host_resident_bytes": 1, "host_budget_bytes": 24 * diag.GIB,
                 "gpu_resident_bytes": 1, "gpu_budget_bytes": 6 * diag.GIB,
                 "pinned_host_resident_bytes": 1, "pinned_host_budget_bytes": 12 * diag.GIB,
                 "peak_decode_workspace_estimate": 1, "workspace_budget_bytes": 256 << 20}
        runtime = Mock()
        runtime.generate.return_value = result
        runtime.tokenizer.decode_bytes.return_value = b"ABCDEFGH"
        runtime.decoder.weight_memory.stats.return_value = stats
        torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=Mock()))
        response = {"response": "ABCDEFGH", "logprobs": [{"bytes": [i]} for i in b"ABCDEFGH"]}
        reference = {"references": {"arabic": {"response": response}}}
        with (patch.object(diag, "no_listener"), patch.object(diag.threading, "Timer")):
            record = diag.qualify_case(runtime, "arabic", reference, expected, torch, time.perf_counter() + 60)
        runtime.reset_sequence.assert_called_once()
        self.assertEqual(runtime.generate.call_args.args, (diag.ARABIC,))
        self.assertEqual(runtime.generate.call_args.kwargs["max_new_tokens"], 8)
        self.assertEqual(runtime.generate.call_args.kwargs["temperature"], 0)
        runtime.close.assert_not_called()
        self.assertTrue(record["token_ids_match"] and record["all_token_bytes_match"])


if __name__ == "__main__":
    unittest.main()
