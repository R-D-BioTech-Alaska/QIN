"""CPU-only checks of the owner-side CUDA gate's strict acceptance parser."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET


PATH = Path(__file__).resolve().parents[1] / "benchmarks/verify_inference_scaling_cuda_20261121.py"
SPEC = importlib.util.spec_from_file_location("_qin_scaling_cuda_gate_test", PATH)
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


def report(names, outcome=None):
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite")
    for identity in names:
        module, name = identity.split("::", 1)
        case = ET.SubElement(suite, "testcase", classname="tests." + module, name=name)
        if outcome and identity == outcome[0]:
            ET.SubElement(case, outcome[1])
    return ET.tostring(root, encoding="unicode")


class TestInferenceScalingCudaAcceptance(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch") is not None,
                         "Torch is required for the CPU CI collection preflight")
    def test_actual_pytest_collection_matches_fixed_parameterized_manifest(self):
        environment = os.environ.copy()
        environment.pop("QIN_TEST_FUSED_CUDA", None)
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment["PYTEST_ADDOPTS"] = ""
        environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        # Collection imports test modules but never executes a test or fixture.
        # The nested child cannot overwrite the outer CI run's JUnit report.
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
             *GATE.SELECTION], cwd=GATE.ROOT, env=environment, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        selected_files = {selection.split("::", 1)[0] for selection in GATE.SELECTION}
        collected = []
        for line in completed.stdout.splitlines():
            filename, separator, name = line.strip().partition("::")
            if separator and filename in selected_files:
                collected.append(Path(filename).stem + "::" + name)
        self.assertEqual(len(collected), 91, completed.stdout)
        self.assertEqual(len(set(collected)), 91, "duplicate collected test identities")
        self.assertEqual(set(collected), GATE.EXPECTED_CASES)

    def test_requires_every_fixed_case_and_zero_child_exit(self):
        names = sorted(GATE.EXPECTED_CASES)
        result = GATE.acceptance(report(names), 0)
        self.assertTrue(result["passed"])
        self.assertEqual(result["counts"]["total"], 91)
        self.assertEqual(result["counts"]["by_module"], {
            "test_gguf_cuda": 15, "test_weight_memory_batch": 4,
            "test_gguf_cuda_batch": 40, "test_gguf_cuda_streamlined": 28,
            "test_bounded_host_staging_cuda": 4})
        self.assertFalse(GATE.acceptance(report(names), 1)["passed"])

    def test_rejects_skipped_failed_or_errored_new_cases(self):
        names = sorted(GATE.EXPECTED_CASES)
        for module in ("test_gguf_cuda_streamlined", "test_bounded_host_staging_cuda"):
            identity = next(name for name in names if name.startswith(module + "::"))
            for outcome in ("skipped", "failure", "error"):
                with self.subTest(module=module, outcome=outcome):
                    self.assertFalse(GATE.acceptance(report(names, (identity, outcome)), 0)["passed"])

    def test_rejects_absent_new_cases_even_if_duplicate_or_unknown_keeps_total_91(self):
        names = sorted(GATE.EXPECTED_CASES)
        original = [name for name in names if not name.startswith(
            ("test_gguf_cuda_streamlined::", "test_bounded_host_staging_cuda::"))]
        self.assertEqual(len(original), 59)
        self.assertFalse(GATE.acceptance(report(original), 0)["passed"])
        for module in ("test_gguf_cuda_streamlined", "test_bounded_host_staging_cuda"):
            removed = next(name for name in names if name.startswith(module + "::"))
            remainder = [name for name in names if name != removed]
            for replacement in (remainder[0], module + "::test_unqualified_replacement"):
                with self.subTest(module=module, replacement=replacement):
                    result = GATE.acceptance(report(remainder + [replacement]), 0)
                    self.assertEqual(result["counts"]["total"], 91)
                    self.assertFalse(result["passed"])
                    self.assertIn(removed, result["missing_cases"])


if __name__ == "__main__":
    unittest.main()
