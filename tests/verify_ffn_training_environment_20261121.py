"""Run exactly the 39 synthetic FFN trainer checks with the current Python.

The parent runs this fixed script as a bounded child, without a shell or -m.
No real replay, checkpoint weights, fitting experiment, or GPU work is requested.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("test_ffn_output_local_student", "test_ffn_replay_training_driver",
           "test_ffn_replay_training_store")
EXPECTED_TESTS, TIMEOUT_SECONDS, TEXT_LIMIT = 39, 90, 131072
MARKER = "QIN_FFN_TEST_RESULT "
EXPECTED_FILES = {
    "benchmarks/distill_ffn_up_replay_20261121.py": "58a262921fe906ded91e0e98b621aa5824ccf41e688d32e8655e145f545bdbbd",
    "benchmarks/ffn_output_local_student.py": "55c7a25ac09bbbb34c6bbc18fca09868a5fc848e2fcb5892054029e1df9f23e6",
    "benchmarks/ffn_replay_training_store.py": "cb7de11cd09261b9f6afaf0e12b61eefd1ed0a4c001fdfc7641ea016f2bc9a2c",
    "tests/test_ffn_output_local_student.py": "a3ce5d2f43b721d19c85eed1f4131329472808c11d3665b8eabcdbcc54494a21",
    "tests/test_ffn_replay_training_driver.py": "24c00642cbda0ab57f83b40ed2ee9d6299be02f40c84bec819105c47a2a29e0c",
    "tests/test_ffn_replay_training_store.py": "9ab59795739d5be0602fb971deaaef0843af6ff2ed5c4286d3b1cad5558fe871",
    "benchmarks/distill_learned_projection.py": "e45a02276e28aae3accd8ff0a7d77cfaf4c9ba516824da21dd699ab3b6e0159f",
}


def hashes():
    paths = [ROOT / name for name in EXPECTED_FILES] + sorted((ROOT / "qin").glob("*.py"))
    paths.append(Path(__file__).resolve())
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def worker():
    import importlib.util
    import unittest
    sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks"), str(ROOT / "tests")]
    torch_available = importlib.util.find_spec("torch") is not None
    cuda_before, cuda_after, torch_version = False, False, None
    if torch_available:
        import torch
        torch_version = str(torch.__version__)
        cuda_before = torch.cuda.is_initialized()
        if cuda_before:
            raise RuntimeError("synthetic CPU verification refuses an initialized CUDA context")
        torch.set_num_threads(4)
    suite = unittest.defaultTestLoader.loadTestsFromNames(MODULES)
    discovered = suite.countTestCases()
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(suite)
    if torch_available:
        cuda_after = torch.cuda.is_initialized()
    counts = dict(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                  skipped=len(result.skipped), expected_failures=len(result.expectedFailures),
                  unexpected_successes=len(result.unexpectedSuccesses))
    passed = (torch_available and not cuda_before and not cuda_after
        and discovered == EXPECTED_TESTS and counts == dict(tests=EXPECTED_TESTS,
            failures=0, errors=0, skipped=0, expected_failures=0, unexpected_successes=0))
    report = dict(passed=passed, discovered=discovered, counts=counts,
        torch_available=torch_available, torch_version=torch_version,
        cuda_initialized_before=cuda_before, cuda_initialized_after=cuda_after,
        failed_ids=[case.id() for case, _ in result.failures],
        error_ids=[case.id() for case, _ in result.errors],
        skipped=[dict(test=case.id(), reason=reason) for case, reason in result.skipped])
    print(MARKER + json.dumps(report, allow_nan=False), flush=True)
    return 0 if passed else 1


def text(value):
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker()
    if (Path(args.output).name != args.output or not args.output.endswith(".json")
            or len(args.output) > 120):
        raise ValueError("a new bounded JSON receipt basename is required")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve previous verification receipt")
    started, failure, temporary = time.perf_counter(), None, None
    overrides = dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                     PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    receipt = dict(schema="qin.ffn_training_environment_verification.v1", passed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), modules=list(MODULES),
        expected_tests=EXPECTED_TESTS, child_timeout_seconds=TIMEOUT_SECONDS,
        python_executable=sys.executable, python_version=sys.version,
        child_environment_overrides=overrides, subprocess_exited=False,
        model_generation_requested=False, real_checkpoint_access_requested=False,
        real_replay_access_requested=False, real_candidate_training_requested=False,
        gpu_execution_requested=False)
    try:
        receipt["source_test_hashes_before"] = hashes()
        for name, expected in EXPECTED_FILES.items():
            if receipt["source_test_hashes_before"][name] != expected:
                raise ValueError("frozen trainer verification input differs: " + name)
        temporary_root = ROOT / "runtime/verification"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-ffn-tests-", dir=temporary_root) as directory:
            temporary = Path(directory)
            environment = os.environ.copy()
            environment.update(overrides)
            environment.update(TMP=str(temporary), TEMP=str(temporary), TMPDIR=str(temporary))
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker"]
            receipt["command"] = command
            try:
                run = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                    text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as exc:
                receipt["subprocess_exited"] = True  # run kills and waits before raising.
                receipt["child"] = dict(timed_out=True, exit_code=None,
                    stdout=text(exc.stdout)[-TEXT_LIMIT:], stderr=text(exc.stderr)[-TEXT_LIMIT:])
                raise
            receipt["subprocess_exited"] = True
            receipt["child"] = dict(timed_out=False, exit_code=run.returncode,
                stdout=run.stdout[-TEXT_LIMIT:], stderr=run.stderr[-TEXT_LIMIT:],
                output_truncated=len(run.stdout) > TEXT_LIMIT or len(run.stderr) > TEXT_LIMIT)
            records = [line[len(MARKER):] for line in run.stdout.splitlines() if line.startswith(MARKER)]
            if len(records) != 1:
                raise RuntimeError("fixed child did not produce exactly one test result")
            receipt["tests"] = json.loads(records[0])
            receipt["passed"] = run.returncode == 0 and receipt["tests"].get("passed") is True
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=6))
    finally:
        try:
            receipt["source_test_hashes_after"] = hashes()
            receipt["source_tests_unchanged"] = receipt.get("source_test_hashes_before") == receipt["source_test_hashes_after"]
        except Exception as exc:
            failure = failure or exc
            receipt["final_identity_error"] = str(exc)
        receipt["temporary_test_files_removed"] = temporary is None or not temporary.exists()
        receipt["elapsed_seconds"] = time.perf_counter()-started
        receipt["passed"] &= failure is None and all(receipt.get(key, False) for key in (
            "subprocess_exited", "source_tests_unchanged", "temporary_test_files_removed"))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("QIN_FFN_VERIFICATION " + json.dumps(dict(output=str(output), passed=receipt["passed"],
            counts=receipt.get("tests", {}).get("counts"), elapsed_seconds=receipt["elapsed_seconds"],
            failure=receipt.get("failure")), allow_nan=False), flush=True)
    return 2 if failure else (0 if receipt["passed"] else 1)


if __name__ == "__main__":
    raise SystemExit(main())
