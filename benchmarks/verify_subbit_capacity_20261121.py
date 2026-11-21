"""Run only the sixteen synthetic shared-cut diagnostic checks on CPU."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys, tempfile, time, traceback
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ["tests/test_subbit_shared_cut_diagnostic.py"]
TIMEOUT_SECONDS = 90
EXPECTED_TESTS = 16
ARTIFACT = "runtime/structured/qin_learned_projection_distillation_20261121_r1.json"
ARTIFACT_SHA256 = "fa1915e14b8326c1967853bf8b0bbfade096370dd857ab1dc7b995c2c4de0d44"
EXPECTED_FILES = {
    "benchmarks/diagnose_subbit_shared_cut_20261121.py": "2e1ae3ac09ac2af8885c56a308a063b7169657c6db3f448ad8576b9a5185fa20",
    "tests/test_subbit_shared_cut_diagnostic.py": "07d714cdf0192985dc1dcb47e0e9f0ad95c85a19cec5eae4813bff1df5516b2f",
    "benchmarks/results/qin_learned_projection_distillation_20261121_r1.json": "78d9f591100fc71993c1a26ba84b9985f58fb55c9b9eda481f9158abf5232f11",
    "benchmarks/results/qin_learned_bank_fit_20261121.json": "2cdb320c9b9a6d64232f721a8afc7dd3719ae5330e2944dff8c6f70b1af7257f",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    files = sorted((ROOT / "qin").glob("*.py")) + [ROOT / name for name in EXPECTED_FILES]
    files += [Path(__file__).resolve(), ROOT / "benchmarks/distill_learned_projection.py", ROOT / "pyproject.toml"]
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in files}


def captured_text(value):
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")


def test_counts(path):
    cases = ET.parse(path).getroot().findall(".//testcase")
    return dict(tests=len(cases), failed=sum(c.find("failure") is not None for c in cases),
        errors=sum(c.find("error") is not None for c in cases),
        skipped=sum(c.find("skipped") is not None for c in cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith(".json"):
        raise ValueError("new JSON basename required")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve prior verification receipt")
    started, failure, temporary = time.perf_counter(), None, None
    artifact = ROOT / ARTIFACT
    overrides = dict(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="",
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    receipt = dict(schema="qin.subbit_capacity_verification.v1", passed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), selection=SELECTION,
        expected_tests=EXPECTED_TESTS, pytest_timeout_seconds=TIMEOUT_SECONDS,
        python_executable=sys.executable, python_version=sys.version,
        child_environment_overrides=overrides, subprocess_exited=False,
        model_generation_requested=False, checkpoint_access_requested=False,
        structured_candidate_training_requested=False, gpu_execution_requested=False)
    try:
        receipt["source_test_hashes_before"] = hashes()
        for name, expected in EXPECTED_FILES.items():
            if receipt["source_test_hashes_before"][name] != expected:
                raise ValueError("frozen verification input differs: " + name)
        receipt["artifact_sha256_before"] = digest(artifact)
        if receipt["artifact_sha256_before"] != ARTIFACT_SHA256:
            raise ValueError("original trained artifact differs")
        environment = os.environ.copy()
        environment.update(overrides)
        temporary_root = ROOT / "runtime/verification"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-subbit-capacity-", dir=temporary_root) as directory:
            temporary = Path(directory)
            xml = temporary / "pytest.xml"
            command = [sys.executable, "-m", "pytest", "-q", "-ra", "--noconftest",
                "-o", "addopts=", *SELECTION, "--junitxml=" + str(xml),
                "--basetemp=" + str(temporary / "fixtures")]
            receipt["command"] = command
            try:
                run = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                    text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as exc:
                receipt["pytest"] = dict(exit_code=None, timed_out=True,
                    stdout=captured_text(exc.stdout), stderr=captured_text(exc.stderr))
                receipt["subprocess_exited"] = True  # subprocess.run kills and waits on timeout.
                raise
            receipt["subprocess_exited"] = True
            receipt["pytest"] = dict(exit_code=run.returncode, timed_out=False,
                stdout=run.stdout, stderr=run.stderr)
            counts = test_counts(xml)
            receipt["pytest"]["counts"] = counts
            receipt["passed"] = run.returncode == 0 and counts == dict(
                tests=EXPECTED_TESTS, failed=0, errors=0, skipped=0)
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        try:
            receipt["source_test_hashes_after"] = hashes()
            receipt["source_tests_unchanged"] = receipt.get("source_test_hashes_before") == receipt["source_test_hashes_after"]
            receipt["artifact_sha256_after"] = digest(artifact)
            receipt["original_artifact_unchanged"] = (
                receipt.get("artifact_sha256_before") == receipt["artifact_sha256_after"] == ARTIFACT_SHA256)
        except Exception as exc:
            receipt["final_identity_error"] = str(exc)
            failure = failure or exc
        receipt["temporary_test_files_removed"] = temporary is None or not temporary.exists()
        receipt["elapsed_seconds"] = time.perf_counter() - started
        receipt["passed"] &= failure is None and all(receipt.get(key, False) for key in (
            "subprocess_exited", "source_tests_unchanged", "original_artifact_unchanged", "temporary_test_files_removed"))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT " + str(output), flush=True)
    if failure:
        raise failure
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
