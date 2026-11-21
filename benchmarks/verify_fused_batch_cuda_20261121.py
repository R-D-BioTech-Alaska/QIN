"""Run the original nineteen checks and forty fused-batch acceptance cases."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys, tempfile, time, traceback
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
TEST_TIMEOUT_SECONDS = 60
BATCH_TEST = "test_cuda_batch_is_bit_exact_and_counts_only_actual_weight_transfers"
SELECTION = ["tests/test_gguf_cuda.py", "tests/test_weight_memory_batch.py::" + BATCH_TEST,
             "tests/test_gguf_cuda_batch.py"]
sys.path.insert(0, str(ROOT))

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def identities(paths):
    result = {}
    for path in paths:
        stat = path.stat()
        result[str(path)] = dict(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                device=stat.st_dev, inode=stat.st_ino)
    return result
def hashes():
    files = list((ROOT / "qin").glob("*.py"))
    files += [ROOT / "tests" / name for name in
              ("test_gguf_cuda.py", "test_weight_memory_batch.py", "test_weight_memory.py",
               "test_gguf_cuda_batch.py")]
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in files}
def no_listener():
    import psutil
    if any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == 8261
           for c in psutil.net_connections(kind="tcp")):
        raise RuntimeError("port 8261 is occupied; refusing CUDA tests beside the QIN service")
def captured_text(value):
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")
def test_counts(path):
    cases = ET.parse(path).getroot().findall(".//testcase")
    return dict(total=len(cases), failed=sum(c.find("failure") is not None for c in cases),
        errors=sum(c.find("error") is not None for c in cases), skipped=sum(c.find("skipped") is not None for c in cases),
        kernel=sum(c.get("classname", "").split(".")[-1] == "test_gguf_cuda" for c in cases),
        batch=sum(c.get("classname", "").split(".")[-1] == "test_weight_memory_batch"
                  and c.get("name", "").split("[", 1)[0] == BATCH_TEST for c in cases),
        fused_batch_cpu=sum(c.get("classname", "").split(".")[-1] == "test_gguf_cuda_batch"
                            and not c.get("name", "").startswith("test_cuda_") for c in cases),
        fused_batch_cuda=sum(c.get("classname", "").split(".")[-1] == "test_gguf_cuda_batch"
                             and c.get("name", "").startswith("test_cuda_") for c in cases))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith(".json"):
        raise ValueError("output must be a new JSON basename")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists(): raise FileExistsError("preserve prior receipt: " + str(output))
    started, monitor, temporary, checkpoints, failure = time.perf_counter(), None, None, [], None
    receipt = dict(schema="qin.fused_batch_cuda_gate.v1", started_utc=datetime.now(timezone.utc).isoformat(),
        passed=False, selection=SELECTION, expected_tests=59, timeout_seconds=TEST_TIMEOUT_SECONDS,
        benchmark_sha256=digest(Path(__file__)), cuda_test_flag_scope="pytest_child_environment_only",
        subprocess_exited=False, installed_checkpoint_access="runner stat checks only; tests use synthetic GGUF fixtures",
        full_checkpoint_sha256_recomputed=False, model_generation_requested=False)
    try:
        no_listener()
        receipt["source_test_hashes_before"] = hashes()
        from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
        checkpoints = [STAGING_ROOT / ("sha256-" + digest) for digest in EXPECTED_BLOB_DIGESTS]
        receipt["checkpoint_identities_before"] = identities(checkpoints)
        receipt["gpu_uuid_before"] = cuda_device_uuid(0)
        monitor = NvmlDeviceMemory(receipt["gpu_uuid_before"])
        receipt["global_memory_before"] = monitor.read()
        if receipt["global_memory_before"]["free_bytes"] < 1 << 30:
            raise RuntimeError("less than 1 GiB observed global GPU free memory")
        environment = os.environ.copy()
        environment["QIN_TEST_FUSED_CUDA"] = "1"
        with tempfile.TemporaryDirectory(prefix="qin-fused-batch-cuda-") as directory:
            temporary = Path(directory)
            report = temporary / "pytest.xml"
            command = [sys.executable, "-m", "pytest", "-q", "-ra", *SELECTION,
                       "--junitxml=" + str(report), "--basetemp=" + str(temporary / "fixtures")]
            receipt["command"] = command
            no_listener()  # Recheck immediately before creating the child.
            try:
                completed = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                    text=True, encoding="utf-8", errors="replace", timeout=TEST_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as exc:
                receipt["pytest"] = dict(exit_code=None, timed_out=True,
                    stdout=captured_text(exc.stdout), stderr=captured_text(exc.stderr))
                receipt["subprocess_exited"] = True  # subprocess.run kills and waits on timeout.
                raise
            receipt["subprocess_exited"] = True
            receipt["pytest"] = dict(exit_code=completed.returncode, timed_out=False,
                stdout=completed.stdout, stderr=completed.stderr)
            counts = test_counts(report)
            receipt["pytest"]["counts"] = counts
            receipt["passed"] = completed.returncode == 0 and counts == dict(
                total=59, failed=0, errors=0, skipped=0, kernel=15, batch=4,
                fused_batch_cpu=12, fused_batch_cuda=28)
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        try:
            if monitor is not None:
                receipt["gpu_uuid_after"] = cuda_device_uuid(0)
                receipt["global_memory_after"] = monitor.read()
                receipt["gpu_identity_unchanged"] = receipt["gpu_uuid_before"] == receipt["gpu_uuid_after"]
            receipt["source_test_hashes_after"] = hashes()
            receipt["source_tests_unchanged"] = receipt.get("source_test_hashes_before") == receipt["source_test_hashes_after"]
            receipt["checkpoint_identities_after"] = identities(checkpoints)
            receipt["checkpoint_stat_identities_unchanged"] = receipt.get("checkpoint_identities_before") == receipt["checkpoint_identities_after"]
            receipt["temporary_test_files_removed"] = temporary is None or not temporary.exists()
        except Exception as exc:
            receipt["final_verification_error"] = str(exc); failure = failure or exc
        finally:
            if monitor is not None:
                try: monitor.close(); receipt["nvml_monitor_closed"] = True
                except Exception as exc: receipt["monitor_close_error"] = str(exc); failure = failure or exc
        receipt["passed"] &= failure is None and all(receipt.get(key, False) for key in (
            "subprocess_exited", "temporary_test_files_removed", "nvml_monitor_closed",
            "gpu_identity_unchanged", "source_tests_unchanged", "checkpoint_stat_identities_unchanged"))
        receipt["elapsed_seconds"] = time.perf_counter() - started
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle: json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT " + str(output), flush=True)
    if failure: raise failure
    return 0 if receipt["passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
