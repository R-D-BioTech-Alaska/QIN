"""Require all 91 native CUDA component cases in one bounded child process.

Extends the preserved 59-case runner with 28 streamlined-kernel cases and
four bounded-staging cases. This gate performs no installed-model inference
or speed qualification. The installed checkpoints are accessed by stat only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
TEST_TIMEOUT_SECONDS = 60
LEGACY_RUNNER = "benchmarks/verify_fused_batch_cuda_20261121.py"
BATCH_TEST = "test_cuda_batch_is_bit_exact_and_counts_only_actual_weight_transfers"
SELECTION = ["tests/test_gguf_cuda.py", "tests/test_weight_memory_batch.py::" + BATCH_TEST,
             "tests/test_gguf_cuda_batch.py", "tests/test_gguf_cuda_streamlined.py",
             "tests/test_bounded_host_staging_cuda.py"]
SOURCE_PINS = {
    "qin/gguf_cuda.py": "70590ab8b3a9c2c80b6371cb5dbe8ae4012c46d95e27da7b8649c27004107174",
    "qin/weight_memory.py": "129074cc390de6708345299f993adad21a441805f232e3714ddf573c3e2e62c5",
    "qin/qwen35_checkpoint.py": "8dba5d8db0ee9e13763776d3b09ba6dfc2fdf18a2d9bbc4b2065b43aafabf4b8",
    LEGACY_RUNNER: "c40e090c2d77d517134f37d93f3f768910b963d544bcb350b53157eeaf83b685",
    "tests/test_gguf_cuda.py": "a132eeb2f3716e92792c5c404d6739172d236abf796e38522d94a1fd7078b097",
    "tests/test_weight_memory_batch.py": "618baffe1b6d332541bd7e0af9b46407c20f651d17c322cb5476c88bc30f9ee9",
    "tests/test_weight_memory.py": "6c26496638f5c3796a0eaafc59003438d2d8bbba8e714aa283a7d61418a10ec6",
    "tests/test_gguf_cuda_batch.py": "4386c97024cb8a1429a7f20b7c3abfaf89068e04ffef2e532f22fdbefbb1bd2d",
    "tests/test_gguf_cuda_streamlined.py": "7dc1fa8d8f91ae4ea344c85c141c9b7c05923d458eaf8ee1a83569dd75120f08",
    "tests/test_bounded_host_staging_cuda.py": "e668cdab00d1f4df87c10a06f0c4176abd985d0298cb1911464f853cb99504cd",
}


def expected_cases():
    """Fixed pytest node identities, including every parameter combination."""
    cases = set()

    def add(module, name, parameters=(None,)):
        for value in parameters:
            cases.add(module + "::" + name + ("" if value is None else "[" + value + "]"))

    shapes = ((1, 256), (3, 768), (7, 5120), (5, 17408))
    kinds = (12, 14)
    kernel = "test_gguf_cuda"
    for name in ("test_cpu_backend_is_explicitly_unavailable_without_driver_loading",
                 "test_layout_errors_are_not_silently_treated_as_missing_backend",
                 "test_nvrtc_targets_supported_lower_ptx_architecture",
                 "test_ptx_cache_checks_hash_and_recompiles_corrupt_entry",
                 "test_fused_matvec_uses_current_nondefault_torch_stream"):
        add(kernel, name)
    add(kernel, "test_fused_matvec_matches_independent_numpy_weights",
        (f"{rows}-{width}-{kind}" for rows, width in shapes for kind in kinds))
    add(kernel, "test_fused_basis_decodes_quant_bitfields_exactly", map(str, kinds))
    add("test_weight_memory_batch", BATCH_TEST,
        (f"{name}-{tier}" for name in ("q4", "q6") for tier in ("pinned", "gpu")))
    batch = "test_gguf_cuda_batch"
    for name in ("test_original_cuda_reduction_and_single_entry_points_are_unchanged",
                 "test_batch_layout_keeps_dtype_device_and_inference_guards",
                 "test_provider_selects_one_batch_call_per_bounded_window",
                 "test_provider_reserves_full_batch_contiguous_copy_before_admission",
                 "test_callable_batch_failure_is_not_hidden_by_fallback"):
        add(batch, name)
    add(batch, "test_invalid_batch_dimensions_fail_before_loading_backend", ("0-256", "17-256", "2-255"))
    add(batch, "test_batch_driver_launch_contract_without_cuda", ("False", "True"))
    add(batch, "test_provider_keeps_original_row_loop_for_legacy_backend", ("absent", "not_callable"))
    add(batch, "test_cuda_batch_matches_single_vector_bits",
        (f"{rows}-{width}-{count}-{kind}" for rows, width in shapes for count in (1, 3, 16) for kind in kinds))
    add(batch, "test_cuda_batch_noncontiguous_input_and_nondefault_stream", map(str, kinds))
    add(batch, "test_cuda_provider_multiple_windows_match_qualified_row_loop", ("q4", "q6"))
    streamlined = "test_gguf_cuda_streamlined"
    add(streamlined, "test_streamlined_kernel_matches_legacy_output_bits_and_fp64",
        (f"{rows}-{width}-{count}-{kind}" for rows, width in shapes for count in (1, 3, 16) for kind in kinds))
    add(streamlined, "test_streamlined_all_finite_half_patterns_match_original", map(str, kinds))
    add(streamlined, "test_streamlined_nondefault_stream_and_noncontiguous_inputs", map(str, kinds))
    staging = "test_bounded_host_staging_cuda"
    add(staging, "test_staged_single_and_batch_outputs_are_bit_exact_across_windows", map(str, kinds))
    add(staging, "test_nondefault_stream_is_rejected_before_checkpoint_or_transfer_work")
    add(staging, "test_close_waits_for_pending_pinned_source_copy")
    if len(cases) != 91:
        raise RuntimeError("invalid fixed 91-case acceptance manifest")
    return frozenset(cases)


EXPECTED_CASES = expected_cases()


def acceptance(xml_text, exit_code):
    """Fail closed on skips, collection errors, missing or duplicate cases."""
    tree = ET.fromstring(xml_text)
    cases = tree.findall(".//testcase")
    names = [c.get("classname", "").split(".")[-1] + "::" + c.get("name", "") for c in cases]
    seen = set(names)
    counts = dict(total=len(cases), failed=len(tree.findall(".//failure")),
                  errors=len(tree.findall(".//error")), skipped=len(tree.findall(".//skipped")),
                  duplicate_cases=len(names) - len(seen))
    modules = {name.split("::", 1)[0] for name in EXPECTED_CASES}
    counts["by_module"] = {module: sum(name.startswith(module + "::") for name in names)
                           for module in sorted(modules)}
    missing, unexpected = sorted(EXPECTED_CASES - seen), sorted(seen - EXPECTED_CASES)
    passed = (exit_code == 0 and len(cases) == 91 and not missing and not unexpected
              and all(counts[key] == 0 for key in ("failed", "errors", "skipped", "duplicate_cases")))
    return dict(passed=passed, counts=counts, missing_cases=missing, unexpected_cases=unexpected)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    paths = set((ROOT / "qin").glob("*.py")) | {ROOT / name for name in SOURCE_PINS}
    paths.add(Path(__file__).resolve())
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths)}


def legacy_helpers():
    # Import only the already verified runner's small helpers. Do not alter
    # its globals, selection, main function, files, or subprocess behavior.
    path = ROOT / LEGACY_RUNNER
    if digest(path) != SOURCE_PINS[LEGACY_RUNNER]:
        raise RuntimeError("preserved CUDA runner changed")
    spec = importlib.util.spec_from_file_location("_qin_preserved_fused_cuda_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def output_path(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.json", name):
        raise ValueError("output must be a new plain JSON basename")
    path = ROOT / "benchmarks/results" / name
    if path.exists():
        raise FileExistsError("preserve prior receipt: " + str(path))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    output = output_path(parser.parse_args().output)
    started = time.perf_counter()
    helper = monitor = temporary = None
    checkpoints, failure = [], None
    receipt = dict(schema="qin.inference_scaling_cuda_gate.v1", started_utc=datetime.now(timezone.utc).isoformat(),
        passed=False, selection=SELECTION, expected_tests=91, expected_cases=sorted(EXPECTED_CASES),
        timeout_seconds=TEST_TIMEOUT_SECONDS, benchmark_sha256=digest(Path(__file__)),
        source_pins=SOURCE_PINS, cuda_test_flag_scope="pytest_child_environment_only",
        subprocess_exited=False, installed_checkpoint_access="runner stat checks only; tests use synthetic GGUF fixtures",
        full_checkpoint_sha256_recomputed=False, model_generation_requested=False,
        speed_qualification_requested=False, service_processes_modified=False)
    try:
        receipt["source_test_hashes_before"] = hashes()
        if any(receipt["source_test_hashes_before"].get(name) != expected for name, expected in SOURCE_PINS.items()):
            raise RuntimeError("integrated source/test pins do not match; refusing CUDA execution")
        helper = legacy_helpers()
        helper.no_listener()
        from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS

        checkpoints = [STAGING_ROOT / ("sha256-" + value) for value in EXPECTED_BLOB_DIGESTS]
        receipt["checkpoint_identities_before"] = helper.identities(checkpoints)
        receipt["gpu_uuid_before"] = cuda_device_uuid(0)
        monitor = NvmlDeviceMemory(receipt["gpu_uuid_before"])
        receipt["global_memory_before"] = monitor.read()
        if receipt["global_memory_before"]["free_bytes"] < 1 << 30:
            raise RuntimeError("less than 1 GiB observed global GPU free memory")
        environment = os.environ.copy()
        environment["QIN_TEST_FUSED_CUDA"] = "1"
        temporary_root = ROOT / "runtime/verification"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-inference-scaling-cuda-", dir=temporary_root) as directory:
            temporary = Path(directory)
            report = temporary / "pytest.xml"
            command = [sys.executable, "-m", "pytest", "-q", "-ra", *SELECTION,
                       "--junitxml=" + str(report), "--basetemp=" + str(temporary / "fixtures")]
            receipt["command"] = command
            helper.no_listener()
            try:
                completed = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                    text=True, encoding="utf-8", errors="replace", timeout=TEST_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as exc:
                receipt["pytest"] = dict(exit_code=None, timed_out=True,
                    stdout=helper.captured_text(exc.stdout), stderr=helper.captured_text(exc.stderr))
                receipt["subprocess_exited"] = True  # run() kills/reaps only its own child on timeout.
                if report.exists():
                    receipt["pytest"]["junit_xml"] = report.read_text(encoding="utf-8")
                raise
            receipt["subprocess_exited"] = True
            receipt["pytest"] = dict(exit_code=completed.returncode, timed_out=False,
                stdout=completed.stdout, stderr=completed.stderr)
            receipt["pytest"]["junit_xml"] = report.read_text(encoding="utf-8")
            receipt["pytest"]["acceptance"] = acceptance(receipt["pytest"]["junit_xml"], completed.returncode)
            receipt["passed"] = receipt["pytest"]["acceptance"]["passed"]
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        try:
            receipt["source_test_hashes_after"] = hashes()
            receipt["source_tests_unchanged"] = receipt.get("source_test_hashes_before") == receipt["source_test_hashes_after"]
            if helper is not None:
                receipt["checkpoint_identities_after"] = helper.identities(checkpoints)
                receipt["checkpoint_stat_identities_unchanged"] = (
                    receipt.get("checkpoint_identities_before") == receipt["checkpoint_identities_after"])
                helper.no_listener()
                receipt["service_listener_absent_after"] = True
            receipt["temporary_test_files_removed"] = temporary is None or not temporary.exists()
        except Exception as exc:
            receipt["final_verification_error"] = str(exc)
            failure = failure or exc
        try:
            if monitor is not None:
                receipt["gpu_uuid_after"] = cuda_device_uuid(0)
                receipt["global_memory_after"] = monitor.read()
                receipt["gpu_identity_unchanged"] = receipt["gpu_uuid_before"] == receipt["gpu_uuid_after"]
        except Exception as exc:
            receipt["gpu_final_verification_error"] = str(exc)
            failure = failure or exc
        finally:
            if monitor is not None:
                try:
                    monitor.close()
                    receipt["nvml_monitor_closed"] = True
                except Exception as exc:
                    receipt["monitor_close_error"] = str(exc)
                    failure = failure or exc
        receipt["passed"] &= failure is None and all(receipt.get(key, False) for key in (
            "subprocess_exited", "temporary_test_files_removed", "nvml_monitor_closed",
            "gpu_identity_unchanged", "source_tests_unchanged", "checkpoint_stat_identities_unchanged",
            "service_listener_absent_after"))
        receipt["elapsed_seconds"] = time.perf_counter() - started
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, ensure_ascii=False, allow_nan=False)
        print("RESULT " + str(output), flush=True)
    if failure:
        raise failure
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
