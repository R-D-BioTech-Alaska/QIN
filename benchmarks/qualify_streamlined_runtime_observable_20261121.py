"""One-runtime, four-case qualification of the opt-in packed CUDA kernel.

The supervisor enforces a 290-second worker timeout inside a 300-second
overall budget. It never starts/stops a service. Root must coordinate GPU use
and stop/restore QIN separately. No training, cache-policy change or async
transfer change is part of this comparison. A slower correct result is kept
as numerically qualified, with its measured performance recorded separately.
This successor adds worker-only phases and stack dumps around the same calls.
"""
from __future__ import annotations

import sys

_WORKER_WATCHDOG = "--worker-result" in sys.argv
if _WORKER_WATCHDOG:
    print("PHASE worker_python_entered", flush=True)
    import faulthandler
    faulthandler.enable(file=sys.stderr, all_threads=True)
    faulthandler.dump_traceback_later(30, repeat=True, file=sys.stderr)
    print("PHASE worker_stack_watchdog_armed interval_seconds=30", flush=True)

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
TOTAL_LIMIT = 300
WORK_LIMIT = 270
WORKER_LIMIT = 290
MAX_RECEIPT_BYTES = 2 << 20
MAX_LOG_BYTES = 48 << 10
ENGLISH = "The capital of Alaska is"
ARABIC = " \u0627\u0644\u0645\u0637"
SOURCE_PINS = {
    "qin/gguf_cuda.py": "70590ab8b3a9c2c80b6371cb5dbe8ae4012c46d95e27da7b8649c27004107174",
    "qin/weight_memory.py": "129074cc390de6708345299f993adad21a441805f232e3714ddf573c3e2e62c5",
    "qin/runtime.py": "1a7b8a6a12c01153f611751a5dcb8a171fd756abc28bfd079f61b183b1c5d482",
    "qin/qwen35_text_decoder.py": "c076af19c3a37f22b4b537161707384bdf8d66bc142d27292c8806814dc8b1e7",
    "qin/qwen35_checkpoint.py": "8dba5d8db0ee9e13763776d3b09ba6dfc2fdf18a2d9bbc4b2065b43aafabf4b8",
    "benchmarks/qualify_prompt_batching_20261121.py": "afa354bc0a12bedf8c35b55c5f6f510d5ded84d2248f25c948f1c76507bae834",
    "benchmarks/compare_memory_runtime_20261121.py": "2b8f077f735fd0f85820d4c8507effac415b342b0b5f11b847bebc2588e5c362",
}
REFERENCE_PINS = {
    "qin_fused_prompt_batch_qualification_20261121_r1.json": "9c0aa34fa41b68716fc4914b92e9277720d57e92a91eef57d1e695f47e57b8bd",
    "qin_matched_memory_runtime_20261121_r1.json": "94394edecb897d299ce1184f084c250d1fe4e735c2135845e147cb46d03015d7",
}
WORK_COUNTERS = ("projections", "projection_batches", "fused_projections", "fused_rows",
                 "fused_batch_windows", "row_requests", "host_to_device_bytes", "source_fetch_bytes")
BUDGETS = {"host": 24 << 30, "gpu": 6 << 30, "pinned_host": 12 << 30}


def emit_phase(phase_name, **values):
    """Best-effort diagnostics outside the unchanged run_case timing helper."""
    try:
        event = dict(phase=phase_name, monotonic_seconds=time.perf_counter(), **values)
        print("PHASE " + json.dumps(event, allow_nan=False), flush=True)
    except Exception:
        # A broken diagnostic output stream must not change inference/cleanup.
        pass


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = set((ROOT / "qin").glob("*.py")) | {ROOT / name for name in SOURCE_PINS}
    paths.add(Path(__file__).resolve())
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def no_listener():
    # Pure process inspection; the supervisor does not import Torch.
    import psutil
    if any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == 8261
           for c in psutil.net_connections(kind="tcp")):
        raise RuntimeError("port 8261 is occupied; root must stop/restore QIN before qualification")


def output_path(name):
    if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.json", name)
            or Path(name).name != name):
        raise ValueError("output must be a new plain JSON basename")
    path = ROOT / "benchmarks/results" / name
    if path.exists():
        raise FileExistsError("preserve existing receipt: " + str(path))
    return path


def load_references():
    loaded = {}
    for name, expected in REFERENCE_PINS.items():
        path = ROOT / "benchmarks/results" / name
        if not 0 < path.stat().st_size <= MAX_RECEIPT_BYTES or digest(path) != expected:
            raise RuntimeError("immutable reference receipt changed: " + name)
        loaded[name] = json.loads(path.read_bytes())
    fused, memory = (loaded[name] for name in REFERENCE_PINS)
    if (fused.get("correctness_qualified") is not True or not all(fused["gates"].values())
            or memory.get("regression_passed") is not True or not all(memory["gates"].values())):
        raise RuntimeError("prior native qualification is not valid")
    english = next(c for c in fused["cases"] if c["label"] == "fused_english")
    arabic = next(c for c in memory["cases"] if c["label"] == "candidate_arabic_warm")
    if (english["request"] != {"prompt": ENGLISH, "max_new_tokens": 8}
            or arabic["prompt"] != ARABIC or len(arabic["result"]["token_ids"]) != 8
            or fused["source_identity_after"] != memory["source_identity_after"]):
        raise RuntimeError("reference request/checkpoint mismatch")
    return english, arabic, fused["source_identity_after"]


@contextmanager
def selected_backend(memory, backend, switches, label):
    original = memory._fused_backend
    event = {"label": label, "selected": backend.name, "restored": False}
    switches.append(event)
    memory._fused_backend = backend
    try:
        yield
    finally:
        memory._fused_backend = original
        event["restored"] = memory._fused_backend is original


def delta(case, key):
    return case["memory_after"][key] - case["memory_before"][key]


def blocking_provider_only(memory):
    stats = memory.stats()
    return (getattr(memory, "host_transfer_mode", "blocking") == "blocking"
            and stats.get("host_transfer_mode", "blocking") == "blocking"
            and getattr(memory, "_staging", None) is None
            and getattr(memory, "_staging_capacity", 0) == 0
            and stats.get("packed_staging_resident_bytes", 0) == 0
            and stats.get("packed_staging_capacity_bytes", 0) == 0
            and stats.get("staged_transfer_windows", 0) == 0
            and stats.get("asynchronous_transfer_windows", 0) == 0)


def valid_state(case):
    state = case["final_state"]
    return (state["completed_layers"] == 64 and len(state["layers"]) == 64
            and state["position"] == len(case["processed_token_ids"])
            and all(len(layer) == 2 and all(re.fullmatch(r"[0-9a-f]{64}", v) for v in layer.values())
                    for layer in state["layers"]))


def pair_findings(baseline, candidate):
    from qualify_prompt_batching_20261121 import exact_pair
    exact = (baseline["request"] == candidate["request"]
             and baseline["input_token_ids"] == candidate["input_token_ids"]
             and baseline["result"]["usage"] == candidate["result"]["usage"]
             and exact_pair(baseline, candidate))
    timing_values = []
    for case in (baseline, candidate):
        metrics = case["result"]["metrics"]
        timing_values += [case["synchronized_wall_seconds"], metrics["prefill_seconds"],
                          *metrics["decode_step_seconds"]]
    timing_valid = (all(len(c["result"]["metrics"]["decode_step_seconds"]) == 7 for c in (baseline, candidate))
                    and all(math.isfinite(x) and x > 0 for x in timing_values))
    findings = {"numerically_exact": exact, "timing_values_valid": timing_valid,
                "matched_work_and_transfer_counters": all(delta(baseline, k) == delta(candidate, k)
                                                           for k in WORK_COUNTERS)}
    if timing_valid:
        bm, cm = (case["result"]["metrics"] for case in (baseline, candidate))
        findings["performance"] = {
            "synchronized_wall_speedup": baseline["synchronized_wall_seconds"] / candidate["synchronized_wall_seconds"],
            "prefill_speedup": bm["prefill_seconds"] / cm["prefill_seconds"],
            "decode_step_sum_speedup": sum(bm["decode_step_seconds"]) / sum(cm["decode_step_seconds"]),
            "candidate_faster_in_this_pair": candidate["synchronized_wall_seconds"] < baseline["synchronized_wall_seconds"],
            "order": "legacy_then_streamlined", "repeatable_speedup_established": False}
    return findings


def worker(deadline):
    receipt = {"schema": "qin.streamlined_runtime_qualification.v1",
        "started_utc": datetime.now(timezone.utc).isoformat(), "cases": [], "pairs": {}, "gates": {},
        "backend_switches": [], "numerically_qualified": False, "performance_evaluated": False,
        "production_enabled": False, "source_counter_is_physical_disk_io": False,
        "ollama_called": False, "learned_replacement_admitted": False,
        "model_weights_modified": False, "full_checkpoint_sha256_recomputed": False,
        "async_weight_transfer_enabled": False, "repeatable_speedup_established": False,
        "reference_sha256": REFERENCE_PINS, "runtime_instances_requested": 1,
        "fixed_settings": {"host_gib": 24, "gpu_gib": 6, "pinned_host_gib": 12,
                           "workspace_mib": 256, "prefill_chunk_size": 8, "max_context": 2048},
        "measurement_scope": "Four warm generations; each includes final CUDA synchronization. Compilation, kernel launch warmup, cache/allocator warmup and state hashing are excluded from pair timing."}
    started = time.perf_counter()
    runtime = monitor = checkpoint = None
    failure = None
    try:
        emit_phase("worker_preflight_before")
        no_listener()
        receipt["source_sha256_before"] = source_hashes()
        if any(receipt["source_sha256_before"].get(k) != v for k, v in SOURCE_PINS.items()):
            raise RuntimeError("pinned kernel/provider/runtime/helper source changed")
        english, arabic, reference_identity = load_references()
        emit_phase("torch_and_native_imports_before")
        import torch
        from compare_memory_runtime_20261121 import identity, capacity
        from qualify_prompt_batching_20261121 import run_case, exact_pair
        from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
        from qin.gguf_cuda import get_fused_backend
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
        from qin.runtime import QINRuntime
        emit_phase("torch_and_native_imports_after")
        checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
        receipt["declared_checkpoint_sha256"] = EXPECTED_BLOB_DIGESTS[0]
        receipt["source_identity_before"] = identity(checkpoint)
        if receipt["source_identity_before"] != reference_identity:
            raise RuntimeError("checkpoint stat identity differs from qualified source")
        receipt["gpu_uuid_before"] = cuda_device_uuid(torch.cuda.current_device())
        monitor = NvmlDeviceMemory(receipt["gpu_uuid_before"])
        receipt["initial_global_memory"] = capacity(monitor, int(7.5 * (1 << 30)))
        emit_phase("kernel_compile_and_warmup_before")
        phase = time.perf_counter()
        legacy = get_fused_backend("cuda")
        streamlined = get_fused_backend("cuda", kernel_variant="streamlined")
        if (legacy.name != "qin_nvrtc_packed_q4k_q6k_fp32"
                or streamlined.name != legacy.name + "_streamlined" or streamlined is legacy):
            raise RuntimeError("distinct native kernel variants were not selected")
        receipt["compile_info"] = {"legacy": legacy.compile_info, "streamlined": streamlined.compile_info}
        # Exercise all four candidate entry points before runtime measurements.
        for backend in (legacy, streamlined):
            for kind, stride in ((12, 144), (14, 210)):
                packed = torch.zeros(stride, dtype=torch.uint8, device="cuda")
                inputs = torch.ones((5, 256), device="cuda")
                single = backend.matvec(packed, inputs[0], kind, 1, 256)
                batch = backend.matvec_batch(packed, inputs, kind, 1, 256)
                if not torch.equal(single, torch.zeros_like(single)) or not torch.equal(batch, torch.zeros_like(batch)):
                    raise RuntimeError("zero-weight kernel warmup failed")
                del packed, inputs, single, batch
        torch.cuda.synchronize()
        receipt["compile_and_kernel_warmup_seconds"] = time.perf_counter() - phase
        emit_phase("kernel_compile_and_warmup_after")
        no_listener()
        if time.perf_counter() >= deadline:
            raise TimeoutError("work deadline before runtime construction")
        emit_phase("runtime_initialization_before")
        runtime = QINRuntime(checkpoint, device="cuda", host_budget_gib=24, gpu_budget_gib=6,
            pinned_host_budget_gib=12, workspace_mib=256, max_context=2048, prefill_chunk_size=8)
        receipt["initialization_seconds"] = runtime.initialization_seconds
        emit_phase("runtime_initialization_after", initialization_seconds=runtime.initialization_seconds)
        memory = runtime.decoder.weight_memory
        if memory._fused_backend is not legacy or "structured" in memory.stats() or not blocking_provider_only(memory):
            raise RuntimeError("unexpected default provider or learned adapter")
        if runtime.tokenizer.encode(ENGLISH) != english["input_token_ids"] or runtime.tokenizer.encode(ARABIC) != [151644]:
            raise RuntimeError("fixed prompt tokenization changed")
        # A separate complete English warmup fills weights and exercises the
        # largest sequence/batch allocation shapes used by these fixed cases.
        emit_phase("run_case_before", label="excluded_legacy_cache_allocator_warmup")
        receipt["warmup"] = run_case(runtime, "excluded_legacy_cache_allocator_warmup", 8,
            {"prompt": ENGLISH, "max_new_tokens": 8}, monitor, deadline)
        emit_phase("run_case_after", label="excluded_legacy_cache_allocator_warmup")
        if not exact_pair(english, receipt["warmup"]):
            raise RuntimeError("legacy warmup differs from preserved English full-state reference")
        receipt["cache_after_warmup"] = memory.stats()
        for language, prompt, reference in (("english", ENGLISH, english), ("arabic", ARABIC, arabic)):
            pair = []
            for variant, backend in (("legacy", legacy), ("streamlined", streamlined)):
                label = language + "_" + variant
                no_listener()
                if not blocking_provider_only(memory):
                    raise RuntimeError("kernel comparison must retain the original blocking transfer path")
                emit_phase("run_case_before", label=label)
                with selected_backend(memory, backend, receipt["backend_switches"], label):
                    record = run_case(runtime, label, 8, {"prompt": prompt, "max_new_tokens": 8}, monitor, deadline)
                emit_phase("run_case_after", label=label)
                record["selected_kernel_variant"] = variant
                record["blocking_provider_verified_after"] = blocking_provider_only(memory)
                raw = runtime.tokenizer.decode_bytes(record["result"]["token_ids"])
                record["output_utf8_hex"] = record["result"]["text"].encode("utf-8", "strict").hex()
                record["utf8_exact"] = raw.decode("utf-8", "strict") == record["result"]["text"]
                record["reference_ids_text_and_logits"] = (
                    record["result"]["token_ids"] == reference["result"]["token_ids"]
                    and record["result"]["text"] == reference["result"]["text"]
                    and record["final_logits_sha256"] == reference["final_logits_sha256"])
                receipt["cases"].append(record)
                pair.append(record)
            receipt["pairs"][language] = pair_findings(*pair)
            if not receipt["pairs"][language]["numerically_exact"]:
                raise RuntimeError("kernel candidate changed full output/logits/state: " + language)
        cases = receipt["cases"]
        embedding_row_bytes = runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"]
        receipt["gpu_uuid_after"] = cuda_device_uuid(torch.cuda.current_device())
        receipt["gates"] = {
            "four_fixed_measured_cases": len(cases) == 4,
            "both_pairs_bit_exact": all(p["numerically_exact"] for p in receipt["pairs"].values()),
            "historical_output_ids_text_and_logits": all(c["reference_ids_text_and_logits"] for c in cases),
            "all_64_layer_states_hashed": all(valid_state(c) for c in cases),
            "eight_tokens_exact_utf8": all(c["utf8_exact"] and c["result"]["finish_reason"] == "length"
                and len(c["result"]["token_ids"]) == 8 and len(c["result"]["metrics"]["decode_step_seconds"]) == 7 for c in cases),
            "matched_work_and_transfer_counters": all(p["matched_work_and_transfer_counters"] for p in receipt["pairs"].values()),
            "original_blocking_transfer_path": all(c["blocking_provider_verified_after"] for c in cases),
            "every_projection_native": all(delta(c, "fused_projections") == delta(c, "projections") > 0 for c in cases),
            "batch_windows_executed": all(delta(c, "fused_batch_windows") >= delta(c, "projection_batches") > 0
                                          for c in cases if c["request"]["prompt"] == ENGLISH),
            "no_prefix_shortcuts": all(c["result"]["metrics"]["reused_prefix_tokens"] == 0 for c in cases),
            "warm_source_only_embedding_rows": all(c["source_fetch_bytes_delta"] == len(c["processed_token_ids"]) * embedding_row_bytes for c in cases),
            "fixed_residency_and_budgets": all(c[which][tier + "_budget_bytes"] == BUDGETS[tier]
                and c[which][tier + "_resident_bytes"] == receipt["cache_after_warmup"][tier + "_resident_bytes"]
                and 0 < c[which][tier + "_resident_bytes"] <= BUDGETS[tier]
                for c in cases for which in ("memory_before", "memory_after") for tier in BUDGETS),
            "pinned_subset_within_host": all(c["memory_after"]["pinned_host_resident_bytes"] <= c["memory_after"]["host_resident_bytes"] for c in cases),
            "workspace_bounded": all(c["memory_after"]["workspace_budget_bytes"] == 256 << 20
                and c["memory_after"]["peak_decode_workspace_estimate"] <= 256 << 20 for c in cases),
            "memory_observations_valid": all(not c["observed_memory"]["errors"]
                and c["observed_memory"]["global_used_max_bytes"] > 0 and c["observed_memory"]["process_rss_max_bytes"] > 0 for c in cases),
            "same_physical_gpu": receipt["gpu_uuid_before"] == receipt["gpu_uuid_after"],
            "backend_switches_restored": all(s["restored"] for s in receipt["backend_switches"]) and memory._fused_backend is legacy,
        }
        receipt["performance_evaluated"] = all(p["timing_values_valid"] for p in receipt["pairs"].values())
        receipt["candidate_faster_in_both_observed_pairs"] = receipt["performance_evaluated"] and all(
            p["performance"]["candidate_faster_in_this_pair"] for p in receipt["pairs"].values())
        receipt["work_deadline_met"] = time.perf_counter() <= deadline
    except Exception as exc:
        failure = exc
        receipt["failure"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(limit=8)}
    finally:
        try:
            try:
                emit_phase("runtime_close_before", runtime_created=runtime is not None)
            finally:
                # Cleanup still runs even if diagnostic logging itself fails.
                if runtime is not None:
                    runtime.close()
                    receipt["memory_after_close"] = runtime.decoder.weight_memory.stats()
                receipt["runtime_closed"] = True
            emit_phase("runtime_close_after")
        except Exception as exc:
            failure = failure or exc
            receipt["cleanup_error"] = str(exc)
        if monitor is not None:
            try:
                receipt["global_memory_after_close"] = monitor.read()
            except Exception as exc:
                failure = failure or exc
                receipt["final_memory_observation_error"] = str(exc)
            finally:
                try:
                    monitor.close()
                    receipt["monitor_closed"] = True
                except Exception as exc:
                    failure = failure or exc
                    receipt["monitor_close_error"] = str(exc)
        try:
            if checkpoint is not None:
                from compare_memory_runtime_20261121 import identity
                receipt["source_identity_after"] = identity(checkpoint)
                receipt["source_identity_unchanged"] = receipt.get("source_identity_before") == receipt["source_identity_after"]
            receipt["source_sha256_after"] = source_hashes()
            receipt["source_code_unchanged"] = receipt.get("source_sha256_before") == receipt["source_sha256_after"]
            receipt["references_unchanged"] = all(digest(ROOT / "benchmarks/results" / name) == value for name, value in REFERENCE_PINS.items())
        except Exception as exc:
            failure = failure or exc
            receipt["preservation_verification_error"] = str(exc)
        receipt["worker_elapsed_seconds"] = time.perf_counter() - started
        receipt["numerically_qualified"] = (failure is None and len(receipt["cases"]) == 4
            and bool(receipt["gates"]) and all(receipt["gates"].values())
            and all(receipt.get(k, False) for k in ("source_identity_unchanged", "source_code_unchanged",
                                                   "references_unchanged", "runtime_closed", "monitor_closed", "work_deadline_met")))
        if _WORKER_WATCHDOG:
            faulthandler.cancel_dump_traceback_later()
    return receipt


def bounded_text(path):
    with path.open("rb") as handle:
        raw = handle.read(MAX_LOG_BYTES + 1)
    return {"text": raw[:MAX_LOG_BYTES].decode("utf-8", "replace"), "truncated": len(raw) > MAX_LOG_BYTES}


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker-result", help=argparse.SUPPRESS)
    parser.add_argument("--work-deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    final = output_path(args.output)
    if args.worker_result is not None:
        target = Path(args.worker_result).resolve()
        temporary_root = (ROOT / "runtime/verification").resolve()
        if (target.name != "worker.json" or not target.parent.name.startswith("qin-streamlined-")
                or target.parent.parent != temporary_root or target.exists()
                or args.work_deadline is None or not math.isfinite(args.work_deadline)
                or not 0 < args.work_deadline - time.perf_counter() <= WORK_LIMIT):
            raise ValueError("invalid supervised worker request")
        observed = worker(args.work_deadline)
        with target.open("x", encoding="utf-8") as handle:
            json.dump(observed, handle, indent=2, allow_nan=False)
        return 0 if observed["numerically_qualified"] else 1
    if args.work_deadline is not None:
        raise ValueError("work deadline is private to the supervisor")
    receipt = {"schema": "qin.streamlined_runtime_qualification.v1", "numerically_qualified": False,
               "performance_evaluated": False, "production_enabled": False,
               "started_utc": datetime.now(timezone.utc).isoformat()}
    supervisor = {"overall_limit_seconds": TOTAL_LIMIT, "work_limit_seconds": WORK_LIMIT,
                  "worker_hard_limit_seconds": WORKER_LIMIT, "service_processes_touched": False,
                  "worker_started": False, "worker_exited": False, "worker_killed_after_timeout": False}
    try:
        no_listener()
        verification = ROOT / "runtime/verification"
        verification.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-streamlined-", dir=verification) as directory:
            temporary = Path(directory)
            target, stdout, stderr = temporary / "worker.json", temporary / "stdout.log", temporary / "stderr.log"
            command = [sys.executable, str(Path(__file__).resolve()), "--output", args.output,
                       "--worker-result", str(target), "--work-deadline", str(started + WORK_LIMIT)]
            no_listener()
            with stdout.open("xb") as out, stderr.open("xb") as err:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
                supervisor.update(worker_started=True, worker_pid=process.pid)
                try:
                    process.wait(timeout=max(.01, started + WORKER_LIMIT - time.perf_counter()))
                except subprocess.TimeoutExpired:
                    supervisor["worker_killed_after_timeout"] = True
                    process.kill()  # The Popen-owned worker only; no server or other process is touched.
                    process.wait(timeout=max(.01, min(5, started + TOTAL_LIMIT - time.perf_counter())))
                finally:
                    if process.poll() is None:
                        supervisor["worker_killed_for_supervisor_exit"] = True
                        process.kill()
                        process.wait(timeout=max(.01, min(5, started + TOTAL_LIMIT - time.perf_counter())))
                supervisor.update(worker_exited=process.poll() is not None, worker_return_code=process.returncode)
            supervisor.update(stdout=bounded_text(stdout), stderr=bounded_text(stderr))
            if target.exists() and 0 < target.stat().st_size <= MAX_RECEIPT_BYTES:
                observed = json.loads(target.read_bytes())
                if (not isinstance(observed, dict)
                        or observed.get("schema") != "qin.streamlined_runtime_qualification.v1"
                        or type(observed.get("numerically_qualified")) is not bool):
                    raise ValueError("invalid bounded worker receipt")
                receipt = observed
            else:
                receipt["failure"] = {"type": "MissingWorkerReceipt", "message": "worker did not finish a bounded receipt"}
        supervisor["temporary_files_removed"] = not temporary.exists()
    except Exception as exc:
        receipt["supervisor_failure"] = {"type": type(exc).__name__, "message": str(exc)}
    receipt["supervisor"] = supervisor
    if supervisor["worker_killed_after_timeout"] or supervisor.get("worker_killed_for_supervisor_exit"):
        supervisor["cleanup_verification"] = "owned process exit only; no post-kill GPU-memory observation"
    receipt["elapsed_seconds"] = time.perf_counter() - started
    receipt["overall_deadline_met"] = receipt["elapsed_seconds"] <= TOTAL_LIMIT
    receipt["numerically_qualified"] &= (supervisor["worker_exited"] and not supervisor["worker_killed_after_timeout"]
        and supervisor.get("worker_return_code") == 0 and receipt["overall_deadline_met"] and "supervisor_failure" not in receipt)
    receipt["status"] = "numerically_qualified" if receipt["numerically_qualified"] else "not_numerically_qualified"
    final.parent.mkdir(parents=True, exist_ok=True)
    with final.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
    print("RESULT " + str(final), flush=True)
    return 0 if receipt["numerically_qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
