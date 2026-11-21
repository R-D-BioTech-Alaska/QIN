"""Compare original copies, bounded blocking staging, and bounded async staging.

One persistent native runtime; one cold warmup; four fixed, matched requests.
A separate, single-token original-path profile attributes host costs and
CUDA-stream spans. Profiling timings are never included in speedup results.
The script refuses a live QIN listener and preserves every prior receipt.
A supervisor kills only its own worker at most 290 seconds after launch;
cooperative cancellation alone is insufficient for a stalled CUDA call.
This successor adds flushed phases, cold-only copy progress, repeating stack
dumps and an atomic partial receipt. Warm timing/cases/gates are unchanged.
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
from collections import defaultdict
from contextlib import contextmanager
import cProfile
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import pstats
import re
import subprocess
import tempfile
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REFERENCE_NAME = "qin_prompt_batch_qualification_20261121_r1.json"
REFERENCE_SHA256 = "237ffa131247b1dea29d8a84c819fff663b8823a3dfeca54883debffa1ddc102"
SOURCE_PINS = {
    "qin/weight_memory.py": "129074cc390de6708345299f993adad21a441805f232e3714ddf573c3e2e62c5",
    "qin/gguf_cuda.py": "70590ab8b3a9c2c80b6371cb5dbe8ae4012c46d95e27da7b8649c27004107174",
    "qin/runtime.py": "1a7b8a6a12c01153f611751a5dcb8a171fd756abc28bfd079f61b183b1c5d482",
    "qin/qwen35_text_decoder.py": "c076af19c3a37f22b4b537161707384bdf8d66bc142d27292c8806814dc8b1e7",
    "qin/qwen35_checkpoint.py": "8dba5d8db0ee9e13763776d3b09ba6dfc2fdf18a2d9bbc4b2065b43aafabf4b8",
}
MAX_WORK_SECONDS = 270
MAX_RECEIPT_BYTES = 2 << 20
MAX_LOG_BYTES = 48 << 10
PROMPT = "The capital of Alaska is"
INPUT_IDS = [760, 6511, 314, 26387, 369]
EXPECTED_IDS = [5361, 2770]
WORK = ("projections", "projection_batches", "row_requests", "source_fetch_bytes",
        "host_to_device_bytes", "fused_rows", "fused_projections")
_PARTIAL_PATH = None
_LIVE_RECEIPT = None


def phase(phase_name, **values):
    """Called outside warm timing; partials can never qualify a run."""
    event = dict(phase=phase_name, monotonic_seconds=time.perf_counter(), **values)
    print("PHASE " + json.dumps(event, allow_nan=False), flush=True)
    if _LIVE_RECEIPT is not None:
        _LIVE_RECEIPT["last_observed_phase"] = event
    if _PARTIAL_PATH is not None and _LIVE_RECEIPT is not None:
        try:
            snapshot = dict(_LIVE_RECEIPT, partial=True, qualified=False)
            temporary = _PARTIAL_PATH.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(snapshot, handle, indent=2, allow_nan=False)
            temporary.replace(_PARTIAL_PATH)
        except (OSError, TypeError, ValueError) as exc:
            # Diagnostic persistence must not prevent closing the runtime.
            _LIVE_RECEIPT["partial_receipt_write_error"] = str(exc)
            print("PARTIAL_RECEIPT_WRITE_FAILED " + str(exc), file=sys.stderr, flush=True)


@contextmanager
def cold_source_progress(memory):
    """Trace only cold copies, with no layer callback or numerical change."""
    original = memory._source_bytes
    had_instance = "_source_bytes" in memory.__dict__
    prior = memory.__dict__.get("_source_bytes")
    names = {memory.gguf.data_start + spec.offset: name
             for name, spec in memory.gguf.tensors.items()}
    next_report = [0.0]

    def copied(absolute, count, *, pin_memory=False):
        report = count > 16 << 20 and time.perf_counter() >= next_report[0]
        if report:
            phase("cold_source_copy_before", name=names.get(absolute, "source_range"),
                  count=count, pin=pin_memory,
                  source_fetch_bytes=memory._counts["source_fetch_bytes"],
                  projections=memory._counts["projections"])
        result = original(absolute, count, pin_memory=pin_memory)
        if report:
            phase("cold_source_copy_after", name=names.get(absolute, "source_range"),
                  count=count, pin=pin_memory,
                  source_fetch_bytes=memory._counts["source_fetch_bytes"],
                  projections=memory._counts["projections"])
            next_report[0] = time.perf_counter() + 5
        return result

    memory._source_bytes = copied
    try:
        yield
    finally:
        if had_instance:
            memory._source_bytes = prior
        else:
            delattr(memory, "_source_bytes")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    paths = sorted((ROOT / "qin").glob("*.py")) + [Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in paths}


def output_path(name):
    if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.json", name)
            or Path(name).name != name):
        raise ValueError("output must be a new plain JSON basename")
    path = ROOT / "benchmarks/results" / name
    if path.exists():
        raise FileExistsError("preserve existing receipt: " + str(path))
    return path


def identity(path):
    value = path.stat()
    return dict(size_bytes=value.st_size, mtime_ns=value.st_mtime_ns,
                device=value.st_dev, inode=value.st_ino)


def no_listener():
    import psutil
    if any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == 8261
           for c in psutil.net_connections(kind="tcp")):
        raise RuntimeError("QIN port 8261 is occupied; refusing a duplicate model runtime")


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_hashes(state):
    return dict(position=state.position, completed_layers=state.completed_layers,
        layers=[{name: digest(getattr(layer, name)) for name in
            (("conv", "memory") if hasattr(layer, "memory") else ("keys", "values"))}
            for layer in state.layers])


def configure_mode(memory, mode):
    """Benchmark-only mode change, with device work drained before mutation.

    The serving runtime has no new default/CLI policy. Both staged controls
    initialize/reuse the same bounded buffer before their timed requests.
    This setup transfer is accounted separately, never hidden in a case.
    """
    import torch
    torch.cuda.synchronize(memory.device)
    if mode not in ("blocking", "staged_blocking", "staged_async"):
        raise ValueError("invalid fixed experiment mode")
    capacity = min(64 << 20, memory.workspace_bytes // 4) if mode != "blocking" else 0
    if capacity != memory._staging_capacity:
        if memory._staging_stream is not None:
            memory._staging_stream.synchronize()
        memory._staging = memory._staging_stream = None
        memory._staging_capacity = capacity
    memory.host_transfer_mode = mode
    memory._refresh_physical_memory()
    before = memory.stats()
    if capacity:
        source = next((v for v in memory._host.values() if v.is_pinned()), None)
        if source is None:
            raise RuntimeError("no owned pinned cache entry available for staging")
        warm_view = memory._window(0, 0, min(4096, source.numel()), host=source)
        torch.cuda.synchronize(memory.device)
        del warm_view
    return dict(mode=mode, before=before, after=memory.stats())


def case(runtime, label, cancel, deadline, prompt=PROMPT, count=2, profiler=None):
    import torch
    no_listener()
    if time.perf_counter() >= deadline:
        raise TimeoutError("deadline before " + label)
    runtime.reset_sequence()
    gc.collect()
    torch.cuda.synchronize()
    memory = runtime.decoder.weight_memory
    before = memory.stats()
    torch.cuda.reset_peak_memory_stats(memory.device)
    phase("generate_before", label=label)
    started = time.perf_counter()
    if profiler is not None:
        profiler.enable()
    try:
        result = runtime.generate(prompt, max_new_tokens=count, temperature=0, cancel=cancel)
        torch.cuda.synchronize()
    finally:
        if profiler is not None:
            profiler.disable()
    elapsed = time.perf_counter() - started
    # Emit only after the existing synchronized interval has been captured.
    # This phase means both generate and its original final sync returned.
    phase("generate_after", label=label, synchronized_seconds=elapsed,
          final_cuda_sync_completed=True)
    if result["finish_reason"] == "cancelled":
        raise RuntimeError("generation cancelled by deadline")
    after = memory.stats()
    phase("hashes_before", label=label)
    record = dict(label=label, mode=memory.host_transfer_mode, result=result,
        synchronized_seconds=elapsed, memory_before=before, memory_after=after,
        work_delta={k: after[k] - before[k] for k in WORK},
        transfer_delta={k: after[k] - before[k] for k in (
            "staged_transfer_windows", "staged_transfer_bytes", "asynchronous_transfer_windows",
            "asynchronous_transfer_bytes", "fused_batch_windows")},
        cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(memory.device),
        cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(memory.device),
        final_logits_sha256=digest(runtime._logits), state=state_hashes(runtime._state),
        processed_ids=list(runtime._processed_ids))
    phase("hashes_after", label=label)
    print("CASE " + json.dumps(dict(label=label, seconds=elapsed,
        ids=result["token_ids"], async_bytes=record["transfer_delta"]["asynchronous_transfer_bytes"])), flush=True)
    return record


@contextmanager
def attribution(memory):
    """Host-inclusive/self timers and stream spans; no per-method GPU sync.

    A CUDA span includes GPU queue starvation between its event markers. It
    is not a pure kernel-instruction timing. Nested host ranges are reported
    separately; their inclusive durations must not be summed.
    """
    import torch
    rows = defaultdict(lambda: dict(calls=0, host_inclusive_seconds=0.0, host_self_seconds=0.0))
    stack, events, restore = [], [], []

    def install(owner, name, label, gpu_span=False):
        old = getattr(owner, name)
        had_instance = name in owner.__dict__
        prior = owner.__dict__.get(name)

        def wrapped(*args, **kwargs):
            if gpu_span:
                left = torch.cuda.Event(enable_timing=True)
                right = torch.cuda.Event(enable_timing=True)
                left.record(torch.cuda.current_stream(memory.device))
            started = time.perf_counter()
            frame = [0.0]
            stack.append(frame)
            try:
                return old(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                stack.pop()
                rows[label]["calls"] += 1
                rows[label]["host_inclusive_seconds"] += elapsed
                rows[label]["host_self_seconds"] += elapsed - frame[0]
                if stack:
                    stack[-1][0] += elapsed
                if gpu_span:
                    right.record(torch.cuda.current_stream(memory.device))
                    events.append((label, left, right))

        setattr(owner, name, wrapped)
        restore.append((owner, name, had_instance, prior))

    for name in ("assert_source", "_cuda_available_bytes", "_refresh_physical_memory",
                 "_check_workspace", "_prepare", "_window", "projection", "projection_batch",
                 "tensor", "row"):
        install(memory, name, name, gpu_span=name == "_window")
    for name in ("matvec", "matvec_batch"):
        install(memory._fused_backend, name, "kernel." + name, gpu_span=True)
    output = {}
    try:
        yield output
    finally:
        for owner, name, had_instance, prior in reversed(restore):
            if had_instance:
                setattr(owner, name, prior)
            else:
                delattr(owner, name)
        torch.cuda.synchronize(memory.device)
        for label, left, right in events:
            rows[label]["cuda_stream_span_seconds"] = rows[label].get(
                "cuda_stream_span_seconds", 0.0) + left.elapsed_time(right) / 1000.0
        output.update(rows)


def profile_one_token(runtime, cancel, deadline):
    profile = cProfile.Profile()
    with attribution(runtime.decoder.weight_memory) as phases:
        record = case(runtime, "profile_original_one_token", cancel, deadline,
                      prompt="The", count=1, profiler=profile)
    stats = pstats.Stats(profile)
    costs = sorted(stats.stats.items(), key=lambda item: item[1][2], reverse=True)[:40]
    record["host_profile_top_self"] = [dict(file=Path(key[0]).name, line=key[1],
        function=key[2], primitive_calls=value[0], total_calls=value[1],
        self_seconds=value[2], cumulative_seconds=value[3]) for key, value in costs]
    record["phases"] = phases
    record["scope"] = "Instrumented single-token attribution; excluded from all speedup comparisons"
    return record


def worker(deadline, parameters):
    """One model-owning worker. Only the supervisor may create this process."""
    global _LIVE_RECEIPT
    reference_path = ROOT / "benchmarks/results" / REFERENCE_NAME
    started = time.perf_counter()
    cancel = threading.Event()
    timer = threading.Timer(max(0.0, deadline - started), cancel.set)
    timer.daemon = True
    timer.start()
    checkpoint, runtime, failure = None, None, None
    receipt = dict(schema="qin.bounded_host_staging_qualification.v1",
        started_utc=datetime.now(timezone.utc).isoformat(), parameters=parameters,
        expected_source_sha256=dict(SOURCE_PINS), reference_receipt_sha256=REFERENCE_SHA256,
        full_checkpoint_sha256_recomputed=False, ollama_called=False, weights_modified=False,
        serving_default_changed=False, cases=[], setups=[], gates={}, qualified=False,
        repeatable_speedup_established=False, source_counter_is_physical_disk_io=False,
        performance_evaluated=False, runtime_created=False, runtime_closed=False)
    _LIVE_RECEIPT = receipt
    try:
        phase("worker_preflight_before")
        receipt["source_sha256_before"] = hashes()
        if any(receipt["source_sha256_before"].get(name) != expected
               for name, expected in SOURCE_PINS.items()):
            raise RuntimeError("critical native source differs from pinned qualification candidate")
        no_listener()
        import psutil
        if psutil.virtual_memory().available < 32 << 30:
            raise RuntimeError("less than 32 GiB available RAM for isolated qualification")
        if (not 0 < reference_path.stat().st_size <= MAX_RECEIPT_BYTES
                or sha256(reference_path) != REFERENCE_SHA256):
            raise RuntimeError("preserved qualification receipt changed")
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
        checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
        receipt["declared_checkpoint_sha256"] = EXPECTED_BLOB_DIGESTS[0]
        receipt["source_identity_before"] = identity(checkpoint)
        if (reference.get("qualified") is not True or not all(reference["gates"].values())
                or reference["source_identity_after"] != receipt["source_identity_before"]):
            raise RuntimeError("checkpoint identity or preserved qualification mismatch")
        receipt["reference_source_identity"] = reference["source_identity_after"]
        phase("torch_and_native_imports_before")
        import torch
        from qin.runtime import QINRuntime
        from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
        phase("torch_and_native_imports_after")
        if time.perf_counter() >= deadline:
            raise TimeoutError("work deadline before model initialization")
        monitor = NvmlDeviceMemory(cuda_device_uuid(torch.cuda.current_device()))
        try:
            receipt["initial_global_memory"] = monitor.read()
        finally:
            monitor.close()
        if receipt["initial_global_memory"]["free_bytes"] < int(7.5 * (1 << 30)):
            raise RuntimeError("less than 7.5 GiB observed global GPU headroom")
        phase("runtime_initialization_before")
        runtime = QINRuntime(checkpoint, device="cuda", host_budget_gib=24,
            gpu_budget_gib=6, pinned_host_budget_gib=12, workspace_mib=256,
            max_context=2048, prefill_chunk_size=8)
        receipt["runtime_created"] = True
        memory = runtime.decoder.weight_memory
        if (memory._fused_backend is None or memory.host_transfer_mode != "blocking"
                or memory._fused_backend.kernel_variant != "legacy"
                or runtime.tokenizer.encode(PROMPT) != INPUT_IDS
                or runtime.tokenizer.encode("The") != [760]):
            raise RuntimeError("qualified native backend or tokenization unavailable")
        receipt["initialization_seconds"] = runtime.initialization_seconds
        receipt["pytorch"] = torch.__version__
        receipt["kernel_backend"] = memory.stats()["kernel_backend"]
        phase("runtime_initialization_after", initialization_seconds=runtime.initialization_seconds)
        with cold_source_progress(memory):
            receipt["warmup"] = case(runtime, "cold_warmup", cancel, deadline, prompt="The", count=1)
        phase("cold_warmup_complete_source_instrumentation_restored")
        for label, mode in (("original_blocking", "blocking"),
                            ("staged_blocking_before", "staged_blocking"),
                            ("staged_async", "staged_async"),
                            ("staged_blocking_after", "staged_blocking")):
            phase("mode_setup_before", label=label, mode=mode)
            receipt["setups"].append(configure_mode(memory, mode))
            phase("mode_setup_after", label=label, mode=mode)
            receipt["cases"].append(case(runtime, label, cancel, deadline))
            phase("case_recorded", label=label, completed_cases=len(receipt["cases"]))
        baseline, control, candidate, after = receipt["cases"]
        row_bytes = runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"]
        receipt["gates"] = dict(
            full_state_and_logits_bit_exact=all(c["state"] == baseline["state"]
                and c["final_logits_sha256"] == baseline["final_logits_sha256"] for c in receipt["cases"]),
            expected_output_ids=all(c["result"]["token_ids"] == EXPECTED_IDS for c in receipt["cases"]),
            exact_processed_ids=all(c["processed_ids"] == INPUT_IDS + EXPECTED_IDS[:1] for c in receipt["cases"]),
            exact_work_and_transfer_bytes=all(c["work_delta"] == baseline["work_delta"] for c in receipt["cases"]),
            matched_staging_window_partition=all(c["transfer_delta"]["staged_transfer_windows"]
                == control["transfer_delta"]["staged_transfer_windows"]
                and c["transfer_delta"]["fused_batch_windows"] == control["transfer_delta"]["fused_batch_windows"]
                for c in (candidate, after)),
            async_path_exercised=candidate["transfer_delta"]["asynchronous_transfer_bytes"] > 0,
            controls_blocking=all(c["transfer_delta"]["asynchronous_transfer_bytes"] == 0
                for c in (baseline, control, after)),
            no_prefix_shortcuts=all(c["result"]["metrics"]["reused_prefix_tokens"] == 0 for c in receipt["cases"]),
            warm_source_only_embeddings=all(c["work_delta"]["source_fetch_bytes"] == 6 * row_bytes for c in receipt["cases"]),
            packed_residency_retained=all(c["memory_after"][tier+"_resident_bytes"]
                == baseline["memory_before"][tier+"_resident_bytes"]
                for c in receipt["cases"] for tier in ("host", "gpu", "pinned_host")),
            expected_warm_packed_cache=all(baseline["memory_before"][key] == value
                for key, value in (("host_resident_bytes", 15821244416),
                                   ("gpu_resident_bytes", 6442450816),
                                   ("pinned_host_resident_bytes", 9378793600))),
            cache_budgets_respected=all(c["memory_after"][tier+"_resident_bytes"]
                <= c["memory_after"][tier+"_budget_bytes"]
                for c in receipt["cases"] for tier in ("host", "gpu", "pinned_host")),
            workspace_respected=all(c["memory_after"]["peak_decode_workspace_estimate"]
                <= c["memory_after"]["workspace_budget_bytes"] for c in receipt["cases"]),
            explicit_single_staging_buffer=all(c["memory_after"]["packed_staging_resident_bytes"] == 64 << 20
                for c in (control, candidate, after)),
            no_async_allocated_peak_growth=candidate["cuda_allocated_peak_bytes"]
                <= max(control["cuda_allocated_peak_bytes"], after["cuda_allocated_peak_bytes"]) + (1 << 20))
        receipt["performance"] = dict(
            original_seconds=baseline["synchronized_seconds"],
            staged_blocking_before_seconds=control["synchronized_seconds"],
            staged_async_seconds=candidate["synchronized_seconds"],
            staged_blocking_after_seconds=after["synchronized_seconds"],
            at_least_five_percent_faster_than_all_controls=candidate["synchronized_seconds"]
                <= 0.95 * min(c["synchronized_seconds"] for c in (baseline, control, after)),
            scope="One fixed order with two same-partition blocking controls; not a repeated performance study")
        receipt["performance_evaluated"] = True
        phase("profile_mode_setup_before")
        receipt["setups"].append(configure_mode(memory, "blocking"))
        phase("profile_mode_setup_after")
        receipt["profile"] = profile_one_token(runtime, cancel, deadline)
        receipt["gates"]["profile_preserves_warmup_output"] = (
            receipt["profile"]["state"] == receipt["warmup"]["state"]
            and receipt["profile"]["final_logits_sha256"] == receipt["warmup"]["final_logits_sha256"]
            and receipt["profile"]["result"]["token_ids"] == receipt["warmup"]["result"]["token_ids"])
        phase("profile_recorded")
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=10))
    finally:
        receipt["work_deadline_met"] = time.perf_counter() <= deadline
        cancel.set()
        timer.cancel()
        try:
            try:
                phase("runtime_close_before", runtime_created=runtime is not None)
            finally:
                # Even a failed diagnostic log write cannot skip cleanup.
                if runtime is not None:
                    runtime.close()
                    receipt["memory_after_close"] = runtime.decoder.weight_memory.stats()
                receipt["runtime_closed"] = True
            phase("runtime_close_after")
        except Exception as exc:
            failure = failure or exc
            receipt["cleanup_error"] = str(exc)
        try:
            if checkpoint is not None:
                receipt["source_identity_after"] = identity(checkpoint)
            receipt["source_sha256_after"] = hashes()
            receipt["preserved"] = (receipt.get("source_identity_before") is not None
                and receipt.get("source_identity_after") == receipt["source_identity_before"]
                and receipt["source_sha256_after"] == receipt.get("source_sha256_before")
                and sha256(reference_path) == REFERENCE_SHA256)
        except Exception as exc:
            failure = failure or exc
            receipt["preserved"] = False
            receipt["preservation_verification_error"] = str(exc)
        receipt["worker_elapsed_seconds"] = time.perf_counter() - started
        receipt["qualified"] = (failure is None and len(receipt["cases"]) == 4
            and bool(receipt["gates"]) and all(receipt["gates"].values()) and receipt["preserved"]
            and receipt["runtime_closed"] and receipt["work_deadline_met"])
        if _WORKER_WATCHDOG:
            faulthandler.cancel_dump_traceback_later()
        _LIVE_RECEIPT = None
    return receipt


def bounded_text(path):
    with path.open("rb") as handle:
        raw = handle.read(MAX_LOG_BYTES + 1)
        truncated = len(raw) > MAX_LOG_BYTES
        if truncated:
            handle.seek(-(MAX_LOG_BYTES // 2), 2)
            tail = handle.read(MAX_LOG_BYTES // 2)
            raw = raw[:MAX_LOG_BYTES // 2]
        else:
            tail = b""
    return {"text": raw.decode("utf-8", "replace"), "tail_text": tail.decode("utf-8", "replace"),
            "truncated": truncated}


def main(argv=None):
    # The supervisor never imports Torch, creates a CUDA context or loads a model.
    global _PARTIAL_PATH
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seconds", type=int, default=270,
                        help="cooperative work budget, 120..270 seconds; cleanup/termination adds at most 30 seconds")
    parser.add_argument("--worker-result", help=argparse.SUPPRESS)
    parser.add_argument("--work-deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    final = output_path(args.output)
    if not 120 <= args.max_seconds <= MAX_WORK_SECONDS:
        raise ValueError("work budget must be 120..270 seconds")
    parameters = {"output": args.output, "max_seconds": args.max_seconds}
    if args.worker_result is not None:
        target = Path(args.worker_result).resolve()
        temporary_root = (ROOT / "runtime/verification").resolve()
        if (target.name != "worker.json" or not target.parent.name.startswith("qin-host-staging-")
                or target.parent.parent != temporary_root or target.exists()
                or args.work_deadline is None or not math.isfinite(args.work_deadline)
                or not 0 < args.work_deadline - time.perf_counter() <= args.max_seconds):
            raise ValueError("invalid supervised worker request")
        _PARTIAL_PATH = target.with_name("partial.json")
        observed = worker(args.work_deadline, parameters)
        with target.open("x", encoding="utf-8") as handle:
            json.dump(observed, handle, indent=2, allow_nan=False)
        return 0 if observed["qualified"] else 1
    if args.work_deadline is not None:
        raise ValueError("work deadline is private to the supervisor")
    worker_limit, total_limit = args.max_seconds + 20, args.max_seconds + 30
    receipt = dict(schema="qin.bounded_host_staging_qualification.v1", qualified=False,
        started_utc=datetime.now(timezone.utc).isoformat(), parameters=parameters,
        expected_source_sha256=dict(SOURCE_PINS), reference_receipt_sha256=REFERENCE_SHA256,
        performance_evaluated=False, serving_default_changed=False, weights_modified=False,
        repeatable_speedup_established=False)
    supervisor = dict(overall_limit_seconds=total_limit, work_limit_seconds=args.max_seconds,
        worker_hard_limit_seconds=worker_limit, service_processes_touched=False,
        worker_started=False, worker_exited=False, worker_killed_after_timeout=False)
    try:
        no_listener()
        verification = ROOT / "runtime/verification"
        verification.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-host-staging-", dir=verification) as directory:
            temporary = Path(directory)
            target, stdout, stderr = temporary / "worker.json", temporary / "stdout.log", temporary / "stderr.log"
            command = [sys.executable, str(Path(__file__).resolve()), "--output", args.output,
                "--max-seconds", str(args.max_seconds), "--worker-result", str(target),
                "--work-deadline", str(started + args.max_seconds)]
            no_listener()
            with stdout.open("xb") as out, stderr.open("xb") as err:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
                supervisor.update(worker_started=True, worker_pid=process.pid)
                try:
                    process.wait(timeout=max(.01, started + worker_limit - time.perf_counter()))
                except subprocess.TimeoutExpired:
                    supervisor["worker_killed_after_timeout"] = True
                    process.kill()  # Only this Popen-owned worker, never a service or another process.
                    process.wait(timeout=max(.01, min(5, started + total_limit - time.perf_counter())))
                finally:
                    if process.poll() is None:
                        supervisor["worker_killed_for_supervisor_exit"] = True
                        process.kill()
                        process.wait(timeout=max(.01, min(5, started + total_limit - time.perf_counter())))
                supervisor.update(worker_exited=process.poll() is not None, worker_return_code=process.returncode)
            supervisor.update(stdout=bounded_text(stdout), stderr=bounded_text(stderr))
            if target.exists() and 0 < target.stat().st_size <= MAX_RECEIPT_BYTES:
                observed = json.loads(target.read_bytes())
                if (not isinstance(observed, dict)
                        or observed.get("schema") != "qin.bounded_host_staging_qualification.v1"
                        or type(observed.get("qualified")) is not bool):
                    raise ValueError("invalid bounded worker receipt")
                receipt = observed
            else:
                partial = target.with_name("partial.json")
                if partial.exists() and 0 < partial.stat().st_size <= MAX_RECEIPT_BYTES:
                    observed = json.loads(partial.read_bytes())
                    if (isinstance(observed, dict)
                            and observed.get("schema") == "qin.bounded_host_staging_qualification.v1"
                            and observed.get("partial") is True and observed.get("qualified") is False):
                        receipt = observed
                        receipt["partial_worker_receipt_recovered"] = True
                missing = dict(type="MissingWorkerReceipt", message="worker did not finish a bounded receipt")
                receipt["missing_worker_receipt"] = missing
                receipt.setdefault("failure", missing)
        supervisor["temporary_files_removed"] = not temporary.exists()
    except Exception as exc:
        receipt["supervisor_failure"] = dict(type=type(exc).__name__, message=str(exc))
    receipt["supervisor"] = supervisor
    if supervisor["worker_killed_after_timeout"] or supervisor.get("worker_killed_for_supervisor_exit"):
        supervisor["cleanup_verification"] = "owned process exit only; no post-kill GPU-memory observation"
    receipt["elapsed_seconds"] = time.perf_counter() - started
    receipt["overall_deadline_met"] = receipt["elapsed_seconds"] <= total_limit
    receipt["qualified"] &= (supervisor["worker_exited"] and not supervisor["worker_killed_after_timeout"]
        and not supervisor.get("worker_killed_for_supervisor_exit", False)
        and supervisor.get("worker_return_code") == 0 and receipt["overall_deadline_met"]
        and "supervisor_failure" not in receipt)
    final.parent.mkdir(parents=True, exist_ok=True)
    with final.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
    print("RESULT " + str(final), flush=True)
    return 0 if receipt["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
