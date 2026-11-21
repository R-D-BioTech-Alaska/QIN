"""Matched full-model qualification of QIN's optional two-buffer transfer.

One persistent runtime, legacy packed kernel only, cold warmup excluded.
For each language: staged_async, pipelined_async, staged_async. Every case
uses the same public nested allocator lookup. No profiler or layer callback
runs inside the matched requests. Correctness and measured speed admission
are separate: enabling requires >=5% less request time than both bracket
controls in both languages. This script never enables a serving default.
The existing observable staging harness supplies timing, state hashing,
mode setup, cold-copy progress and partial-receipt helpers.
"""
from __future__ import annotations

import sys

if "--worker-result" in sys.argv:
    print("PHASE pipelined_memory_worker_entered", flush=True)
    import faulthandler
    faulthandler.enable(file=sys.stderr, all_threads=True)
    faulthandler.dump_traceback_later(30, repeat=True, file=sys.stderr)

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import verify_bounded_host_staging_observable_20261121 as staging
from qualify_streamlined_runtime_20261121 import load_references, REFERENCE_PINS

SCHEMA = "qin.pipelined_memory_qualification.v1"
WORK_LIMIT, WORKER_LIMIT, TOTAL_LIMIT = 270, 290, 300
ENGLISH = "The capital of Alaska is"
ARABIC = " \u0627\u0644\u0645\u0637"
SOURCE_PINS = {
    "qin/weight_memory.py": "e363990af262d65bdd850a3b50f1e3d5880f16562206fa116b4f618de997705f",
    "qin/runtime.py": "55067dc82876a93f7dae705378db82e9465c0898de49acf4f15ecfa7d66ffcbb",
    "qin/gguf_cuda.py": "70590ab8b3a9c2c80b6371cb5dbe8ae4012c46d95e27da7b8649c27004107174",
    "qin/qwen35_text_decoder.py": "c076af19c3a37f22b4b537161707384bdf8d66bc142d27292c8806814dc8b1e7",
    "qin/qwen35_checkpoint.py": "8dba5d8db0ee9e13763776d3b09ba6dfc2fdf18a2d9bbc4b2065b43aafabf4b8",
    "benchmarks/verify_bounded_host_staging_observable_20261121.py": "5e68f9847ddaa79717869bcc062dc2ca778268b35c5f1a5181f25424c262cd48",
    "benchmarks/qualify_streamlined_runtime_20261121.py": "96a8eeddb1fc799a5ebfc99efb7a0a30ec266b0768bb91d4f00bd29e6f0f9136",
}
EXPECTED_CACHE = {"host_resident_bytes": 15821244416, "gpu_resident_bytes": 6442450816,
                  "pinned_host_resident_bytes": 9378793600}
EXPECTED_BUDGETS = {"host_budget_bytes": 24 << 30, "gpu_budget_bytes": 6 << 30,
                    "pinned_host_budget_bytes": 12 << 30, "workspace_budget_bytes": 256 << 20}
LATEST_REFERENCE = "qin_memory_improvements_20261121_r1.json"
LATEST_REFERENCE_SHA = "8249ee5d72c9d79e3a64e197edeaafc3e2a3214fc2f72931123df20d63f88c86"


def cache_owners(memory):
    return tuple(tuple((key, id(value)) for key, value in cache.items())
                 for cache in (memory._host, memory._gpu))


def staging_drained(memory):
    return (all(getattr(memory, name) is None for name in
        ("_staging", "_staging_stream", "_copy_stream", "_pipeline_ready", "_pipeline_consumed", "_pipeline_pending_slot"))
        and memory._pipeline_consumed_valid == [False, False] and memory._pipeline_next_slot == 0)


def mode_storage_matches(stats, mode, *, resident=True):
    slots = 2 if mode == "pipelined_async" else 1
    return (stats["host_transfer_mode"] == mode
        and stats["packed_staging_slot_count"] == slots
        and stats["packed_staging_slot_capacity_bytes"] == 64 << 20
        and stats["packed_staging_capacity_bytes"] == slots * (64 << 20)
        and stats["packed_staging_resident_bytes"] == (slots * (64 << 20) if resident else 0))


def configure_mode(memory, mode):
    """Drain via the reviewed provider boundary and warm4KiB outside timing."""
    import torch
    if mode not in ("staged_async", "pipelined_async"):
        raise ValueError("qualification accepts only the two declared asynchronous modes")
    owners, counters = cache_owners(memory), dict(memory._counts)
    before = memory.stats()
    memory._release_staging()
    if not staging_drained(memory) or cache_owners(memory) != owners or memory._counts != counters:
        raise RuntimeError("mode release did not drain while preserving caches/counters")
    memory.host_transfer_mode = mode
    memory._staging_capacity = min(64 << 20, memory.workspace_bytes // 4)
    memory._refresh_physical_memory()
    memory._check_transfer_stream()
    memory._check_workspace()
    if not mode_storage_matches(memory.stats(), mode, resident=False):
        raise RuntimeError("mode capacity differs before setup allocation")
    source = next((value for value in memory._host.values() if value.is_pinned()), None)
    if source is None or source.numel() < 4096:
        raise RuntimeError("missing warmed owned pinned source for4KiB setup")
    copy_before = memory.stats()
    warm_view = memory._window(0, 0, 4096, host=source)
    torch.cuda.synchronize(memory.device)
    del warm_view
    after = memory.stats()
    delta = {key: after[key]-copy_before[key] for key in staging.WORK}
    if (not mode_storage_matches(after, mode) or cache_owners(memory) != owners
            or any(after[key] != before[key] for key in EXPECTED_CACHE)
            or delta["host_to_device_bytes"] != 4096
            or any(value != 0 for key, value in delta.items() if key != "host_to_device_bytes")):
        raise RuntimeError("excluded mode setup changed packed caches or undeclared work")
    return dict(mode=mode, drained_before_mutation=True, cache_owners_preserved=True,
        counters_preserved_by_release=True, setup_copy_bytes=4096,
        setup_copy_work_delta=delta, before=before, after=after)


@contextmanager
def selected_mode(memory, mode, switches, label):
    previous, capacity = memory.host_transfer_mode, memory._staging_capacity
    owners = cache_owners(memory)
    event = dict(label=label, previous_mode=previous, selected_mode=mode, restored=False)
    switches.append(event)
    try:
        event["entry_setup"] = configure_mode(memory, mode)
        yield event
    finally:
        event["exit_setup"] = configure_mode(memory, previous)
        event["restored"] = (memory.host_transfer_mode == previous
            and memory._staging_capacity == capacity and cache_owners(memory) == owners
            and mode_storage_matches(memory.stats(), previous))
        if not event["restored"]:
            raise RuntimeError("drained mode transition did not restore the prior configuration")


def latest_references():
    path = ROOT / "benchmarks/results" / LATEST_REFERENCE
    if not 0 < path.stat().st_size <= staging.MAX_RECEIPT_BYTES or staging.sha256(path) != LATEST_REFERENCE_SHA:
        raise RuntimeError("latest full-state native reference changed")
    prior = json.loads(path.read_bytes())
    if prior.get("qualified") is not True or not all(prior["gates"].values()):
        raise RuntimeError("latest full-state native reference is not qualified")
    selected = {language: next(case for case in prior["cases"]
        if case["language"] == language and case["variant"] == "candidate") for language in ("english", "arabic")}
    if any(not full_state(case) or case["mode"] != "staged_async" for case in selected.values()):
        raise RuntimeError("latest reference lacks complete staged_async states")
    return selected, prior["source_identity_after"]


def source_hashes():
    paths = set((ROOT / "qin").glob("*.py")) | {ROOT / name for name in SOURCE_PINS}
    paths.add(Path(__file__).resolve())
    return {p.relative_to(ROOT).as_posix(): staging.sha256(p) for p in sorted(paths)}


def full_state(case):
    state = case["state"]
    return (state["completed_layers"] == 64 and len(state["layers"]) == 64
        and state["position"] == len(case["processed_ids"])
        and all(len(layer) == 2 and all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
                                       for v in layer.values()) for layer in state["layers"]))


def exact_pair(left, right):
    return (left["state"] == right["state"]
        and left["final_logits_sha256"] == right["final_logits_sha256"]
        and left["processed_ids"] == right["processed_ids"]
        and all(left["result"][k] == right["result"][k] for k in ("token_ids", "text", "finish_reason", "usage"))
        and left["result"]["text"].encode("utf-8") == right["result"]["text"].encode("utf-8"))


def reference_matches(case, reference):
    return (all(case["result"][k] == reference["result"][k] for k in ("token_ids", "finish_reason"))
        and case["result"]["text"].encode("utf-8") == reference["result"]["text"].encode("utf-8")
        and case["final_logits_sha256"] == reference["final_logits_sha256"]
        and ("final_state" not in reference or case["state"] == reference["final_state"]))


def performance(before, candidate, after):
    def row(case):
        metrics = case["result"]["metrics"]
        steps = metrics["decode_step_seconds"]
        values = [case["synchronized_seconds"], metrics["prefill_seconds"], *steps]
        if (len(steps) != 7 or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                or not math.isfinite(v) or v <= 0 for v in values)):
            raise ValueError("invalid eight-token request timing")
        return dict(request_seconds=case["synchronized_seconds"], prefill_seconds=metrics["prefill_seconds"],
            decode_step_seconds=steps, decode_seconds=sum(steps), decode_tokens_per_second=7 / sum(steps))
    b, c, a = row(before), row(candidate), row(after)
    return dict(control_before=b, candidate=c, control_after=a,
        request_speedup_vs_before=b["request_seconds"] / c["request_seconds"],
        request_speedup_vs_after=a["request_seconds"] / c["request_seconds"],
        decode_speedup_vs_before=b["decode_seconds"] / c["decode_seconds"],
        decode_speedup_vs_after=a["decode_seconds"] / c["decode_seconds"],
        at_least_five_percent_faster_than_both_controls=c["request_seconds"]
            <= .95 * min(b["request_seconds"], a["request_seconds"]),
        repeatable_speedup_established=False)


def worker(deadline):
    started = time.perf_counter()
    receipt = dict(schema=SCHEMA, started_utc=datetime.now(timezone.utc).isoformat(), qualified=False,
        correctness_qualified=False, performance_gate_passed=False, eligible_for_enablement=False,
        cases=[], mode_switches=[], gates={}, performance={},
        repeatable_speedup_established=False, production_enabled=False, runtime_closed=False,
        kernel_variant="legacy", profiler_used=False, source_counter_is_physical_disk_io=False,
        comparison="pipelined_async two64MiB slots versus staged_async one64MiB slot; identical nested allocator lookup",
        expected_source_sha256=SOURCE_PINS, reference_receipt_sha256=REFERENCE_PINS,
        latest_full_state_reference_sha256=LATEST_REFERENCE_SHA,
        speed_gate="candidate request time <=95% of each bracket control in each language",
        runtime_instances_requested=1,
        fixed_settings=dict(host_gib=24, gpu_gib=6, pinned_host_gib=12,
                            workspace_mib=256, prefill_chunk_size=8, max_context=2048),
        staging_bytes=dict(control=64 << 20, candidate=128 << 20, per_slot=64 << 20),
        allocator_lookup="single_nested_snapshot", allocator_method_replaced=False,
        full_checkpoint_sha256_recomputed=False, weights_modified=False, ollama_called=False)
    staging._LIVE_RECEIPT = receipt
    runtime, checkpoint, failure = None, None, None
    cancel = threading.Event()
    timer = threading.Timer(max(0, deadline - started), cancel.set)
    timer.daemon = True
    timer.start()
    try:
        staging.phase("pipelined_comparison_preflight_before")
        receipt["source_sha256_before"] = source_hashes()
        if any(receipt["source_sha256_before"].get(k) != v for k, v in SOURCE_PINS.items()):
            raise RuntimeError("pipelined candidate or immutable helper source pin differs")
        staging.no_listener()
        import psutil
        if psutil.virtual_memory().available < 32 << 30:
            raise RuntimeError("less than32GiB available RAM")
        english, arabic, reference_identity = load_references()
        references = {"english": english, "arabic": arabic}
        latest, latest_identity = latest_references()
        if latest_identity != reference_identity:
            raise RuntimeError("native full-state reference checkpoint identities differ")
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
        checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
        receipt["source_identity_before"] = staging.identity(checkpoint)
        if receipt["source_identity_before"] != reference_identity:
            raise RuntimeError("installed checkpoint differs from the native references")
        staging.phase("torch_and_native_imports_before")
        import torch
        from qin.runtime import QINRuntime
        from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
        staging.phase("torch_and_native_imports_after")
        monitor = NvmlDeviceMemory(cuda_device_uuid(torch.cuda.current_device()))
        try:
            receipt["initial_global_memory"] = monitor.read()
        finally:
            monitor.close()
        if receipt["initial_global_memory"]["free_bytes"] < int(7.5 * (1 << 30)):
            raise RuntimeError("less than7.5GiB observed global GPU headroom")
        staging.phase("runtime_initialization_before")
        runtime = QINRuntime(checkpoint, device="cuda", host_budget_gib=24, gpu_budget_gib=6,
            pinned_host_budget_gib=12, workspace_mib=256, max_context=2048, prefill_chunk_size=8,
            host_transfer_mode="staged_async", kernel_variant="legacy")
        memory = runtime.decoder.weight_memory
        receipt["initialization_seconds"] = runtime.initialization_seconds
        receipt["pytorch"] = str(torch.__version__)
        if (memory._fused_backend is None or memory._fused_backend.kernel_variant != "legacy"
                or memory.host_transfer_mode != "staged_async" or runtime.tokenizer.encode("The") != [760]):
            raise RuntimeError("required legacy native baseline is unavailable")
        allocator = type(memory)._cuda_available_bytes
        if "_cuda_available_bytes" in memory.__dict__ or memory._cuda_available_bytes.__func__ is not allocator:
            raise RuntimeError("allocator method is unexpectedly overridden")
        nested = torch.cuda.memory_stats_as_nested_dict(memory.device)
        if any(type(nested[name]["all"]["current"]) is not int
               or nested[name]["all"]["current"] < 0 for name in ("reserved_bytes", "allocated_bytes")):
            raise RuntimeError("required public nested allocator snapshot is unavailable")
        receipt["gpu_free_reserve_bytes"] = memory.reserve_free_bytes
        receipt["host_free_reserve_bytes"] = memory.reserve_host_free_bytes
        for language, prompt in (("english", ENGLISH), ("arabic", ARABIC)):
            if runtime.tokenizer.encode(prompt) != references[language]["input_token_ids"]:
                raise RuntimeError("native reference input tokens differ: " + language)
        staging.phase("runtime_initialization_after", initialization_seconds=runtime.initialization_seconds)
        source_method = memory._source_bytes
        with staging.cold_source_progress(memory):
            receipt["warmup"] = staging.case(runtime, "cold_warmup", cancel, deadline, prompt="The", count=1)
        if memory._source_bytes != source_method:
            raise RuntimeError("cold-only source instrumentation was not restored")
        staging.phase("cold_warmup_complete_instrumentation_restored")
        if any(memory.stats()[k] != v for k, v in EXPECTED_CACHE.items()):
            raise RuntimeError("cold warmup did not establish the qualified packed cache")
        row_bytes = runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"]
        warmed_owners = cache_owners(memory)
        for language, prompt in (("english", ENGLISH), ("arabic", ARABIC)):
            group = []
            for variant, mode in (("control_before", "staged_async"),
                    ("candidate", "pipelined_async"), ("control_after", "staged_async")):
                label = language + "_" + variant
                staging.phase("mode_setup_before", label=label, mode=mode)
                with selected_mode(memory, mode, receipt["mode_switches"], label):
                    if (memory._fused_backend.kernel_variant != "legacy"
                            or "_cuda_available_bytes" in memory.__dict__
                            or memory._cuda_available_bytes.__func__ is not allocator
                            or cache_owners(memory) != warmed_owners):
                        raise RuntimeError("backend, allocator, or packed cache owners changed")
                    global_before = memory._physical_monitor.read()
                    host_before = int(psutil.virtual_memory().available)
                    staging.phase("mode_setup_after", label=label, mode=mode, allocator="single_nested_snapshot")
                    record = staging.case(runtime, label, cancel, deadline, prompt=prompt, count=8)
                    record.update(language=language, variant=variant, allocator_lookup="single_nested_snapshot",
                        selected_kernel_variant=memory._fused_backend.kernel_variant,
                        global_memory_before_case=global_before,
                        global_memory_after_case=memory._physical_monitor.read(),
                        host_available_before_bytes=host_before,
                        host_available_after_bytes=int(psutil.virtual_memory().available),
                        packed_cache_owners_preserved=cache_owners(memory) == warmed_owners,
                        allocator_method_unchanged=("_cuda_available_bytes" not in memory.__dict__
                            and memory._cuda_available_bytes.__func__ is allocator))
                receipt["cases"].append(record)
                group.append(record)
                staging.phase("case_recorded", label=label, completed_cases=len(receipt["cases"]))
            before, candidate, after = group
            reference = references[language]
            expected_processed = reference["input_token_ids"] + reference["result"]["token_ids"][:-1]
            checks = dict(
                full_state_shape=all(full_state(c) for c in group),
                exact_state_logits_ids_utf8=exact_pair(before, candidate) and exact_pair(before, after),
                native_reference_preserved=all(reference_matches(c, reference) for c in group),
                latest_full_state_reference_exact=all(exact_pair(c, latest[language]) for c in group),
                exact_processed_ids=all(c["processed_ids"] == expected_processed for c in group),
                eight_outputs=all(len(c["result"]["token_ids"]) == 8 for c in group),
                matched_work_and_traffic=all(c["work_delta"] == before["work_delta"] for c in group),
                warm_source_only_embeddings=all(c["work_delta"]["source_fetch_bytes"]
                    == len(expected_processed) * row_bytes for c in group),
                no_prefix_shortcuts=all(c["result"]["metrics"]["reused_prefix_tokens"] == 0 for c in group),
                packed_cache_fixed=all(c["memory_before"][k] == v and c["memory_after"][k] == v
                    for c in group for k, v in EXPECTED_CACHE.items()),
                packed_cache_owners_preserved=all(c["packed_cache_owners_preserved"] for c in group),
                exact_fixed_budgets=all(c[where][key] == value for c in group
                    for where in ("memory_before", "memory_after") for key, value in EXPECTED_BUDGETS.items()),
                budgets_respected=all(c["memory_after"][tier + "_resident_bytes"]
                    <= c["memory_after"][tier + "_budget_bytes"] for c in group for tier in ("host", "gpu", "pinned_host")),
                workspace_respected=all(c["memory_after"]["peak_decode_workspace_estimate"]
                    <= c["memory_after"]["workspace_budget_bytes"] for c in group),
                asynchronous_transfers_exercised=all(c["transfer_delta"]["asynchronous_transfer_bytes"] > 0
                    and c["transfer_delta"]["asynchronous_transfer_windows"] > 0 for c in group),
                matched_staged_and_async_bytes=all(c["transfer_delta"][key] == before["transfer_delta"][key]
                    for c in group for key in ("staged_transfer_bytes", "asynchronous_transfer_bytes")),
                control_one_slot=all(mode_storage_matches(c[where], "staged_async")
                    for c in (before, after) for where in ("memory_before", "memory_after")),
                candidate_two_slots=all(mode_storage_matches(candidate[where], "pipelined_async")
                    for where in ("memory_before", "memory_after")),
                bounded_candidate_allocated_peak=candidate["cuda_allocated_peak_bytes"]
                    <= max(before["cuda_allocated_peak_bytes"], after["cuda_allocated_peak_bytes"]) + (65 << 20),
                global_gpu_reserve_preserved=all(c[where]["free_bytes"] >= memory.reserve_free_bytes
                    for c in group for where in ("global_memory_before_case", "global_memory_after_case")),
                conservative_workspace_headroom=all(c[where]["physical_gpu_memory"]["available_bound_bytes"]
                    >= memory.workspace_bytes + memory.reserve_free_bytes
                    for c in group for where in ("memory_before", "memory_after")),
                host_reserve_preserved=all(c[key] >= memory.reserve_host_free_bytes for c in group
                    for key in ("host_available_before_bytes", "host_available_after_bytes")),
                identical_allocator_method=all(c["allocator_method_unchanged"] for c in group),
                legacy_backend_only=all(c["selected_kernel_variant"] == "legacy" for c in group))
            receipt["gates"].update({language + "_" + key: value for key, value in checks.items()})
            receipt["performance"][language] = performance(before, candidate, after)
            staging.phase("language_comparison_recorded", language=language)
        receipt["gates"]["drained_mode_changes_restored"] = (len(receipt["mode_switches"]) == 6
            and all(s["restored"] and all(s[side]["drained_before_mutation"]
                and s[side]["cache_owners_preserved"] and s[side]["counters_preserved_by_release"]
                for side in ("entry_setup", "exit_setup")) for s in receipt["mode_switches"]))
        receipt["gates"]["original_staged_mode_restored"] = (memory.host_transfer_mode == "staged_async"
            and mode_storage_matches(memory.stats(), "staged_async") and memory._copy_stream is None)
        receipt["candidate_faster_in_both_languages"] = len(receipt["performance"]) == 2 and all(
            p["at_least_five_percent_faster_than_both_controls"] for p in receipt["performance"].values())
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=12))
    finally:
        receipt["work_deadline_met"] = time.perf_counter() <= deadline
        cancel.set()
        timer.cancel()
        try:
            try:
                staging.phase("runtime_close_before", runtime_created=runtime is not None)
            finally:
                if runtime is not None:
                    runtime.close()
                    receipt["memory_after_close"] = runtime.decoder.weight_memory.stats()
                    receipt["gates"]["runtime_storage_released"] = (staging_drained(runtime.decoder.weight_memory)
                        and receipt["memory_after_close"]["closed"] is True
                        and all(receipt["memory_after_close"][key] == 0 for key in
                            ("host_resident_bytes", "gpu_resident_bytes", "pinned_host_resident_bytes", "packed_staging_resident_bytes")))
                receipt["runtime_closed"] = True
            staging.phase("runtime_close_after")
        except Exception as exc:
            failure = failure or exc
            receipt["cleanup_error"] = str(exc)
        try:
            if checkpoint is not None:
                receipt["source_identity_after"] = staging.identity(checkpoint)
            receipt["source_sha256_after"] = source_hashes()
            receipt["preserved"] = (receipt.get("source_identity_before") is not None
                and receipt.get("source_identity_after") == receipt["source_identity_before"]
                and receipt["source_sha256_after"] == receipt.get("source_sha256_before")
                and all(staging.sha256(ROOT / "benchmarks/results" / name) == value
                    for name, value in {**REFERENCE_PINS, LATEST_REFERENCE: LATEST_REFERENCE_SHA}.items()))
        except Exception as exc:
            failure = failure or exc
            receipt["preserved"] = False
            receipt["preservation_verification_error"] = str(exc)
        receipt["worker_elapsed_seconds"] = time.perf_counter() - started
        receipt["qualified"] = (failure is None and len(receipt["cases"]) == 6
            and bool(receipt["gates"]) and all(receipt["gates"].values()) and receipt["preserved"]
            and receipt["runtime_closed"] and receipt["work_deadline_met"])
        receipt["correctness_qualified"] = receipt["qualified"]
        receipt["performance_gate_passed"] = bool(receipt.get("candidate_faster_in_both_languages", False))
        receipt["eligible_for_enablement"] = receipt["correctness_qualified"] and receipt["performance_gate_passed"]
        staging._LIVE_RECEIPT = None
        if "faulthandler" in sys.modules:
            sys.modules["faulthandler"].cancel_dump_traceback_later()
    return receipt


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker-result", help=argparse.SUPPRESS)
    parser.add_argument("--work-deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    final = staging.output_path(args.output)
    if args.worker_result is not None:
        target = Path(args.worker_result).resolve()
        if (target.name != "worker.json" or not target.parent.name.startswith("qin-pipelined-memory-")
                or target.parent.parent != (ROOT / "runtime/verification").resolve() or target.exists()
                or args.work_deadline is None or not math.isfinite(args.work_deadline)
                or not 0 < args.work_deadline - time.perf_counter() <= WORK_LIMIT):
            raise ValueError("invalid supervised worker request")
        staging._PARTIAL_PATH = target.with_name("partial.json")
        observed = worker(args.work_deadline)
        with target.open("x", encoding="utf-8") as handle:
            json.dump(observed, handle, indent=2, allow_nan=False)
        return 0 if observed["qualified"] else 1
    if args.work_deadline is not None:
        raise ValueError("work deadline is private to the supervisor")
    receipt = dict(schema=SCHEMA, qualified=False, correctness_qualified=False,
                   performance_gate_passed=False, eligible_for_enablement=False, production_enabled=False,
                   repeatable_speedup_established=False, started_utc=datetime.now(timezone.utc).isoformat())
    supervisor = dict(overall_limit_seconds=TOTAL_LIMIT, work_limit_seconds=WORK_LIMIT,
        worker_hard_limit_seconds=WORKER_LIMIT, service_processes_touched=False,
        worker_started=False, worker_exited=False, worker_killed_after_timeout=False)
    try:
        staging.no_listener()
        verification = ROOT / "runtime/verification"
        verification.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-pipelined-memory-", dir=verification) as directory:
            temporary = Path(directory)
            target, stdout, stderr = temporary / "worker.json", temporary / "stdout.log", temporary / "stderr.log"
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--output", args.output,
                       "--worker-result", str(target), "--work-deadline", str(started + WORK_LIMIT)]
            staging.no_listener()
            with stdout.open("xb") as out, stderr.open("xb") as err:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
                supervisor.update(worker_started=True, worker_pid=process.pid)
                try:
                    process.wait(timeout=max(.01, started + WORKER_LIMIT - time.perf_counter()))
                except subprocess.TimeoutExpired:
                    supervisor["worker_killed_after_timeout"] = True
                    process.kill()
                    process.wait(timeout=max(.01, min(5, started + TOTAL_LIMIT - time.perf_counter())))
                finally:
                    if process.poll() is None:
                        supervisor["worker_killed_for_supervisor_exit"] = True
                        process.kill()
                        process.wait(timeout=max(.01, min(5, started + TOTAL_LIMIT - time.perf_counter())))
                supervisor.update(worker_exited=process.poll() is not None, worker_return_code=process.returncode)
            supervisor.update(stdout=staging.bounded_text(stdout), stderr=staging.bounded_text(stderr))
            partial = target.with_name("partial.json")
            chosen = target if target.exists() else partial
            if chosen.exists():
                if not 0 < chosen.stat().st_size <= staging.MAX_RECEIPT_BYTES:
                    raise ValueError("worker receipt size is outside the bounded range")
                observed = json.loads(chosen.read_bytes())
                if (not isinstance(observed, dict) or observed.get("schema") != SCHEMA
                        or type(observed.get("qualified")) is not bool):
                    raise ValueError("invalid bounded worker receipt")
                if chosen == partial and (observed.get("partial") is not True or observed["qualified"] is not False):
                    raise ValueError("partial receipt cannot qualify")
                receipt = observed
                if chosen == partial:
                    receipt["partial_worker_receipt_recovered"] = True
            if chosen != target or not target.exists():
                missing = dict(type="MissingWorkerReceipt", message="worker did not finish a bounded receipt")
                receipt["missing_worker_receipt"] = missing
                receipt.setdefault("failure", missing)
        supervisor["temporary_files_removed"] = not temporary.exists()
    except Exception as exc:
        receipt["supervisor_failure"] = dict(type=type(exc).__name__, message=str(exc))
    receipt["supervisor"] = supervisor
    receipt["elapsed_seconds"] = time.perf_counter() - started
    receipt["overall_deadline_met"] = receipt["elapsed_seconds"] <= TOTAL_LIMIT
    receipt["qualified"] &= (supervisor["worker_exited"] and not supervisor["worker_killed_after_timeout"]
        and not supervisor.get("worker_killed_for_supervisor_exit", False)
        and supervisor.get("worker_return_code") == 0 and receipt["overall_deadline_met"]
        and "supervisor_failure" not in receipt)
    receipt["correctness_qualified"] = receipt["qualified"]
    receipt["eligible_for_enablement"] = (receipt["correctness_qualified"]
        and receipt.get("performance_gate_passed") is True)
    final.parent.mkdir(parents=True, exist_ok=True)
    with final.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
    print("RESULT " + str(final), flush=True)
    return 0 if receipt["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
