"""Bounded matched 6 -> 12 -> 6 GiB packed GPU residency qualification.

Each budget gets a fresh sequential runtime, identical cold warmup and two
eight-output requests. All arithmetic, staging, source and other budgets stay
fixed. Any improvement is attributed to additional GPU residency, never to a
scheduling change or a larger-model capacity claim. This does not enable a
service setting. Correctness, reduced traffic and measured speed must all pass.
"""
from __future__ import annotations

import sys

if "--worker-result" in sys.argv:
    print("PHASE cache_budget_worker_entered", flush=True)
    import faulthandler
    faulthandler.enable(file=sys.stderr, all_threads=True)
    faulthandler.dump_traceback_later(30, repeat=True, file=sys.stderr)

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import qualify_pipelined_memory_20261121 as native
staging = native.staging

SCHEMA = "qin.cache_budget_qualification.v1"
WORK_LIMIT, WORKER_LIMIT, TOTAL_LIMIT = 270, 290, 300
GIB, MIB = 1 << 30, 1 << 20
PLAN = (("control_before", 6), ("candidate", 12), ("control_after", 6))
PACKED_HOST_BYTES = 15821244416
BASELINE_GPU_BYTES = 6442450816
GPU_RESERVE, HOST_RESERVE, WORKSPACE = 768 * MIB, 2 * GIB, 256 * MIB
ADMISSION_MARGIN = 64 * MIB
CACHE_FILL_TOLERANCE = 1 * MIB
COMPUTATION = ("projections", "projection_batches", "row_requests", "fused_rows", "fused_projections")
HEADROOM_REFERENCE = "qin_pipelined_memory_qualification_20261121_r1.json"
HEADROOM_REFERENCE_SHA = "a9dd0b65144023ca80f9bd015d7f2ae7c995b4fe1d520d87e778a4e005344fe4"
SOURCE_PINS = dict(native.SOURCE_PINS, **{
    "benchmarks/qualify_pipelined_memory_20261121.py": "878ed65765e396b804e620859f0934cfe85783c5f1db0467c5fe9232df980ff5"})
REFERENCE_PINS = {**native.REFERENCE_PINS, native.LATEST_REFERENCE: native.LATEST_REFERENCE_SHA,
                  HEADROOM_REFERENCE: HEADROOM_REFERENCE_SHA}


def source_hashes():
    paths = set((ROOT / "qin").glob("*.py")) | {ROOT / name for name in SOURCE_PINS}
    paths.add(Path(__file__).resolve())
    return {p.relative_to(ROOT).as_posix(): staging.sha256(p) for p in sorted(paths)}


def checked_headroom_reference():
    path = ROOT / "benchmarks/results" / HEADROOM_REFERENCE
    if not 0 < path.stat().st_size <= staging.MAX_RECEIPT_BYTES or staging.sha256(path) != HEADROOM_REFERENCE_SHA:
        raise RuntimeError("qualified physical-headroom reference changed")
    prior = json.loads(path.read_bytes())
    if prior.get("correctness_qualified") is not True or not all(prior["gates"].values()):
        raise RuntimeError("physical-headroom reference did not pass correctness")
    controls = [c for c in prior["cases"] if c["variant"] != "candidate"]
    if len(controls) != 4 or any(c["memory_after"]["gpu_resident_bytes"] != BASELINE_GPU_BYTES
            or c["mode"] != "staged_async" for c in controls):
        raise RuntimeError("physical-headroom reference has different control residency")
    free = min(c[key]["free_bytes"] for c in controls
               for key in ("global_memory_before_case", "global_memory_after_case"))
    return dict(noncache_allowance_bytes=max(0, prior["initial_global_memory"]["free_bytes"]
                - free - BASELINE_GPU_BYTES), source_identity=prior["source_identity_after"],
                initial_global_memory=prior["initial_global_memory"],
                minimum_control_global_free_bytes=free,
                observation_is_reservation=False)


def admission_plan(gpu_gib, known_noncache, observed_noncache=0):
    """A fresh global floor, in addition to every unchanged provider guard."""
    if gpu_gib not in (6, 12) or min(known_noncache, observed_noncache) < 0:
        raise ValueError("invalid declared cache/headroom plan")
    allowance = max(known_noncache, observed_noncache)
    return dict(gpu_budget_bytes=gpu_gib * GIB,
        known_noncache_allowance_bytes=known_noncache,
        observed_control_noncache_allowance_bytes=observed_noncache,
        noncache_allowance_bytes=allowance, gpu_reserve_bytes=GPU_RESERVE,
        workspace_bytes=WORKSPACE, extra_margin_bytes=ADMISSION_MARGIN,
        required_global_free_bytes=gpu_gib * GIB + allowance + GPU_RESERVE + WORKSPACE + ADMISSION_MARGIN)


def observe_resources(monitor):
    import psutil
    return dict(global_gpu=monitor.read(), process_rss_bytes=int(psutil.Process().memory_info().rss),
                host_available_bytes=int(psutil.virtual_memory().available),
                monotonic_seconds=time.perf_counter())


def require_headroom(observation, plan):
    gpu = observation["global_gpu"]
    if (gpu.get("source") != "nvml_device_global" or type(gpu.get("free_bytes")) is not int
            or not 0 <= gpu["free_bytes"] <= gpu["total_bytes"]
            or gpu["free_bytes"] < plan["required_global_free_bytes"]
            or observation["host_available_bytes"] < 32 * GIB):
        raise RuntimeError("fresh physical headroom cannot admit the declared cache safely")


def noncache_growth(session):
    observations = session["resource_observations"]
    return max(0, observations[0]["global_gpu"]["free_bytes"]
        - min(o["global_gpu"]["free_bytes"] for o in observations)
        - session["warmed_memory"]["gpu_resident_bytes"])


def cache_configuration_matches(memory, gpu_gib):
    budgets = dict(host_budget_bytes=24 * GIB, gpu_budget_bytes=gpu_gib * GIB,
                   pinned_host_budget_bytes=12 * GIB, workspace_budget_bytes=WORKSPACE)
    gpu = memory["gpu_resident_bytes"]
    fill = (gpu == BASELINE_GPU_BYTES if gpu_gib == 6 else
            12 * GIB - CACHE_FILL_TOLERANCE <= gpu <= 12 * GIB)
    return (all(memory[k] == v for k, v in budgets.items()) and fill
        and memory["host_resident_bytes"] == PACKED_HOST_BYTES
        and memory["pinned_host_resident_bytes"] == PACKED_HOST_BYTES - gpu
        and memory["pinned_host_allocation_failures"] == 0
        and memory["host_admission_rejections"] == 0
        and native.mode_storage_matches(memory, "staged_async")
        and memory["kernel_variant_active"] == "legacy")


def expected_traffic(case, row_bytes):
    # Five-token English prefill shares weights in one batch; Arabic is one
    # token. Both requests execute one prefill pass plus seven decode passes.
    memory = case["memory_after"]
    packed_per_forward = memory["host_resident_bytes"] - memory["gpu_resident_bytes"]
    embeddings = len(case["processed_ids"]) * row_bytes
    return dict(packed_weight_bytes_per_forward=packed_per_forward,
        weight_passes=8, packed_weight_transfer_bytes=8 * packed_per_forward,
        embedding_transfer_bytes=embeddings,
        total_host_to_device_bytes=8 * packed_per_forward + embeddings)


def traffic_matches(case, row_bytes):
    expected = expected_traffic(case, row_bytes)
    return (case["work_delta"]["host_to_device_bytes"] == expected["total_host_to_device_bytes"]
        and case["work_delta"]["source_fetch_bytes"] == expected["embedding_transfer_bytes"]
        and case["transfer_delta"]["staged_transfer_bytes"] == expected["packed_weight_transfer_bytes"]
        and case["transfer_delta"]["asynchronous_transfer_bytes"] == expected["packed_weight_transfer_bytes"])


def closed_storage(memory, stats):
    return (native.staging_drained(memory) and stats["closed"] is True
        and all(stats[k] == 0 for k in ("host_resident_bytes", "gpu_resident_bytes",
                "pinned_host_resident_bytes", "packed_staging_resident_bytes")))


def run_session(session, checkpoint, references, monitor, cancel, deadline, plan, receipt):
    import torch
    from qin.runtime import QINRuntime
    runtime = memory = source_method = None
    session.update(runtime_created=False, runtime_closed=False, cleanup_complete=False,
                   resource_observations=[], admission=plan, cases=[])
    try:
        staging.no_listener()
        if time.perf_counter() >= deadline:
            raise TimeoutError("deadline before a new cache session")
        initial = observe_resources(monitor)
        session["resource_observations"].append(initial)
        session["resources_before_initialization"] = initial
        require_headroom(initial, plan)
        staging.phase("cache_runtime_initialization_before", variant=session["variant"], gpu_gib=session["gpu_gib"])
        runtime = QINRuntime(checkpoint, device="cuda", host_budget_gib=24,
            gpu_budget_gib=session["gpu_gib"], pinned_host_budget_gib=12, workspace_mib=256,
            max_context=2048, prefill_chunk_size=8, host_transfer_mode="staged_async", kernel_variant="legacy")
        session["runtime_created"] = True
        memory = runtime.decoder.weight_memory
        session["initialization_seconds"] = runtime.initialization_seconds
        if (memory._fused_backend is None or memory._fused_backend.kernel_variant != "legacy"
                or memory.host_transfer_mode != "staged_async"
                or memory.reserve_free_bytes != GPU_RESERVE or memory.reserve_host_free_bytes != HOST_RESERVE
                or runtime.tokenizer.encode("The") != [760]):
            raise RuntimeError("native backend, memory reserves or warmup token changed")
        allocator = type(memory)._cuda_available_bytes
        if "_cuda_available_bytes" in memory.__dict__ or memory._cuda_available_bytes.__func__ is not allocator:
            raise RuntimeError("allocator method is unexpectedly overridden")
        for language, prompt in (("english", native.ENGLISH), ("arabic", native.ARABIC)):
            if runtime.tokenizer.encode(prompt) != references[language]["input_token_ids"]:
                raise RuntimeError("reference input tokens changed")
        session["resource_observations"].append(observe_resources(monitor))
        source_method = memory._source_bytes
        with staging.cold_source_progress(memory):
            session["cold_warmup"] = staging.case(runtime, session["variant"] + "_cold_warmup",
                                                  cancel, deadline, prompt="The", count=1)
        if memory._source_bytes != source_method:
            raise RuntimeError("cold source instrumentation did not restore")
        session["resource_observations"].append(observe_resources(monitor))
        session["warmed_memory"] = memory.stats()
        if not cache_configuration_matches(session["warmed_memory"], session["gpu_gib"]):
            raise RuntimeError("declared packed cache did not fully admit within the existing guards")
        owners = native.cache_owners(memory)
        row_bytes = runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"]
        session["embedding_row_bytes"] = row_bytes
        for language, prompt in (("english", native.ENGLISH), ("arabic", native.ARABIC)):
            before = observe_resources(monitor)
            session["resource_observations"].append(before)
            label = language + "_" + session["variant"]
            record = staging.case(runtime, label, cancel, deadline, prompt=prompt, count=8)
            after = observe_resources(monitor)
            session["resource_observations"].append(after)
            record.update(language=language, variant=session["variant"], gpu_budget_gib=session["gpu_gib"],
                resources_before_case=before, resources_after_case=after,
                packed_cache_owners_preserved=native.cache_owners(memory) == owners,
                allocator_method_unchanged=("_cuda_available_bytes" not in memory.__dict__
                    and memory._cuda_available_bytes.__func__ is allocator),
                kernel_variant_active=memory._fused_backend.kernel_variant)
            record["expected_traffic"] = expected_traffic(record, row_bytes)
            session["cases"].append(record)
            receipt["cases"].append(record)
            if not (native.full_state(record) and native.reference_matches(record, references[language])
                    and native.exact_pair(record, receipt["latest_reference_cases"][language])
                    and traffic_matches(record, row_bytes)
                    and record["packed_cache_owners_preserved"]
                    and cache_configuration_matches(record["memory_before"], session["gpu_gib"])
                    and cache_configuration_matches(record["memory_after"], session["gpu_gib"])):
                raise RuntimeError("case failed reference, cache ownership, or byte accounting")
            staging.phase("cache_case_recorded", label=label, seconds=record["synchronized_seconds"])
        session["observed_noncache_allowance_bytes"] = noncache_growth(session)
    finally:
        # Never initialize another runtime until closure and allocator cleanup
        # have completed. GPU allocations from a failed close remain owned.
        try:
            staging.phase("cache_runtime_close_before", variant=session["variant"], runtime_created=runtime is not None)
        finally:
            if runtime is not None:
                runtime.close()
                session["memory_after_close"] = memory.stats()
                session["runtime_closed"] = closed_storage(memory, session["memory_after_close"])
                if not session["runtime_closed"]:
                    raise RuntimeError("cache session did not release all provider storage")
            else:
                session["runtime_closed"] = True
            runtime = memory = source_method = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            session["cuda_allocated_after_cleanup_bytes"] = int(torch.cuda.memory_allocated())
            session["cuda_reserved_after_cleanup_bytes"] = int(torch.cuda.memory_reserved())
            session["resources_after_cleanup"] = observe_resources(monitor)
            session["cleanup_complete"] = (session["cuda_allocated_after_cleanup_bytes"] == 0
                and session["resources_after_cleanup"]["host_available_bytes"] >= HOST_RESERVE)
            if not session["cleanup_complete"]:
                raise RuntimeError("previous session still owns tensor storage or lacks host reserve")
        staging.phase("cache_runtime_close_after", variant=session["variant"])


def qualify_cases(receipt, references):
    for language in ("english", "arabic"):
        group = [next(c for c in receipt["cases"] if c["language"] == language and c["variant"] == variant)
                 for variant, _ in PLAN]
        before, candidate, after = group
        expected_processed = references[language]["input_token_ids"] + references[language]["result"]["token_ids"][:-1]
        checks = dict(
            full_state_shape=all(native.full_state(c) for c in group),
            exact_state_logits_ids_utf8_usage=native.exact_pair(before, candidate) and native.exact_pair(before, after),
            latest_native_reference=all(native.exact_pair(c, receipt["latest_reference_cases"][language]) for c in group),
            exact_processed_ids=all(c["processed_ids"] == expected_processed for c in group),
            eight_outputs=all(len(c["result"]["token_ids"]) == 8 for c in group),
            identical_computation=all(c["work_delta"][k] == before["work_delta"][k] for c in group for k in COMPUTATION),
            no_prefix_shortcuts=all(c["result"]["metrics"]["reused_prefix_tokens"] == 0 for c in group),
            unchanged_provider_and_owners=all(c["packed_cache_owners_preserved"] and c["allocator_method_unchanged"]
                and c["mode"] == "staged_async" and c["kernel_variant_active"] == "legacy" for c in group),
            exact_cache_and_budgets=all(cache_configuration_matches(c[key], c["gpu_budget_gib"])
                for c in group for key in ("memory_before", "memory_after")),
            byte_conservation=all(traffic_matches(c, receipt["embedding_row_bytes"]) for c in group),
            packed_transfers_reduced=all(candidate["expected_traffic"]["packed_weight_bytes_per_forward"]
                < c["expected_traffic"]["packed_weight_bytes_per_forward"] for c in (before, after)),
            matching_control_traffic=before["work_delta"] == after["work_delta"],
            budgets_respected=all(c[key][tier + "_resident_bytes"] <= c[key][tier + "_budget_bytes"]
                for c in group for key in ("memory_before", "memory_after") for tier in ("host", "gpu", "pinned_host")),
            workspace_respected=all(c["memory_after"]["peak_decode_workspace_estimate"] <= WORKSPACE for c in group),
            asynchronous_transfers_exercised=all(c["transfer_delta"]["asynchronous_transfer_windows"] > 0 for c in group),
            global_workspace_and_reserve=all(c[key]["global_gpu"]["free_bytes"] >= WORKSPACE + GPU_RESERVE
                for c in group for key in ("resources_before_case", "resources_after_case")),
            conservative_provider_headroom=all(c[key]["physical_gpu_memory"]["available_bound_bytes"] >= WORKSPACE + GPU_RESERVE
                for c in group for key in ("memory_before", "memory_after")),
            host_reserve=all(c[key]["host_available_bytes"] >= HOST_RESERVE
                for c in group for key in ("resources_before_case", "resources_after_case")),
            positive_rss_observations=all(c[key]["process_rss_bytes"] > 0
                for c in group for key in ("resources_before_case", "resources_after_case")),
            bounded_allocated_growth=candidate["cuda_allocated_peak_bytes"]
                <= max(before["cuda_allocated_peak_bytes"], after["cuda_allocated_peak_bytes"])
                    + candidate["memory_after"]["gpu_resident_bytes"] - before["memory_after"]["gpu_resident_bytes"] + MIB)
        receipt["gates"].update({language + "_" + key: value for key, value in checks.items()})
        receipt["performance"][language] = native.performance(before, candidate, after)
        receipt["performance"][language]["cause_under_test"] = "additional packed GPU residency; budget increases 6 to 12 GiB"
        receipt["performance"][language]["packed_transfer_reduction_fraction"] = (1 -
            candidate["expected_traffic"]["packed_weight_bytes_per_forward"] /
            before["expected_traffic"]["packed_weight_bytes_per_forward"])


def worker(deadline):
    started = time.perf_counter()
    receipt = dict(schema=SCHEMA, started_utc=datetime.now(timezone.utc).isoformat(), qualified=False,
        correctness_qualified=False, performance_gate_passed=False, eligible_for_enablement=False,
        production_enabled=False, repeatable_speedup_established=False, sessions=[], cases=[], gates={}, performance={},
        plan=[dict(variant=name, gpu_gib=gib) for name, gib in PLAN], runtime_instances_requested=3,
        declared_concurrent_runtime_limit=1, sequential_fresh_runtimes=True, host_transfer_mode="staged_async", kernel_variant="legacy",
        fixed_settings=dict(host_gib=24, pinned_host_gib=12, workspace_mib=256, max_context=2048, prefill_chunk_size=8),
        gpu_budget_change_explicit=True, scheduler_changed=False, model_arithmetic_changed=False,
        cold_means_empty_qin_caches=True, os_file_cache_flushed=False,
        source_counter_is_physical_disk_io=False, resource_samples_are_endpoints_not_peaks=True,
        expected_source_sha256=SOURCE_PINS, reference_receipt_sha256=REFERENCE_PINS,
        speed_gate="candidate request <=95% of both bracket controls in each language",
        why_not_repeat_of_historical_11gib=("Historical 11GiB bound different weight-memory, runtime and CUDA-kernel source, "
            "used max_context512 without explicit staging/prefill options, and compared separate earlier-run controls. "
            "This holds current source/staged_async/legacy/prefill8/context2048 fixed, uses same-session sequential6->12->6 "
            "brackets, and freshly gates physical headroom. No earlier speed result is reused."),
        historical_11gib_source_sha256={
            "qin/weight_memory.py": "9a279e6c52e678074b20c4d113c20ef42373390d62c4ef19a28105df5dd66320",
            "qin/runtime.py": "bd96ceda8a77da78cdbbfcfa7aa29f6b96eda93ddf9607ec6f3e32bc60126faf",
            "qin/gguf_cuda.py": "fcb39c171c1a8926bca937ce38a195880628144ca880a3b07443cb3c36ea2691"},
        full_checkpoint_sha256_recomputed=False, weights_modified=False, ollama_called=False)
    staging._LIVE_RECEIPT = receipt
    checkpoint = monitor = failure = None
    cancel = threading.Event()
    timer = threading.Timer(max(0, deadline - started), cancel.set)
    timer.daemon = True
    timer.start()
    try:
        receipt["source_sha256_before"] = source_hashes()
        if any(receipt["source_sha256_before"].get(k) != v for k, v in SOURCE_PINS.items()):
            raise RuntimeError("frozen runtime or qualification helper changed")
        staging.no_listener()
        english, arabic, identity = native.load_references()
        references = dict(english=english, arabic=arabic)
        latest, latest_identity = native.latest_references()
        known = checked_headroom_reference()
        if latest_identity != identity or known["source_identity"] != identity:
            raise RuntimeError("native reference checkpoint identities disagree")
        receipt["known_headroom_reference"] = known
        receipt["latest_reference_cases"] = latest
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
        checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
        receipt["source_identity_before"] = staging.identity(checkpoint)
        if receipt["source_identity_before"] != identity:
            raise RuntimeError("installed checkpoint changed")
        import torch
        from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        monitor = NvmlDeviceMemory(cuda_device_uuid(torch.cuda.current_device()))
        receipt["initial_resources"] = observe_resources(monitor)
        receipt["pytorch"] = str(torch.__version__)
        allowance = known["noncache_allowance_bytes"]
        observed = 0
        for variant, gpu_gib in PLAN:
            if receipt["sessions"] and not receipt["sessions"][-1]["cleanup_complete"]:
                raise RuntimeError("previous model session was not completely released")
            session = dict(variant=variant, gpu_gib=gpu_gib)
            receipt["sessions"].append(session)
            run_session(session, checkpoint, references, monitor, cancel, deadline,
                        admission_plan(gpu_gib, allowance, observed), receipt)
            if variant == "control_before":
                observed = session["observed_noncache_allowance_bytes"]
        receipt["embedding_row_bytes"] = receipt["sessions"][0]["embedding_row_bytes"]
        qualify_cases(receipt, references)
        receipt["gates"]["all_sessions_closed_between_runs"] = (len(receipt["sessions"]) == 3
            and all(s["runtime_created"] and s["runtime_closed"] and s["cleanup_complete"] for s in receipt["sessions"]))
        receipt["gates"]["identical_embedding_row_width"] = all(s["embedding_row_bytes"] == receipt["embedding_row_bytes"] for s in receipt["sessions"])
        receipt["gates"]["cold_warmups_identical"] = all(native.exact_pair(s["cold_warmup"], receipt["sessions"][0]["cold_warmup"])
            for s in receipt["sessions"])
        receipt["gates"]["fresh_guards_passed"] = all(s["resources_before_initialization"]["global_gpu"]["free_bytes"]
            >= s["admission"]["required_global_free_bytes"] for s in receipt["sessions"])
        receipt["gates"]["warmup_headroom_preserved"] = all(o["global_gpu"]["free_bytes"] >= GPU_RESERVE + WORKSPACE
            and o["host_available_bytes"] >= HOST_RESERVE for s in receipt["sessions"] for o in s["resource_observations"])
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
            if monitor is not None:
                try:
                    receipt["final_resources"] = observe_resources(monitor)
                finally:
                    monitor.close()
            receipt["monitor_closed"] = True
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
                and all(staging.sha256(ROOT / "benchmarks/results" / n) == value for n, value in REFERENCE_PINS.items()))
        except Exception as exc:
            failure = failure or exc
            receipt["preserved"] = False
            receipt["preservation_verification_error"] = str(exc)
        receipt.pop("latest_reference_cases", None)
        receipt["worker_elapsed_seconds"] = time.perf_counter() - started
        receipt["qualified"] = (failure is None and len(receipt["cases"]) == 6 and len(receipt["sessions"]) == 3
            and bool(receipt["gates"]) and all(receipt["gates"].values()) and receipt["preserved"]
            and receipt.get("monitor_closed") is True and receipt["work_deadline_met"])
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
        if (target.name != "worker.json" or not target.parent.name.startswith("qin-cache-budget-")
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
        with tempfile.TemporaryDirectory(prefix="qin-cache-budget-", dir=verification) as directory:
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
