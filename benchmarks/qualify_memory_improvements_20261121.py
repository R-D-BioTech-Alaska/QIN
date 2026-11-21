"""Matched eight-token English/Arabic qualification of QIN memory improvements.

One persistent runtime, legacy packed kernel only, cold warmup excluded.
For each language: original control, combined memory candidate, original
control. No profiler or layer callback runs inside the matched requests.
The existing observable staging harness supplies timing, state hashing,
mode setup, cold-copy progress and partial-receipt helpers.
"""
from __future__ import annotations

import sys

if "--worker-result" in sys.argv:
    print("PHASE memory_comparison_worker_entered", flush=True)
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
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import verify_bounded_host_staging_observable_20261121 as staging
from qualify_streamlined_runtime_20261121 import load_references, REFERENCE_PINS

SCHEMA = "qin.memory_improvements_qualification.v1"
WORK_LIMIT, WORKER_LIMIT, TOTAL_LIMIT = 270, 290, 300
ENGLISH = "The capital of Alaska is"
ARABIC = " \u0627\u0644\u0645\u0637"
SOURCE_PINS = {
    "qin/weight_memory.py": "253449deed9b03d18325ea4ecf0ce1550a1a24734b1676f0e727368486c522a3",
    "qin/runtime.py": "7bf09a766c5485f183dd207046e40bf7b35497ad708a558de06725407f397ebb",
    "qin/gguf_cuda.py": "70590ab8b3a9c2c80b6371cb5dbe8ae4012c46d95e27da7b8649c27004107174",
    "qin/qwen35_text_decoder.py": "c076af19c3a37f22b4b537161707384bdf8d66bc142d27292c8806814dc8b1e7",
    "qin/qwen35_checkpoint.py": "8dba5d8db0ee9e13763776d3b09ba6dfc2fdf18a2d9bbc4b2065b43aafabf4b8",
    "benchmarks/verify_bounded_host_staging_observable_20261121.py": "5e68f9847ddaa79717869bcc062dc2ca778268b35c5f1a5181f25424c262cd48",
    "benchmarks/qualify_streamlined_runtime_20261121.py": "96a8eeddb1fc799a5ebfc99efb7a0a30ec266b0768bb91d4f00bd29e6f0f9136",
}
EXPECTED_CACHE = {"host_resident_bytes": 15821244416, "gpu_resident_bytes": 6442450816,
                  "pinned_host_resident_bytes": 9378793600}
GGUFWeightError = None  # Bound to the existing exception class in the worker.


def original_allocator_lookup(self):
    # Exact pre-snapshot implementation from provider SHA129074cc.
    import torch

    if self.device.type != "cuda":
        return 0
    if self._physical_free_bound is None:
        raise GGUFWeightError("global GPU memory accounting is unavailable")
    free, _ = torch.cuda.mem_get_info(self.device)
    reusable = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
    return min(int(free + max(0, reusable)), self._physical_free_bound)


@contextmanager
def allocator_path(memory, original, switches, label):
    had_instance = "_cuda_available_bytes" in memory.__dict__
    prior = memory.__dict__.get("_cuda_available_bytes")
    previous = memory._cuda_available_bytes
    event = dict(label=label, allocator="original_public_scalars" if original else "single_nested_snapshot",
                 restored=False)
    switches.append(event)
    if original:
        memory._cuda_available_bytes = MethodType(original_allocator_lookup, memory)
    elif had_instance:
        delattr(memory, "_cuda_available_bytes")
    try:
        expected = original_allocator_lookup if original else type(memory)._cuda_available_bytes
        if memory._cuda_available_bytes.__func__ is not expected:
            raise RuntimeError("requested allocator path was not selected")
        yield event["allocator"]
    finally:
        if had_instance:
            memory._cuda_available_bytes = prior
        elif "_cuda_available_bytes" in memory.__dict__:
            delattr(memory, "_cuda_available_bytes")
        event["restored"] = memory._cuda_available_bytes == previous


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
        and all(left["result"][k] == right["result"][k] for k in ("token_ids", "text", "finish_reason"))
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
    global GGUFWeightError
    started = time.perf_counter()
    receipt = dict(schema=SCHEMA, started_utc=datetime.now(timezone.utc).isoformat(), qualified=False,
        cases=[], setups=[], allocator_switches=[], gates={}, performance={},
        repeatable_speedup_established=False, production_enabled=False, runtime_closed=False,
        kernel_variant="legacy", profiler_used=False, source_counter_is_physical_disk_io=False,
        comparison="combined staged_async plus single allocator snapshot versus original blocking/scalar lookups",
        expected_source_sha256=SOURCE_PINS, reference_receipt_sha256=REFERENCE_PINS,
        runtime_instances_requested=1,
        fixed_settings=dict(host_gib=24, gpu_gib=6, pinned_host_gib=12,
                            workspace_mib=256, prefill_chunk_size=8, max_context=2048),
        full_checkpoint_sha256_recomputed=False, weights_modified=False, ollama_called=False)
    staging._LIVE_RECEIPT = receipt
    runtime, checkpoint, failure = None, None, None
    cancel = threading.Event()
    timer = threading.Timer(max(0, deadline - started), cancel.set)
    timer.daemon = True
    timer.start()
    try:
        staging.phase("comparison_preflight_before")
        receipt["source_sha256_before"] = source_hashes()
        if any(receipt["source_sha256_before"].get(k) != v for k, v in SOURCE_PINS.items()):
            raise RuntimeError("combined memory candidate or helper source pin differs")
        staging.no_listener()
        import psutil
        if psutil.virtual_memory().available < 32 << 30:
            raise RuntimeError("less than32GiB available RAM")
        english, arabic, reference_identity = load_references()
        references = {"english": english, "arabic": arabic}
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
        checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
        receipt["source_identity_before"] = staging.identity(checkpoint)
        if receipt["source_identity_before"] != reference_identity:
            raise RuntimeError("installed checkpoint differs from the native references")
        staging.phase("torch_and_native_imports_before")
        import torch
        from qin.runtime import QINRuntime
        from qin.gguf_native import GGUFWeightError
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
            host_transfer_mode="blocking", kernel_variant="legacy")
        memory = runtime.decoder.weight_memory
        receipt["initialization_seconds"] = runtime.initialization_seconds
        receipt["pytorch"] = str(torch.__version__)
        if (memory._fused_backend is None or memory._fused_backend.kernel_variant != "legacy"
                or memory.host_transfer_mode != "blocking" or runtime.tokenizer.encode("The") != [760]):
            raise RuntimeError("required legacy native baseline is unavailable")
        for language, prompt in (("english", ENGLISH), ("arabic", ARABIC)):
            if runtime.tokenizer.encode(prompt) != references[language]["input_token_ids"]:
                raise RuntimeError("native reference input tokens differ: " + language)
        staging.phase("runtime_initialization_after", initialization_seconds=runtime.initialization_seconds)
        with allocator_path(memory, True, receipt["allocator_switches"], "cold_warmup"):
            with staging.cold_source_progress(memory):
                receipt["warmup"] = staging.case(runtime, "cold_warmup", cancel, deadline, prompt="The", count=1)
        staging.phase("cold_warmup_complete_instrumentation_restored")
        if any(memory.stats()[k] != v for k, v in EXPECTED_CACHE.items()):
            raise RuntimeError("cold warmup did not establish the qualified packed cache")
        row_bytes = runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"]
        for language, prompt in (("english", ENGLISH), ("arabic", ARABIC)):
            group = []
            for variant, original, mode in (("control_before", True, "blocking"),
                    ("candidate", False, "staged_async"), ("control_after", True, "blocking")):
                label = language + "_" + variant
                staging.phase("mode_setup_before", label=label, mode=mode)
                with allocator_path(memory, original, receipt["allocator_switches"], label) as lookup:
                    receipt["setups"].append(staging.configure_mode(memory, mode))
                    if memory._fused_backend.kernel_variant != "legacy":
                        raise RuntimeError("legacy backend changed before matched request")
                    staging.phase("mode_setup_after", label=label, mode=mode, allocator=lookup)
                    record = staging.case(runtime, label, cancel, deadline, prompt=prompt, count=8)
                    record.update(language=language, variant=variant, allocator_lookup=lookup,
                                  selected_kernel_variant=memory._fused_backend.kernel_variant)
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
                exact_processed_ids=all(c["processed_ids"] == expected_processed for c in group),
                eight_outputs=all(len(c["result"]["token_ids"]) == 8 for c in group),
                matched_work_and_traffic=all(c["work_delta"] == before["work_delta"] for c in group),
                warm_source_only_embeddings=all(c["work_delta"]["source_fetch_bytes"]
                    == len(expected_processed) * row_bytes for c in group),
                no_prefix_shortcuts=all(c["result"]["metrics"]["reused_prefix_tokens"] == 0 for c in group),
                packed_cache_fixed=all(c["memory_before"][k] == v and c["memory_after"][k] == v
                    for c in group for k, v in EXPECTED_CACHE.items()),
                budgets_respected=all(c["memory_after"][tier + "_resident_bytes"]
                    <= c["memory_after"][tier + "_budget_bytes"] for c in group for tier in ("host", "gpu", "pinned_host")),
                workspace_respected=all(c["memory_after"]["peak_decode_workspace_estimate"]
                    <= c["memory_after"]["workspace_budget_bytes"] for c in group),
                candidate_async_exercised=candidate["transfer_delta"]["asynchronous_transfer_bytes"] > 0,
                controls_blocking=all(c["transfer_delta"]["asynchronous_transfer_bytes"] == 0
                    and c["memory_after"]["packed_staging_resident_bytes"] == 0 for c in (before, after)),
                one_candidate_staging_buffer=candidate["memory_after"]["packed_staging_resident_bytes"] == 64 << 20,
                bounded_candidate_allocated_peak=candidate["cuda_allocated_peak_bytes"]
                    <= max(before["cuda_allocated_peak_bytes"], after["cuda_allocated_peak_bytes"]) + (65 << 20),
                legacy_backend_only=all(c["selected_kernel_variant"] == "legacy" for c in group))
            receipt["gates"].update({language + "_" + key: value for key, value in checks.items()})
            receipt["performance"][language] = performance(before, candidate, after)
            staging.phase("language_comparison_recorded", language=language)
        receipt["gates"]["allocator_methods_restored"] = all(s["restored"] for s in receipt["allocator_switches"])
        receipt["candidate_faster_in_both_languages"] = all(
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
                and all(staging.sha256(ROOT / "benchmarks/results" / name) == value for name, value in REFERENCE_PINS.items()))
        except Exception as exc:
            failure = failure or exc
            receipt["preserved"] = False
            receipt["preservation_verification_error"] = str(exc)
        receipt["worker_elapsed_seconds"] = time.perf_counter() - started
        receipt["qualified"] = (failure is None and len(receipt["cases"]) == 6
            and bool(receipt["gates"]) and all(receipt["gates"].values()) and receipt["preserved"]
            and receipt["runtime_closed"] and receipt["work_deadline_met"])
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
        if (target.name != "worker.json" or not target.parent.name.startswith("qin-memory-comparison-")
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
    receipt = dict(schema=SCHEMA, qualified=False, production_enabled=False,
                   repeatable_speedup_established=False, started_utc=datetime.now(timezone.utc).isoformat())
    supervisor = dict(overall_limit_seconds=TOTAL_LIMIT, work_limit_seconds=WORK_LIMIT,
        worker_hard_limit_seconds=WORKER_LIMIT, service_processes_touched=False,
        worker_started=False, worker_exited=False, worker_killed_after_timeout=False)
    try:
        staging.no_listener()
        verification = ROOT / "runtime/verification"
        verification.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-memory-comparison-", dir=verification) as directory:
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
    final.parent.mkdir(parents=True, exist_ok=True)
    with final.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
    print("RESULT " + str(final), flush=True)
    return 0 if receipt["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
