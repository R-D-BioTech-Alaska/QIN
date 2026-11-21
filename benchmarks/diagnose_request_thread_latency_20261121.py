"""Isolate first-use request-thread cost with one resident native QIN runtime.

Four identical two-token cases: main, fresh worker, reused worker, main.
Only the controller may synchronize before dispatch. A fresh worker makes
no torch.cuda call before its timed generate; cuCtxGetCurrent only observes.
This diagnostic changes no server policy and is not an HTTP latency test.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ENGLISH = "The capital of Alaska is"
INPUT_IDS = [760, 6511, 314, 26387, 369]
EXPECTED_IDS = [5361, 2770]
REFERENCE_NAME = "qin_prompt_batch_qualification_20261121_r1.json"
REFERENCE_SHA256 = "237ffa131247b1dea29d8a84c819fff663b8823a3dfeca54883debffa1ddc102"
FUSED_SOURCES = {
    "qin/gguf_cuda.py": "e542bec034d72d9394cef21ad851fd8114bfca8aeac9aad38c836b0a615d3c9f",
    "qin/weight_memory.py": "7ee027600775486d0b4ccc80ec14ba31342f3f253635f9b84463e9a75d03cd04",
}
WORK_COUNTERS = ("projections", "projection_batches", "fused_projections", "fused_rows",
                 "fused_batch_windows", "row_requests", "host_to_device_bytes", "source_fetch_bytes")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = list((ROOT / "qin").glob("*.py")) + [Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in sorted(paths)}


def identity(path):
    stat = path.stat()
    return dict(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                device=stat.st_dev, inode=stat.st_ino)


def no_listener():
    import psutil
    if any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == 8261
           for c in psutil.net_connections(kind="tcp")):
        raise RuntimeError("port 8261 is occupied; refusing a duplicate model runtime")


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_hashes(state):
    layers = []
    for layer in state.layers:
        names = ("conv", "memory") if hasattr(layer, "memory") else ("keys", "values")
        layers.append({name: digest(getattr(layer, name)) for name in names})
    return dict(position=state.position, completed_layers=state.completed_layers, layers=layers)


def current_context(backend):
    """Read the calling thread's context without initializing or setting one."""
    context = ctypes.c_void_p()
    backend.driver.check(backend.driver.context(ctypes.byref(context)), "observe current context")
    return context.value


def timed_generate(runtime, prompt, count, cancel):
    import torch
    backend = runtime.decoder.weight_memory._fused_backend
    before_context = current_context(backend)
    # Do not add a CUDA sync/device/stream query above this timestamp.
    started = time.perf_counter()
    result = runtime.generate(prompt, max_new_tokens=count, temperature=0, cancel=cancel)
    torch.cuda.synchronize()
    completed = time.perf_counter()
    # Metadata is deliberately collected only after the measured generation.
    metadata = dict(name=threading.current_thread().name, ident=threading.get_ident(),
        native_id=threading.get_native_id(), intraop_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(), context_before=before_context,
        context_after=current_context(backend),
        cuda_stream_after=int(torch.cuda.current_stream().cuda_stream))
    return dict(result=result, synchronized_generation_seconds=completed-started,
                completed_at=completed, thread=metadata)


def measured_case(runtime, label, executor, monitor, deadline, cancel):
    import torch
    no_listener()
    if time.perf_counter() >= deadline:
        raise TimeoutError("deadline before " + label)
    runtime.reset_sequence()
    torch.cuda.synchronize()  # Controller/main thread only, before worker dispatch.
    before = runtime.decoder.weight_memory.stats()
    global_before = monitor.read()
    print("CASE_START " + label, flush=True)
    invocation_start = time.perf_counter()
    if executor is None:
        record = timed_generate(runtime, ENGLISH, 2, cancel)
    else:
        record = executor.submit(timed_generate, runtime, ENGLISH, 2, cancel).result()
    invocation_end = time.perf_counter()
    record.update(label=label,
        invocation_to_completed_seconds=record.pop("completed_at")-invocation_start,
        invocation_roundtrip_seconds=invocation_end-invocation_start)
    result = record["result"]
    if (result["finish_reason"] != "length" or result["token_ids"] != EXPECTED_IDS
            or runtime._processed_ids != INPUT_IDS + EXPECTED_IDS[:1]
            or runtime._state.position != 6 or len(result["metrics"]["decode_step_seconds"]) != 1
            or result["usage"] != dict(prompt_tokens=5, completion_tokens=2, total_tokens=7)):
        raise RuntimeError("case did not complete the exact five-input/two-output request: " + label)
    after = runtime.decoder.weight_memory.stats()
    record.update(memory_before=before, memory_after=after,
        counter_delta={key: after[key]-before[key] for key in WORK_COUNTERS},
        global_memory_before=global_before, global_memory_after=monitor.read(),
        final_logits_sha256=digest(runtime._logits), final_state=state_hashes(runtime._state),
        processed_token_ids=list(runtime._processed_ids))
    if time.perf_counter() > deadline:
        raise TimeoutError("deadline exceeded after " + label)
    print("CASE_COMPLETE " + json.dumps(dict(label=label,
        seconds=record["synchronized_generation_seconds"],
        prefill_seconds=result["metrics"]["prefill_seconds"],
        decode_step_seconds=result["metrics"]["decode_step_seconds"], ids=result["token_ids"])), flush=True)
    return record


def main():
    import torch
    from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
    from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
    from qin.runtime import QINRuntime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seconds", type=int, default=180)
    args = parser.parse_args()
    if (Path(args.output).name != args.output or not args.output.endswith(".json")
            or not 120 <= args.max_seconds <= 300):
        raise ValueError("require a new JSON basename and a 120..300 second deadline")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve previous receipt: " + str(output))
    reference_path = ROOT / "benchmarks/results" / REFERENCE_NAME
    checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
    start = time.perf_counter()
    deadline = start + args.max_seconds
    cancel = threading.Event()
    timer = threading.Timer(args.max_seconds, cancel.set)
    timer.daemon = True
    runtime, monitor, failure = None, None, None
    receipt = dict(schema="qin.request_thread_latency.v1",
        started_utc=datetime.now(timezone.utc).isoformat(), parameters=vars(args),
        request=dict(prompt=ENGLISH, max_new_tokens=2, temperature=0), input_token_ids=INPUT_IDS,
        reference_receipt_sha256=REFERENCE_SHA256, source_sha256_before=source_hashes(),
        declared_checkpoint_sha256=EXPECTED_BLOB_DIGESTS[0], full_checkpoint_sha256_recomputed=False,
        ollama_called=False, production_policy_changed=False, is_http_latency_measurement=False,
        repeatable_speedup_established=False, source_counter_is_physical_disk_io=False,
        measurement_scope="one order-controlled four-case diagnostic; generation includes final CUDA sync",
        invocation_scope="dispatch through completed generation; roundtrip additionally includes post-timing metadata",
        cases=[], gates={}, diagnostic_valid=False)
    timer.start()
    try:
        no_listener()
        if any(receipt["source_sha256_before"].get(name) != expected for name, expected in FUSED_SOURCES.items()):
            raise RuntimeError("qualified fused provider/kernel source changed")
        if sha256(reference_path) != REFERENCE_SHA256:
            raise RuntimeError("immutable prompt qualification receipt changed")
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        english = next(case for case in reference["cases"] if case["label"] == "batch_english")
        if (reference.get("qualified") is not True or not all(reference["gates"].values())
                or english["result"]["token_ids"][:2] != EXPECTED_IDS
                or english["input_token_ids"] != INPUT_IDS):
            raise RuntimeError("qualified English reference is unavailable")
        receipt["source_identity_before"] = identity(checkpoint)
        if receipt["source_identity_before"] != reference["source_identity_after"]:
            raise RuntimeError("checkpoint identity differs from the qualified reference")
        receipt["pytorch"] = torch.__version__
        receipt["gpu_uuid_before"] = cuda_device_uuid(torch.cuda.current_device())
        monitor = NvmlDeviceMemory(receipt["gpu_uuid_before"])
        receipt["initial_global_memory"] = monitor.read()
        if receipt["initial_global_memory"]["free_bytes"] < int(7.5*(1 << 30)):
            raise RuntimeError("insufficient observed global GPU headroom for the fixed 6 GiB cache")
        no_listener()
        runtime = QINRuntime(checkpoint, device="cuda", host_budget_gib=24, gpu_budget_gib=6,
            pinned_host_budget_gib=12, workspace_mib=256, max_context=2048, prefill_chunk_size=8)
        receipt["initialization_seconds"] = runtime.initialization_seconds
        memory = runtime.decoder.weight_memory
        backend = memory._fused_backend
        if backend is None or not callable(getattr(backend, "matvec_batch", None)):
            raise RuntimeError("native fused batch backend required")
        if runtime.tokenizer.encode(ENGLISH) != INPUT_IDS or runtime.tokenizer.encode("The") != [760]:
            raise RuntimeError("reference tokenization changed")
        receipt["warmup"] = timed_generate(runtime, "The", 1, cancel)
        receipt["warmup"].pop("completed_at")
        if (receipt["warmup"]["result"]["finish_reason"] == "cancelled"
                or len(receipt["warmup"]["result"]["token_ids"]) != 1):
            raise RuntimeError("cold one-token cache warmup did not complete")
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="qin_latency_worker") as worker:
            for label, executor in (("main_before", None), ("fresh_worker_first", worker),
                                    ("reused_worker_second", worker), ("main_after", None)):
                receipt["cases"].append(measured_case(runtime, label, executor, monitor, deadline, cancel))
        receipt["worker_joined"] = True
        cases = receipt["cases"]
        baseline = cases[0]
        row_bytes = runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"]
        receipt["gates"] = dict(
            full_state_and_logits_bit_exact=all(case["final_state"] == baseline["final_state"]
                and case["final_logits_sha256"] == baseline["final_logits_sha256"]
                and case["processed_token_ids"] == baseline["processed_token_ids"] for case in cases),
            output_ids_and_text_exact=all(case["result"]["token_ids"] == EXPECTED_IDS
                and case["result"]["text"] == baseline["result"]["text"] for case in cases),
            exact_matched_work_and_transfers=all(case["counter_delta"] == baseline["counter_delta"] for case in cases),
            batches_executed=all(case["counter_delta"]["fused_batch_windows"] > 0 for case in cases),
            warm_source_only_embeddings=all(case["counter_delta"]["source_fetch_bytes"] == 6*row_bytes for case in cases),
            no_prefix_shortcuts=all(case["result"]["metrics"]["reused_prefix_tokens"] == 0 for case in cases),
            persistent_worker_reused=cases[1]["thread"]["ident"] == cases[2]["thread"]["ident"] != cases[0]["thread"]["ident"],
            main_control_same_thread=cases[0]["thread"]["ident"] == cases[3]["thread"]["ident"],
            expected_context_after=all(case["thread"]["context_after"] == backend.context.value for case in cases),
            budgets_respected=all(case["memory_after"][tier+"_resident_bytes"] <= case["memory_after"][tier+"_budget_bytes"]
                for case in cases for tier in ("host", "gpu", "pinned_host")),
            resident_cache_unchanged=all(case["memory_after"][tier+"_resident_bytes"] == baseline["memory_before"][tier+"_resident_bytes"]
                for case in cases for tier in ("host", "gpu", "pinned_host")),
            workspace_respected=all(case["memory_after"]["peak_decode_workspace_estimate"] <= case["memory_after"]["workspace_budget_bytes"] for case in cases))
        receipt["gpu_uuid_after"] = cuda_device_uuid(torch.cuda.current_device())
        receipt["gates"]["same_physical_gpu"] = receipt["gpu_uuid_before"] == receipt["gpu_uuid_after"]
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        cancel.set()
        timer.cancel()
        try:
            if runtime is not None:
                runtime.close()
                receipt["memory_after_close"] = runtime.decoder.weight_memory.stats()
            receipt["runtime_closed"] = True
        except Exception as exc:
            failure = failure or exc
            receipt["cleanup_error"] = str(exc)
        try:
            if monitor is not None:
                try:
                    receipt["global_memory_after_close"] = monitor.read()
                finally:
                    monitor.close()
        except Exception as exc:
            failure = failure or exc
            receipt["monitor_cleanup_error"] = str(exc)
        try:
            receipt["source_identity_after"] = identity(checkpoint)
            receipt["source_identity_unchanged"] = receipt.get("source_identity_before") == receipt["source_identity_after"]
            receipt["source_sha256_after"] = source_hashes()
            receipt["source_code_unchanged"] = receipt["source_sha256_before"] == receipt["source_sha256_after"]
            receipt["reference_receipt_unchanged"] = sha256(reference_path) == REFERENCE_SHA256
        except OSError as exc:
            failure = failure or exc
            receipt["final_identity_error"] = str(exc)
        receipt["elapsed_seconds"] = time.perf_counter()-start
        receipt["diagnostic_valid"] = (failure is None and len(receipt["cases"]) == 4
            and all(receipt["gates"].values()) and receipt.get("worker_joined", False)
            and receipt.get("source_identity_unchanged", False) and receipt.get("source_code_unchanged", False)
            and receipt.get("reference_receipt_unchanged", False) and receipt["elapsed_seconds"] <= args.max_seconds)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT " + str(output), flush=True)
    if failure:
        raise failure
    return 0 if receipt["diagnostic_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
