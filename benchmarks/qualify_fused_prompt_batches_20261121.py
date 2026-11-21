"""Compare fused batch launches with QIN's qualified eight-token row loop.

Four cases only: cold one-token warmup, current row-loop chat, fused chat,
and fused English. Model bytes, prompt chunk size and memory budgets stay
fixed. A single measured timing pair does not establish repeatable speedup.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compare_memory_runtime_20261121 import capacity, identity, no_listener
from qualify_prompt_batching_20261121 import exact_pair, run_case
from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
from qin.runtime import QINRuntime

PREVIOUS_NAME = "qin_prompt_batch_qualification_20261121_r1.json"
PREVIOUS_SHA256 = "237ffa131247b1dea29d8a84c819fff663b8823a3dfeca54883debffa1ddc102"
_MISSING = object()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = list((ROOT / "qin").glob("*.py")) + [Path(__file__).resolve(),
        ROOT / "benchmarks/qualify_prompt_batching_20261121.py",
        ROOT / "benchmarks/compare_memory_runtime_20261121.py"]
    return {str(path.relative_to(ROOT)): sha256(path) for path in sorted(paths)}


@contextmanager
def row_loop_only(backend, evidence):
    """Temporarily hide only this cached instance's optional batch method."""
    if not callable(getattr(backend, "matvec_batch", None)):
        raise RuntimeError("fused matvec_batch backend is required; no fallback qualification")
    original = vars(backend).get("matvec_batch", _MISSING)
    evidence.update(instance_override_existed=original is not _MISSING, restored=False)
    backend.matvec_batch = None
    try:
        yield
    finally:
        if original is _MISSING:
            del backend.matvec_batch
        else:
            backend.matvec_batch = original
        evidence["restored"] = (vars(backend).get("matvec_batch", _MISSING) is original
                                and callable(getattr(backend, "matvec_batch", None)))
        if not evidence["restored"]:
            raise RuntimeError("failed to restore the exact batch-backend instance state")


def exact_case(reference, actual):
    return (reference["request"] == actual["request"]
            and reference["input_token_ids"] == actual["input_token_ids"]
            and reference["result"]["usage"] == actual["result"]["usage"]
            and exact_pair(reference, actual))


def counter_delta(case, key):
    return case["memory_after"][key] - case["memory_before"][key]


def measured_case(runtime, label, request, monitor, deadline, receipt):
    no_listener()
    if time.perf_counter() >= deadline:
        raise TimeoutError("deadline before " + label)
    attempt = dict(label=label, started_utc=datetime.now(timezone.utc).isoformat(), status="running")
    receipt["case_attempts"].append(attempt)
    try:
        observed_before = monitor.read()
        record = run_case(runtime, label, 8, deepcopy(request), monitor, deadline)
        record["global_memory_before_case"] = observed_before
        receipt["cases"].append(record)
        record["global_memory_after_case"] = monitor.read()
        attempt["status"] = "completed"
        if time.perf_counter() > deadline:
            raise TimeoutError("deadline exceeded after " + label)
        return record
    except Exception as exc:
        attempt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        try:
            attempt["memory_after_failure"] = runtime.decoder.weight_memory.stats()
        except Exception as counter_error:
            attempt["memory_after_failure_error"] = str(counter_error)
        raise


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seconds", type=int, default=300)
    args = parser.parse_args()
    if (Path(args.output).name != args.output or not args.output.endswith(".json")
            or not 120 <= args.max_seconds <= 600):
        raise ValueError("require a new JSON basename and a 120..600 second deadline")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve previous receipt: " + str(output))
    previous_path = ROOT / "benchmarks/results" / PREVIOUS_NAME
    checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
    started = time.perf_counter()
    deadline = started + args.max_seconds
    runtime, failure = None, None
    receipt = dict(schema="qin.fused_prompt_batch_qualification.v1",
        started_utc=datetime.now(timezone.utc).isoformat(), parameters=vars(args),
        baseline="qualified chunk-8 provider with per-row packed CUDA matvec launches",
        candidate="same chunk-8 provider with fused batch-window CUDA launches",
        case_attempts=[], cases=[], qualified=False, correctness_qualified=False,
        baseline_method_switch={}, previous_receipt_sha256=PREVIOUS_SHA256,
        declared_checkpoint_sha256=EXPECTED_BLOB_DIGESTS[0], full_checkpoint_sha256_recomputed=False,
        cold_means_empty_qin_caches=True, os_file_cache_flushed=False,
        source_counter_is_physical_disk_io=False, ollama_called=False,
        learned_training_performed=False, learned_replacement_admitted=False,
        arabic_reference_parity_established=False, repeatable_speedup_established=False)
    try:
        if sha256(previous_path) != PREVIOUS_SHA256:
            raise RuntimeError("qualified prompt-batching receipt changed")
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        if (previous.get("schema") != "qin.prompt_batch_qualification.v1"
                or previous.get("qualified") is not True or not all(previous["gates"].values())):
            raise RuntimeError("previous eight-token prompt path is not qualified")
        prior = {case["label"]: case for case in previous["cases"]}
        for label in ("batch_chat", "batch_english"):
            if prior[label]["prefill_chunk_size"] != 8:
                raise RuntimeError("historical comparison is not the eight-token path")
        receipt["source_sha256_before"] = source_hashes()
        receipt["source_identity_before"] = identity(checkpoint)
        if receipt["source_identity_before"] != previous["source_identity_after"]:
            raise RuntimeError("checkpoint identity differs from the qualified receipt")
        with NvmlDeviceMemory(cuda_device_uuid(torch.cuda.current_device())) as monitor:
            receipt["initial_global_memory"] = capacity(monitor, int(7.5*(1 << 30)))
            runtime = QINRuntime(checkpoint, device="cuda", host_budget_gib=24,
                gpu_budget_gib=6, pinned_host_budget_gib=12, workspace_mib=256,
                max_context=512, prefill_chunk_size=8)
            receipt["initialization_seconds"] = runtime.initialization_seconds
            memory = runtime.decoder.weight_memory
            backend = memory._fused_backend
            if backend is None or not callable(getattr(backend, "matvec_batch", None)):
                raise RuntimeError("native fused batch backend unavailable; refusing fallback claim")
            if "fused_batch_windows" not in memory.stats():
                raise RuntimeError("actual fused batch-window execution counter is missing")
            cold = measured_case(runtime, "cold_one", prior["serial_cold_one"]["request"],
                                 monitor, deadline, receipt)
            if not exact_case(prior["serial_cold_one"], cold):
                raise RuntimeError("cold native result differs from qualified full-state reference")
            with row_loop_only(backend, receipt["baseline_method_switch"]):
                baseline = measured_case(runtime, "row_loop_chat", prior["batch_chat"]["request"],
                                         monitor, deadline, receipt)
            if not exact_case(prior["batch_chat"], baseline):
                raise RuntimeError("current row-loop chat differs from qualified full-state reference")
            fused = measured_case(runtime, "fused_chat", prior["batch_chat"]["request"],
                                  monitor, deadline, receipt)
            if not exact_case(baseline, fused):
                raise RuntimeError("fused chat changed prompt, output, final logits, or full causal state")
            english = measured_case(runtime, "fused_english", prior["batch_english"]["request"],
                                    monitor, deadline, receipt)
            cases = receipt["cases"]
            warm = (baseline, fused, english)
            row_bytes = runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"]
            gates = dict(
                cold_reference_bit_exact=exact_case(prior["serial_cold_one"], cold),
                row_loop_reference_bit_exact=exact_case(prior["batch_chat"], baseline),
                fused_chat_pair_bit_exact=exact_case(baseline, fused),
                fused_chat_reference_bit_exact=exact_case(prior["batch_chat"], fused),
                fused_english_reference_bit_exact=exact_case(prior["batch_english"], english),
                baseline_method_restored=receipt["baseline_method_switch"]["restored"],
                baseline_batch_launches_zero=counter_delta(baseline, "fused_batch_windows") == 0,
                baseline_prompt_batches_executed=counter_delta(baseline, "projection_batches") > 0,
                fused_batch_launches_executed=all(counter_delta(case, "fused_batch_windows")
                    >= counter_delta(case, "projection_batches") > 0 for case in (fused, english)),
                every_projection_uses_native_fused_backend=all(counter_delta(case, "fused_projections")
                    == counter_delta(case, "projections") > 0 for case in cases),
                matched_logical_work=all(counter_delta(baseline, key) == counter_delta(fused, key)
                    for key in ("projections", "projection_batches", "fused_projections", "fused_rows", "row_requests")),
                matched_h2d_bytes=baseline["host_to_device_bytes_delta"] == fused["host_to_device_bytes_delta"] > 0,
                budgets_respected=all(case["memory_after"][tier+"_resident_bytes"]
                    <= case["memory_after"][tier+"_budget_bytes"]
                    for case in cases for tier in ("host", "gpu", "pinned_host")),
                workspace_respected=all(case["memory_after"]["peak_decode_workspace_estimate"]
                    <= case["memory_after"]["workspace_budget_bytes"] for case in cases),
                observations_valid=all(not case["observed_memory"]["errors"]
                    and case["observed_memory"]["global_used_max_bytes"] > 0
                    and case["observed_memory"]["process_rss_max_bytes"] > 0 for case in cases),
                warm_source_only_embeddings=all(case["source_fetch_bytes_delta"]
                    == len(case["processed_token_ids"])*row_bytes for case in warm),
                no_prefix_shortcuts=all(case["result"]["metrics"]["reused_prefix_tokens"] == 0 for case in cases))
            prefill_ratio = baseline["result"]["metrics"]["prefill_seconds"] / fused["result"]["metrics"]["prefill_seconds"]
            total_ratio = baseline["synchronized_wall_seconds"] / fused["synchronized_wall_seconds"]
            receipt.update(gates=gates, correctness_qualified=all(gates.values()),
                performance=dict(chat_prefill_speedup=prefill_ratio, chat_total_speedup=total_ratio,
                    faster_prefill_in_this_pair=prefill_ratio > 1., matched_pairs=1,
                    timing_scope="single warm matched pair; no repeated-run confidence estimate"),
                qualified=all(gates.values()) and prefill_ratio > 1.)
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc),
                                  traceback=traceback.format_exc(limit=8))
    finally:
        try:
            if runtime is not None:
                runtime.close()
            receipt["runtime_closed"] = True
        except Exception as exc:
            failure = failure or exc
            receipt["cleanup_error"] = str(exc)
        try:
            receipt["source_identity_after"] = identity(checkpoint)
            receipt["source_identity_unchanged"] = (receipt.get("source_identity_before")
                                                      == receipt["source_identity_after"])
            receipt["source_sha256_after"] = source_hashes()
            receipt["source_code_unchanged"] = receipt.get("source_sha256_before") == receipt["source_sha256_after"]
            receipt["previous_receipt_unchanged"] = sha256(previous_path) == PREVIOUS_SHA256
        except OSError as exc:
            receipt["identity_verification_error"] = str(exc)
            receipt["source_identity_unchanged"] = False
        receipt["elapsed_seconds"] = time.perf_counter() - started
        final_ok = (failure is None and receipt.get("source_identity_unchanged", False)
                    and receipt.get("source_code_unchanged", False)
                    and receipt.get("previous_receipt_unchanged", False)
                    and receipt["elapsed_seconds"] <= args.max_seconds)
        receipt["correctness_qualified"] &= final_ok
        receipt["qualified"] &= final_ok
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT " + str(output), flush=True)
    if failure:
        raise failure
    return 0 if receipt["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
