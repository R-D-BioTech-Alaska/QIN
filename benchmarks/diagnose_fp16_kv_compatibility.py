"""One bounded, benchmark-only attention KV precision compatibility control.

Only K after RoPE and V at cache insertion are rounded FP32->FP16->FP32.
QIN's decoder, learned weights, packed provider and projection arithmetic stay
unchanged. A failed sixth-token gate ends the experiment without full runs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import functools
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GIB = 1 << 30
ARABIC = " \u0627\u0644\u0645\u0637"
ENGLISH = "The capital of Alaska is"
PREFIX = [151644, 30350, 148461, 66459, 172006, 189594]
REFERENCE_WINNER, FP32_WINNER = 154876, 182191
MODEL_ID = "huihui_ai/Qwen3.8-abliterated:27b"
LANGUAGE_SHA = "6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6"
FP32_RECEIPT = "qin_arabic_native_sixth_logits_20261121.json"
FP32_SHA = "2c63c1dd9edd8e26229859bb8e74fccdcc7e58e3fccc6473d718663defe8fda4"
REFERENCE_RECEIPT = "nonspec_reference_20261121.json"
REFERENCE_SHA = "2069476478733d2cd0640d40e3ac694effafe845c5e96a1ca1dd272e82fb6923"
ARTIFACT = "runtime/structured/qin_learned_projection_distillation_20261121_r1.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(path):
    stat = path.stat()
    return dict(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                device=stat.st_dev, inode=stat.st_ino)


def selected_checkpoint():
    from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
    if EXPECTED_BLOB_DIGESTS[0] != LANGUAGE_SHA:
        raise RuntimeError("selected checkpoint digest changed")
    return STAGING_ROOT / ("sha256-" + LANGUAGE_SHA)


def source_snapshot(checkpoint):
    return {
        "qin_source_sha256": {str(p.relative_to(ROOT)): sha256(p)
                              for p in sorted((ROOT / "qin").glob("*.py"))},
        "trained_artifact_sha256": sha256(ROOT / ARTIFACT),
        "checkpoint_identity": identity(checkpoint),
        "comparison_receipt_sha256": {name: sha256(ROOT / "benchmarks" / "results" / name)
                                      for name in (FP32_RECEIPT, REFERENCE_RECEIPT)},
    }


def no_listener():
    import psutil
    try:
        connections = psutil.net_connections(kind="tcp")
    except Exception as exc:
        raise RuntimeError("cannot verify absence of a QIN listener") from exc
    for connection in connections:
        if connection.status == psutil.CONN_LISTEN and connection.laddr:
            port = (connection.laddr.port if hasattr(connection.laddr, "port")
                    else connection.laddr[1])
            if port == 8261:
                raise RuntimeError("port 8261 is occupied; refusing a duplicate runtime")


def load_inputs():
    results = ROOT / "benchmarks" / "results"
    loaded = []
    for filename, expected in ((FP32_RECEIPT, FP32_SHA), (REFERENCE_RECEIPT, REFERENCE_SHA)):
        path = results / filename
        if sha256(path) != expected:
            raise RuntimeError("preserved input receipt identity changed: " + filename)
        loaded.append(json.loads(path.read_text(encoding="utf-8")))
    baseline, reference = loaded
    if baseline["prefix"] != PREFIX or baseline["native_argmax"] != FP32_WINNER:
        raise RuntimeError("preserved FP32 prefix/winner changed")
    for label, prompt in (("arabic", ARABIC), ("english", ENGLISH)):
        saved = reference["references"][label]
        request, response = saved["request"], saved["response"]
        options = request["options"]
        if (request["model"] != MODEL_ID or request["prompt"] != prompt or
                request["raw"] is not True or request["think"] is not False or
                options["temperature"] != 0 or options["num_predict"] != 8 or
                options["draft_num_predict"] != 0 or len(response["logprobs"]) != 8):
            raise RuntimeError("saved qualification contract changed: " + label)
    return baseline, reference


def checked_bytes(row):
    value = row.get("bytes")
    if (not isinstance(value, list) or not value or
            any(type(x) is not int or not 0 <= x <= 255 for x in value)):
        raise ValueError("reference token lacks exact byte identity")
    return bytes(value)


def identify_reference_tokens(tokenizer, reference):
    references = reference["references"]
    sixth = references["arabic"]["response"]["logprobs"][5]["top_logprobs"]
    if len(sixth) != 20:
        raise ValueError("reference sixth-token top-20 is incomplete")
    rows = list(sixth)
    for label in ("arabic", "english"):
        rows.extend(references[label]["response"]["logprobs"])
    wanted = {checked_bytes(row) for row in rows}
    matches = {raw: [] for raw in wanted}
    for token_id in range(tokenizer.vocab_size):
        raw = tokenizer.token_bytes(token_id)
        if raw in matches:
            matches[raw].append(token_id)
    if any(len(ids) != 1 for ids in matches.values()):
        raise RuntimeError("reference bytes do not map uniquely to the installed vocabulary")
    resolved = {raw: ids[0] for raw, ids in matches.items()}
    top20 = [{"rank": rank + 1, "id": resolved[checked_bytes(row)],
              "text": row["token"], "bytes_hex": checked_bytes(row).hex(),
              "logprob": float(row["logprob"])} for rank, row in enumerate(sixth)]
    sequences = {label: [resolved[checked_bytes(row)]
                        for row in references[label]["response"]["logprobs"]]
                 for label in ("arabic", "english")}
    if sequences["arabic"][:5] != PREFIX[1:] or top20[0]["id"] != REFERENCE_WINNER:
        raise RuntimeError("reference prefix or sixth winner identity changed")
    return top20, sequences


@contextmanager
def fp16_kv_rounding(attention, torch):
    original = attention.gqa_attention_step
    counts = {"calls": 0, "k_elements": 0, "v_elements": 0, "restored": False}

    @functools.wraps(original)
    def rounded(q, k, v, gate, cache):
        if k.dtype != torch.float32 or v.dtype != torch.float32:
            raise RuntimeError("KV control requires the existing FP32 insertion path")
        rounded_k = k.to(dtype=torch.float16).to(dtype=torch.float32)
        rounded_v = v.to(dtype=torch.float16).to(dtype=torch.float32)
        counts["calls"] += 1
        counts["k_elements"] += k.numel()
        counts["v_elements"] += v.numel()
        return original(q, rounded_k, rounded_v, gate, cache)

    attention.gqa_attention_step = rounded
    try:
        yield counts
    finally:
        attention.gqa_attention_step = original
        counts["restored"] = attention.gqa_attention_step is original


def errors(values):
    return {"count": len(values),
            "rmse": math.sqrt(math.fsum(value * value for value in values) / len(values)),
            "mae": math.fsum(abs(value) for value in values) / len(values),
            "maximum_absolute_error": max(abs(value) for value in values)}


def compare_candidates(baseline, reference20, candidate20, candidate_values):
    fp32 = {row["id"]: row for row in baseline["native_top20"]}
    reference = {row["id"]: row for row in reference20}
    candidate = {row["id"]: row for row in candidate20}
    if any(len(items) != 20 for items in (fp32, reference, candidate)):
        raise RuntimeError("comparison requires three complete distinct top-20 sets")
    common = sorted(fp32.keys() & reference.keys())
    if len(common) != 18:
        raise RuntimeError("the preserved FP32/reference common set is no longer 18 tokens")
    rows = [{"id": token_id, "reference_logprob": reference[token_id]["logprob"],
             "fp32_logprob": fp32[token_id]["logprob"],
             "fp16_kv_logprob": candidate_values[token_id]["logprob"],
             "fp32_error": fp32[token_id]["logprob"] - reference[token_id]["logprob"],
             "fp16_kv_error": candidate_values[token_id]["logprob"] - reference[token_id]["logprob"]}
            for token_id in common]
    baseline_error = errors([row["fp32_error"] for row in rows])
    candidate_error = errors([row["fp16_kv_error"] for row in rows])
    chosen = candidate20[0]["id"]
    gates = {"sixth_token_matches": chosen == REFERENCE_WINNER,
             "common18_rmse_improves": candidate_error["rmse"] < baseline_error["rmse"]}
    union = sorted(fp32.keys() | reference.keys() | candidate.keys())
    return {
        "fp32_top20": baseline["native_top20"], "reference_top20": reference20,
        "fp16_kv_top20": candidate20, "chosen_id": chosen,
        "common18_ids": common, "common18_rows": rows,
        "fp32_common18_error": baseline_error, "fp16_kv_common18_error": candidate_error,
        "fp16_kv_reference20_error": errors([
            candidate_values[i]["logprob"] - reference[i]["logprob"] for i in reference]),
        "candidate_union": [{"id": i, "fp32": fp32.get(i), "reference": reference.get(i),
                             "fp16_kv": candidate_values[i]} for i in union],
        "candidate_top20_overlap_with_reference": len(candidate.keys() & reference.keys()),
        "candidate_top20_overlap_with_fp32": len(candidate.keys() & fp32.keys()),
        "margins_reference_winner_minus_fp32_winner": {
            "fp32": fp32[REFERENCE_WINNER]["logprob"] - fp32[FP32_WINNER]["logprob"],
            "reference": reference[REFERENCE_WINNER]["logprob"] - reference[FP32_WINNER]["logprob"],
            "fp16_kv": candidate_values[REFERENCE_WINNER]["logprob"] - candidate_values[FP32_WINNER]["logprob"]},
        "error_scope": "Fixed 18-token FP32/reference intersection; no unavailable probabilities inferred",
        "gates": gates, "qualification_allowed": all(gates.values()),
    }


def check_budgets(stats):
    for tier in ("host", "gpu", "pinned_host"):
        if not 0 <= stats[tier + "_resident_bytes"] <= stats[tier + "_budget_bytes"]:
            raise RuntimeError(tier + " budget exceeded")
    if stats["peak_decode_workspace_estimate"] > stats["workspace_budget_bytes"]:
        raise RuntimeError("decode workspace budget exceeded")


def sixth_token(runtime, baseline, reference20, torch, monitor, deadline):
    state = None
    timings, observations = [], []
    before = runtime.decoder.weight_memory.stats()
    for index, token_id in enumerate(PREFIX):
        no_listener()
        if time.perf_counter() >= deadline:
            raise TimeoutError("deadline reached during the six-token diagnostic")
        started = time.perf_counter()
        with torch.inference_mode():
            _, state, logits = runtime.decoder.forward_token(
                token_id, state, include_logits=index == len(PREFIX) - 1)
        torch.cuda.synchronize()
        timings.append({"position": index, "token_id": token_id,
                        "seconds": time.perf_counter() - started})
        observations.append(monitor.read())
        print("KV_STEP " + json.dumps(timings[-1]), flush=True)
    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError("nonfinite sixth-token logits")
    top_ids = torch.topk(logits, 20).indices.cpu().tolist()
    ids = set(top_ids) | {row["id"] for row in reference20} | {
        row["id"] for row in baseline["native_top20"]}
    logprobs = torch.log_softmax(logits.double(), dim=0)
    values = {token_id: {"id": token_id, "text": runtime.tokenizer.decode([token_id]),
                        "bytes_hex": runtime.tokenizer.token_bytes(token_id).hex(),
                        "logit": float(logits[token_id].item()),
                        "logprob": float(logprobs[token_id].item())} for token_id in ids}
    top20 = [{"rank": rank + 1, **values[token_id]} for rank, token_id in enumerate(top_ids)]
    after = runtime.decoder.weight_memory.stats()
    check_budgets(after)
    return {"prefix": list(PREFIX), "timing": timings, "nvml_after_steps": observations,
            "memory_before": before, "memory_after": after,
            "comparison": compare_candidates(baseline, reference20, top20, values)}


def qualify_case(runtime, label, reference, expected_ids, torch, deadline):
    no_listener()
    if time.perf_counter() >= deadline:
        raise TimeoutError("deadline reached before " + label + " qualification")
    runtime.reset_sequence()
    cancel = threading.Event()
    timer = threading.Timer(max(0.01, deadline - time.perf_counter()), cancel.set)
    timer.start()
    started = time.perf_counter()
    try:
        result = runtime.generate(ARABIC if label == "arabic" else ENGLISH,
                                  max_new_tokens=8, temperature=0, cancel=cancel)
        torch.cuda.synchronize()
    finally:
        timer.cancel()
    if result["finish_reason"] == "cancelled" or len(result["token_ids"]) != 8:
        raise RuntimeError(label + " qualification did not complete exactly eight tokens")
    expected = reference["references"][label]["response"]
    expected_bytes = b"".join(checked_bytes(row) for row in expected["logprobs"])
    actual_bytes = runtime.tokenizer.decode_bytes(result["token_ids"])
    stats = runtime.decoder.weight_memory.stats()
    check_budgets(stats)
    return {"label": label, "result": result, "elapsed_seconds": time.perf_counter() - started,
            "expected_ids": expected_ids, "token_ids_match": result["token_ids"] == expected_ids,
            "all_token_bytes_match": actual_bytes == expected_bytes,
            "response_text_matches": result["text"] == expected["response"], "memory": stats}


def runtime_plan(runtime, baseline, reference, reference20, expected_ids,
                 torch, attention, monitor, deadline, receipt):
    with fp16_kv_rounding(attention, torch) as wrapper:
        receipt["rounding_wrapper"] = wrapper
        receipt["sixth_token"] = sixth_token(runtime, baseline, reference20, torch, monitor, deadline)
        receipt["rounding_calls_after_sixth"] = wrapper["calls"]
        if wrapper["calls"] != len(PREFIX) * 16:
            raise RuntimeError("the KV control did not execute all 16 attention insertions per token")
        comparison = receipt["sixth_token"]["comparison"]
        receipt["qualification_allowed"] = comparison["qualification_allowed"]
        receipt["qualification_cases"] = []
        if comparison["qualification_allowed"]:
            for label in ("arabic", "english"):
                receipt["qualification_cases"].append(qualify_case(
                    runtime, label, reference, expected_ids[label], torch, deadline))
        else:
            receipt["qualification_skipped_reason"] = "sixth choice and common18 RMSE gates did not both pass"
    receipt["full_reference_acceptance_passed"] = bool(
        receipt["qualification_allowed"] and len(receipt["qualification_cases"]) == 2 and
        all(case["token_ids_match"] and case["all_token_bytes_match"] and case["response_text_matches"]
            for case in receipt["qualification_cases"]))


def run_experiment(args, checkpoint, baseline, reference, receipt, deadline):
    no_listener()
    import torch
    from qin.runtime import QINRuntime
    from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
    import qin.qwen35_attention as attention
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if checkpoint.name != "sha256-" + LANGUAGE_SHA or checkpoint.stat().st_size != 16_810_714_400:
        raise RuntimeError("selected language checkpoint identity differs")
    runtime = None
    try:
        with NvmlDeviceMemory(cuda_device_uuid(torch.cuda.current_device())) as monitor:
            no_listener()
            initial = monitor.read()
            receipt["nvml_before_runtime"] = initial
            if initial["free_bytes"] < int(7.5 * GIB):
                raise RuntimeError("less than 7.5 GiB global VRAM headroom for the bounded runtime")
            runtime = QINRuntime(checkpoint, device="cuda", host_budget_gib=24,
                                 gpu_budget_gib=6, pinned_host_budget_gib=args.pinned_host_gib,
                                 workspace_mib=256, max_context=2048)
            receipt["runtime_initialization_seconds"] = runtime.initialization_seconds
            if runtime.tokenizer.encode(ARABIC) != [PREFIX[0]]:
                raise RuntimeError("Arabic prompt token identity changed")
            reference20, expected_ids = identify_reference_tokens(runtime.tokenizer, reference)
            for row in baseline["native_top20"]:
                if runtime.tokenizer.decode([row["id"]]) != row["text"]:
                    raise RuntimeError("saved FP32 token label differs from installed vocabulary")
            runtime_plan(runtime, baseline, reference, reference20, expected_ids,
                         torch, attention, monitor, deadline, receipt)
            receipt["nvml_after_runtime_plan"] = monitor.read()
    finally:
        if runtime is not None:
            runtime.close()
            receipt["runtime_closed"] = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New JSON basename under benchmarks/results")
    parser.add_argument("--pinned-host-gib", type=int, choices=(0, 12), default=12)
    parser.add_argument("--max-seconds", type=int, default=600)
    args = parser.parse_args(argv)
    if (Path(args.output).name != args.output or not args.output.endswith(".json") or
            not 120 <= args.max_seconds <= 900):
        parser.error("require a new JSON basename and a 120..900 second deadline")
    output = ROOT / "benchmarks" / "results" / args.output
    if output.exists():
        raise FileExistsError("preserve prior receipt: " + str(output))
    started, checkpoint, failure = time.perf_counter(), None, None
    receipt = {"schema": "qin.fp16_kv_compatibility.v1", "status": "running",
               "started_utc": datetime.now(timezone.utc).isoformat(), "model": MODEL_ID,
               "parameters": vars(args), "benchmark_sha256": sha256(Path(__file__)),
               "preserved_fp32_receipt_sha256": FP32_SHA, "reference_receipt_sha256": REFERENCE_SHA,
               "only_arithmetic_change": "FP32->FP16->FP32 K after RoPE and V at attention cache insertion",
               "reference_cache_type_observed": False,
               "precision_hypothesis": {
                   "llama_commit": "39febd2adb947b70da35e95f9351b3bf58ad170a",
                   "source": "src/llama-context.cpp: default type_k/type_v are F16",
                   "runner_evidence": "placement receipt has no explicit cache-type flags; actual cache type is unobserved"},
               "production_math_modified": False, "ollama_called": False,
               "trained_artifact_attached": False, "full_reference_acceptance_passed": False,
               "declared_checkpoint_sha256": LANGUAGE_SHA, "full_checkpoint_sha256_recomputed": False,
               "budgets": {"host_bytes": 24 * GIB, "gpu_bytes": 6 * GIB,
                           "pinned_host_bytes": args.pinned_host_gib * GIB,
                           "workspace_bytes": 256 << 20}}
    try:
        checkpoint = selected_checkpoint()
        receipt["source_before"] = source_snapshot(checkpoint)
        baseline, reference = load_inputs()
        run_experiment(args, checkpoint, baseline, reference, receipt, started + args.max_seconds)
        receipt["status"] = "complete"
    except Exception as exc:
        failure = exc
        receipt["status"] = "failed"
        receipt["full_reference_acceptance_passed"] = False
        receipt["failure"] = {"type": type(exc).__name__, "message": str(exc),
                              "traceback": traceback.format_exc(limit=8)}
    finally:
        try:
            if checkpoint is not None:
                receipt["source_after"] = source_snapshot(checkpoint)
                receipt["source_and_artifact_unchanged"] = receipt.get("source_before") == receipt["source_after"]
            else:
                receipt["source_and_artifact_unchanged"] = False
        except Exception as exc:
            receipt["source_and_artifact_unchanged"] = False
            receipt["source_after_error"] = str(exc)
        if not receipt["source_and_artifact_unchanged"]:
            receipt["status"] = "failed"
            receipt["full_reference_acceptance_passed"] = False
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        receipt["elapsed_seconds"] = time.perf_counter() - started
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, ensure_ascii=True, allow_nan=False)
            handle.write("\n")
        print("KV_RECEIPT " + str(output), flush=True)
    return 1 if failure is not None or receipt["status"] != "complete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
