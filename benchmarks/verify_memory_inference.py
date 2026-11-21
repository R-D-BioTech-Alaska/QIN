"""Verify actual QIN memory inference against the installed raw reference.

References are generated and unloaded before QIN allocates model memory.
Native execution uses QIN's own tokenizer, decoder and weight-memory tiers.
Receipts contain output/cost evidence, never pretrained weight values.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qin.qwen35_checkpoint import MODEL_ID, STAGING_ROOT, EXPECTED_BLOB_DIGESTS


def progress(event, **fields):
    print(json.dumps({"event": event, **fields}, ensure_ascii=True), flush=True)


def file_identity(path):
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev, "inode": stat.st_ino}


def raw_reference(prompt, tokens):
    from qin.qwen38_reference import _request_json

    options = {"num_predict": tokens, "num_ctx": 512, "temperature": 0,
               "seed": 20261121, "repeat_penalty": 1.0, "repeat_last_n": 0,
               "top_k": 1, "top_p": 1.0, "min_p": 0.0,
               "presence_penalty": 0.0, "frequency_penalty": 0.0,
               "draft_num_predict": 0}
    start = time.perf_counter()
    response = _request_json("/api/generate", {
        "model": MODEL_ID, "prompt": prompt, "stream": False,
        "raw": True, "think": False, "keep_alive": 0, "options": options,
    }, timeout=240)
    if not response.get("done") or not isinstance(response.get("response"), str):
        raise RuntimeError("independent raw reference did not complete")
    if response.get("model") not in (None, MODEL_ID):
        raise RuntimeError("independent reference returned another model")
    return {
        "model": MODEL_ID, "engine": "independent_local_Ollama_reference",
        "raw": True, "prompt": prompt, "options": options, "keep_alive": 0,
        "response": response["response"],
        "response_utf8_hex": response["response"].encode("utf-8").hex(),
        "prompt_eval_count": response.get("prompt_eval_count"),
        "eval_count": response.get("eval_count"),
        "done_reason": response.get("done_reason"),
        "load_duration_ns": response.get("load_duration"),
        "eval_duration_ns": response.get("eval_duration"),
        "elapsed_seconds": time.perf_counter() - start,
    }


def real_codec_and_projection(checkpoint):
    import numpy as np
    import torch
    from qin.gguf_matrix import GGUFMatrixRows
    from qin.gguf_torch import decode_packed
    from qin.qwen35_ffn import Qwen35NativeFFN
    from qin.weight_memory import WeightMemory

    reader = GGUFMatrixRows(checkpoint, architecture="qwen35")
    codecs = []
    for name, expected_type in (("blk.0.ffn_gate.weight", 12), ("output.weight", 14)):
        info = reader.tensor_info(name)
        if info["ggml_type"] != expected_type:
            raise RuntimeError("actual selected codec changed: " + name)
        count = 16
        expected = reader.rows(name, 0, count)
        raw = reader.gguf._read(reader.gguf.data_start + info["offset"], count * info["row_bytes"])
        packed = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).to("cuda")
        actual = decode_packed(packed, expected_type).reshape(expected.shape).cpu().numpy()
        exact = bool(np.array_equal(actual, expected))
        item = {"tensor": name, "ggml_type": expected_type, "rows": count,
                "elements": int(expected.size), "exact_fp32_decode": exact,
                "max_absolute_error": float(np.max(np.abs(actual - expected)))}
        codecs.append(item)
        progress("actual_codec", **item)
        if not exact:
            raise RuntimeError("CUDA packed decoding differs from independent NumPy: " + name)
        del packed, actual, expected, raw

    torch.manual_seed(20261121)
    vector = torch.randn(5120, dtype=torch.float32, device="cuda") * 0.02
    baseline = Qwen35NativeFFN(checkpoint)
    if getattr(baseline, "weight_memory", None) is not None:
        raise RuntimeError("projection baseline unexpectedly uses the memory provider")
    name = "blk.0.ffn_gate.weight"
    torch.cuda.synchronize()
    start = time.perf_counter()
    expected_output = baseline.projection(name, vector, device="cuda")
    torch.cuda.synchronize()
    baseline_seconds = time.perf_counter() - start
    with WeightMemory(reader, device="cuda", host_budget_bytes=1 << 30,
                      gpu_budget_bytes=1 << 30, workspace_bytes=256 << 20) as memory:
        torch.cuda.synchronize()
        start = time.perf_counter()
        first = memory.projection(name, vector)
        torch.cuda.synchronize()
        cold_seconds = time.perf_counter() - start
        cold_stats = memory.stats()
        timings = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            warm = memory.projection(name, vector)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
            torch.testing.assert_close(warm, first, rtol=0, atol=0)
        difference = first - expected_output
        relative = float(difference.norm().item() / max(expected_output.norm().item(), 1e-30))
        warm_stats = memory.stats()
        projection = {
            "tensor": name, "baseline_engine": "original_QIN_Numpy_dequant_row_stream",
            "baseline_seconds": baseline_seconds, "memory_cold_seconds": cold_seconds,
            "memory_warm_seconds": timings,
            "relative_l2_error": relative, "max_absolute_error": float(difference.abs().max().item()),
            "relative_error_limit": 1e-5, "numerical_pass": relative <= 1e-5,
            "cold_memory": cold_stats, "warm_memory": warm_stats,
            "warm_source_fetch_bytes": warm_stats["source_fetch_bytes"] - cold_stats["source_fetch_bytes"],
            "warm_host_to_device_bytes": warm_stats["host_to_device_bytes"] - cold_stats["host_to_device_bytes"],
        }
        if (not projection["numerical_pass"] or projection["warm_source_fetch_bytes"] != 0
                or projection["warm_host_to_device_bytes"] != 0):
            raise RuntimeError("real projection failed fidelity or resident-reuse verification")
        progress("actual_projection", baseline_seconds=baseline_seconds,
                 memory_cold_seconds=cold_seconds, memory_warm_seconds=timings,
                 relative_l2_error=relative)
    del first, warm, difference, vector, expected_output, baseline, reader
    gc.collect()
    torch.cuda.empty_cache()
    return {"actual_codec_samples": codecs, "actual_projection": projection}


def native_case(runtime, label, prompt, tokens, reference):
    import torch

    runtime.reset_sequence()
    before = runtime.decoder.weight_memory.stats()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    last_report = [start]
    forward = runtime.decoder.forward_token

    def observed_forward(token_id, *args, **kwargs):
        original_callback = kwargs.get("on_block")

        def observe(layer, hidden, kind):
            if original_callback is not None:
                original_callback(layer, hidden, kind)
            now = time.perf_counter()
            if now - last_report[0] >= 25:
                progress("native_layer_progress", case=label, input_token_id=token_id,
                         layer=layer, layer_kind=kind, elapsed_seconds=now - start)
                last_report[0] = now

        kwargs["on_block"] = observe
        return forward(token_id, *args, **kwargs)

    runtime.decoder.forward_token = observed_forward
    result = None
    logit_trace = []
    try:
        for event in runtime.stream(prompt, max_new_tokens=tokens, temperature=0):
            if event["type"] == "token":
                if event["token_id"] is not None:
                    values, indices = torch.topk(runtime._logits, 20)
                    normalizer = torch.logsumexp(runtime._logits, dim=0)
                    logit_trace.append({
                        "position": len(logit_trace) + 1,
                        "selected_token_id": event["token_id"],
                        "top20": [{"token_id": int(token), "logit": float(value),
                                   "logprob": float(value - normalizer),
                                   "text": runtime.tokenizer.decode([int(token)])}
                                  for value, token in zip(values, indices)],
                    })
                progress("native_token", case=label, token_id=event["token_id"],
                         text=event["text"], elapsed_seconds=time.perf_counter() - start)
                last_report[0] = time.perf_counter()
            elif event["type"] == "done":
                result = event
    finally:
        runtime.decoder.forward_token = forward
    if result is None:
        raise RuntimeError("resident native stream did not finish")
    after = runtime.decoder.weight_memory.stats()
    output_ids = [token for token in result["token_ids"] if token not in runtime.stop_ids]
    raw = runtime.tokenizer.decode_bytes(output_ids)
    try:
        raw.decode("utf-8", "strict")
        complete_utf8 = True
    except UnicodeDecodeError:
        complete_utf8 = False
    reference_bytes = reference["response"].encode("utf-8") if reference is not None else None
    input_ids = runtime.tokenizer.encode(prompt)
    comparable_input = (reference is not None and reference["prompt_eval_count"] == len(input_ids))
    byte_match = bool(complete_utf8 and raw == reference_bytes) if reference is not None else None
    stats = {
        "label": label, "prompt": prompt, "input_token_ids": input_ids,
        "result": result, "logit_trace": logit_trace,
        "output_utf8_hex": raw.hex(), "complete_output_utf8": complete_utf8,
        "reference_prompt_count_matches": comparable_input if reference is not None else None,
        "reference_output_exact_bytes_match": byte_match,
        "runtime_text_matches_token_bytes": result["text"].encode("utf-8") == raw,
        "source_fetch_bytes_delta": after["source_fetch_bytes"] - before["source_fetch_bytes"],
        "host_to_device_bytes_delta": after["host_to_device_bytes"] - before["host_to_device_bytes"],
        "memory_before": before, "memory_after": after,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    progress("native_case_complete", case=label, text=result["text"],
             token_ids=result["token_ids"], elapsed_seconds=result["metrics"]["elapsed_seconds"],
             exact_reference_bytes_match=byte_match,
             source_fetch_bytes_delta=stats["source_fetch_bytes_delta"])
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New JSON basename under benchmarks/results")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--skip-reference", action="store_true", help="Diagnostic only; cannot establish reference acceptance")
    parser.add_argument("--skip-english", action="store_true", help="Diagnostic shorter run")
    args = parser.parse_args(argv)
    if (not args.output.endswith(".json") or Path(args.output).name != args.output
            or "/" in args.output or "\\" in args.output):
        parser.error("--output must be a JSON basename")
    if not 2 <= args.tokens <= 32:
        parser.error("--tokens must be between 2 and 32")
    output = Path(__file__).resolve().parent / "results" / args.output
    if output.exists():
        raise FileExistsError("receipt already exists; refusing work before model access: " + str(output))
    checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
    receipt = {"schema": "qin.memory_inference_verification.v1", "model": MODEL_ID,
               "expected_staged_language_sha256": EXPECTED_BLOB_DIGESTS[0],
               "full_sha256_recomputed_this_run": False, "max_new_tokens": args.tokens,
               "reference_skipped": args.skip_reference, "native_cases": [], "references": {},
               "acceptance_passed": False, "weights_modified_by_test": False,
               "full_logit_parity_claimed": False, "subbit_language_capacity_claimed": False}
    runtime = None
    failure = None
    start = time.perf_counter()
    try:
        import torch
        from qin.qwen38_reference import identify
        from qin.runtime import QINRuntime

        if not torch.cuda.is_available():
            raise RuntimeError("verification requires the owner's CUDA workstation")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        receipt["source_identity_before"] = file_identity(checkpoint)
        prompts = {"arabic": " \u0627\u0644\u0645\u0637"}
        if not args.skip_english:
            prompts["english"] = "The capital of Alaska is"
        if not args.skip_reference:
            identity, _ = identify()
            receipt["reference_identity"] = asdict(identity)
            for key, prompt in prompts.items():
                progress("reference_start", case=key, prompt=prompt)
                receipt["references"][key] = raw_reference(prompt, args.tokens)
                progress("reference_complete", case=key,
                         response=receipt["references"][key]["response"],
                         prompt_eval_count=receipt["references"][key]["prompt_eval_count"],
                         eval_count=receipt["references"][key]["eval_count"])
        receipt.update(real_codec_and_projection(checkpoint))
        progress("resident_runtime_start", host_budget_gib=24, gpu_budget_gib=6, workspace_mib=256)
        runtime = QINRuntime(checkpoint, device="cuda", host_budget_gib=24,
                             gpu_budget_gib=6, workspace_mib=256, max_context=512)
        if runtime.tokenizer.encode(prompts["arabic"]) != [151644]:
            raise RuntimeError("actual raw Arabic prompt does not encode to the established token")
        for label, key in (("arabic_cold", "arabic"), ("arabic_warm", "arabic")):
            receipt["native_cases"].append(native_case(
                runtime, label, prompts[key], args.tokens, receipt["references"].get(key)))
        if "english" in prompts:
            receipt["native_cases"].append(native_case(
                runtime, "english_warm", prompts["english"], args.tokens,
                receipt["references"].get("english")))
        cold, warm = receipt["native_cases"][:2]
        embedding_bytes = runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"]
        processed_warm_tokens = runtime.status()["cached_sequence_tokens"] if len(receipt["native_cases"]) == 2 else (
            warm["result"]["usage"]["prompt_tokens"] + len(warm["result"]["metrics"]["decode_step_seconds"]))
        gates = {
            "cold_warm_token_ids_identical": cold["result"]["token_ids"] == warm["result"]["token_ids"],
            "established_first_token_30350": cold["result"]["token_ids"][0] == 30350,
            "native_outputs_have_complete_utf8": all(case["complete_output_utf8"] for case in receipt["native_cases"]),
            "runtime_text_equals_token_bytes": all(case["runtime_text_matches_token_bytes"] for case in receipt["native_cases"]),
            "warm_fetches_only_sparse_embeddings": warm["source_fetch_bytes_delta"] <= processed_warm_tokens * embedding_bytes,
            "host_budgets_respected": all(case["memory_after"]["host_resident_bytes"] <= case["memory_after"]["host_budget_bytes"] for case in receipt["native_cases"]),
            "gpu_budgets_respected": all(case["memory_after"]["gpu_resident_bytes"] <= case["memory_after"]["gpu_budget_bytes"] for case in receipt["native_cases"]),
        }
        receipt["native_gates"] = gates
        receipt["reference_gates"] = {
            "all_prompt_counts_match": all(case["reference_prompt_count_matches"] for case in receipt["native_cases"]) if not args.skip_reference else None,
            "all_outputs_match_exact_bytes": all(case["reference_output_exact_bytes_match"] for case in receipt["native_cases"]) if not args.skip_reference else None,
        }
        receipt["final_runtime_status"] = runtime.status()
        receipt["source_identity_after"] = file_identity(checkpoint)
        receipt["source_identity_unchanged"] = receipt["source_identity_before"] == receipt["source_identity_after"]
        receipt["acceptance_passed"] = bool(all(gates.values()) and receipt["source_identity_unchanged"]
                                             and not args.skip_reference and all(receipt["reference_gates"].values()))
        receipt["native_diagnostics_passed"] = bool(all(gates.values()) and receipt["source_identity_unchanged"])
    except Exception as exc:
        failure = exc
        receipt["failure"] = {"type": type(exc).__name__, "message": str(exc),
                              "traceback": traceback.format_exc(limit=8)}
        progress("verification_failure", error=type(exc).__name__, message=str(exc))
    finally:
        if runtime is not None:
            runtime.close()
        receipt["elapsed_seconds"] = time.perf_counter() - start
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, ensure_ascii=True, indent=2)
            handle.write("\n")
        progress("verification_receipt", path=str(output), acceptance_passed=receipt["acceptance_passed"],
                 elapsed_seconds=receipt["elapsed_seconds"])
    if failure is not None:
        raise failure
    return 0 if receipt["acceptance_passed"] or (args.skip_reference and receipt.get("native_diagnostics_passed")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
