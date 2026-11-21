"""Qualify one fresh 11 GiB QIN cache against the completed 6 GiB receipt.

No baseline, learned-shadow run, reference-engine call, or model/source write.
Run from QIN/benchmarks; the existing comparison helpers retain their SHA gate.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_SHA = "94394edecb897d299ce1184f084c250d1fe4e735c2135845e147cb46d03015d7"
ENGLISH_RECEIPT_SHA = "df53f40f511d84211701fd2136e4c13f544979ef044c5220de4d59389721b63a"
HELPER_SHA = "2b8f077f735fd0f85820d4c8507effac415b342b0b5f11b847bebc2588e5c362"
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def sources(): return {"qin/"+p.name: digest(p) for p in (ROOT/"qin").glob("*.py")}
def checked_json(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError("receipt SHA mismatch: "+str(path))
    return json.loads(data)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seconds", type=int, default=300)
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith(".json") or not 60 <= args.max_seconds <= 300:
        raise ValueError("require new JSON basename and 60..300 second cap")
    output = ROOT/"benchmarks/results"/args.output
    if output.exists(): raise FileExistsError("preserve prior receipt: "+str(output))
    started, runtime, monitor, bench, checkpoint, failure = time.perf_counter(), None, None, None, None, None
    receipt = dict(schema="qin.memory_cache_11gib.v1", started_utc=datetime.now(timezone.utc).isoformat(),
        parameters=dict(host_gib=24, gpu_gib=11, pinned_host_gib=12, workspace_mib=256, max_context=512, max_seconds=args.max_seconds),
        cases=[], qualified=False, ollama_called=False, learned_shadow_repeated=False,
        cold_means_empty_qin_caches=True, os_file_cache_flushed=False, source_counter_is_physical_disk_io=False,
        reference_receipt_sha256=REFERENCE_SHA, english_receipt_sha256=ENGLISH_RECEIPT_SHA,
        benchmark_sha256=digest(Path(__file__)), helper_sha256=HELPER_SHA)
    try:
        previous = checked_json(ROOT/"benchmarks/results/qin_matched_memory_runtime_20261121_r1.json", REFERENCE_SHA)
        original = checked_json(ROOT/"benchmarks/results/qwen38_memory_inference_verified_20261120.json", ENGLISH_RECEIPT_SHA)
        expected = {k.replace("\\", "/"): v for k, v in previous["source_sha256"].items()}
        receipt["source_sha256_before"] = sources()
        if not previous["regression_passed"] or receipt["source_sha256_before"] != expected:
            raise RuntimeError("completed regression/source identity gate failed before allocation")
        if digest(ROOT/"benchmarks/compare_memory_runtime_20261121.py") != HELPER_SHA:
            raise RuntimeError("comparison helper changed")
        import compare_memory_runtime_20261121 as bench
        checkpoint = bench.STAGING_ROOT/("sha256-"+bench.EXPECTED_BLOB_DIGESTS[0])
        receipt["source_identity_before"] = bench.identity(checkpoint)
        if receipt["source_identity_before"] != previous["source_identity_after"]:
            raise RuntimeError("checkpoint identity changed since verified comparison")
        receipt["declared_checkpoint_sha256"] = bench.EXPECTED_BLOB_DIGESTS[0]
        receipt["full_checkpoint_sha256_recomputed"] = False
        bench.no_listener()
        monitor = bench.NvmlDeviceMemory(bench.cuda_device_uuid(0))
        receipt["initial_global_memory"] = bench.capacity(monitor, 25*bench.GIB//2)
        runtime = bench.QINRuntime(checkpoint, device="cuda", host_budget_gib=24, gpu_budget_gib=11,
            pinned_host_budget_gib=12, workspace_mib=256, max_context=512)
        receipt["initialization_seconds"] = runtime.initialization_seconds
        if runtime.tokenizer.encode(bench.ARABIC) != [151644]: raise RuntimeError("Arabic raw token identity changed")
        prior = {c["label"]: c for c in previous["cases"]}
        plan = (("arabic_cold_one", bench.ARABIC, 1, "baseline_cold_one"),
                ("arabic_warm", bench.ARABIC, 8, "candidate_arabic_warm"),
                ("english_warm", bench.ENGLISH, 8, "candidate_english_warm"))
        # Cancel at a token boundary, leaving ten seconds for ordinary cleanup.
        for label, prompt, tokens, reference in plan:
            item = bench.case(runtime, label, prompt, tokens, monitor, started+args.max_seconds-10)
            item["reference_case"] = reference
            item["ids_match"] = item["result"]["token_ids"] == prior[reference]["result"]["token_ids"]
            item["final_logits_bit_exact"] = item["final_logits_sha256"] == prior[reference]["final_logits_sha256"]
            receipt["cases"].append(item)
            if not item["ids_match"] or not item["final_logits_bit_exact"]: raise RuntimeError("numerical regression: "+label)
        cold, arabic, english = receipt["cases"]
        row_bytes = runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"]
        memory = [c["memory_after"] for c in receipt["cases"]]
        gates = dict(ids_and_logits_preserved=all(c["ids_match"] and c["final_logits_bit_exact"] for c in receipt["cases"]),
            configured_budgets=all(m["host_budget_bytes"] == 24*bench.GIB and m["gpu_budget_bytes"] == 11*bench.GIB and m["pinned_host_budget_bytes"] == 12*bench.GIB and m["workspace_budget_bytes"] == 256*(1<<20) for m in memory),
            budgets_respected=all(0 <= m[t+"_resident_bytes"] <= m[t+"_budget_bytes"] for m in memory for t in ("host", "gpu", "pinned_host")),
            workspace_respected=all(m["peak_decode_workspace_estimate"] <= m["workspace_budget_bytes"] for m in memory),
            larger_gpu_cache_used=all(m["gpu_resident_bytes"] > 6*bench.GIB for m in memory),
            pinned_cache_used=all(m["pinned_host_resident_bytes"] > 0 and m["pinned_host_allocation_failures"] == 0 for m in memory),
            native_without_prefix_shortcut=all(c["result"]["metrics"]["native_qin"] and not c["result"]["metrics"]["ollama_inference_used"] and c["result"]["metrics"]["reused_prefix_tokens"] == 0 for c in receipt["cases"]),
            global_observations_valid=all(not c["observed_memory_peaks"]["errors"] for c in receipt["cases"]),
            english_reference_match=english["result"]["text"].encode().hex() == original["references"]["english"]["response_utf8_hex"],
            warm_source_only_embeddings=all(0 <= c["source_fetch_bytes_delta"] <= (len(c["input_token_ids"])+7)*row_bytes for c in (arabic, english)),
            warm_h2d_reduced=all(c["host_to_device_bytes_delta"] < prior[c["reference_case"]]["host_to_device_bytes_delta"] for c in (arabic, english)))
        receipt.update(gates=gates, qualified=all(gates.values()),
            arabic_reference_match=arabic["result"]["text"].encode().hex() == original["references"]["arabic"]["response_utf8_hex"],
            historical_warm_speedups={c["label"]: prior[c["reference_case"]]["synchronized_wall_seconds"]/c["synchronized_wall_seconds"] for c in (arabic, english)},
            comparison_is_same_source_separate_run=True, final_global_memory=monitor.read())
        receipt["full_reference_acceptance_passed"] = bool(receipt["arabic_reference_match"] and gates["english_reference_match"])
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        try:
            if runtime is not None:
                runtime.close()
                receipt["closed_memory"] = runtime.decoder.weight_memory.stats()
                runtime = None; gc.collect(); bench.torch.cuda.empty_cache()
            if monitor is not None: receipt["global_memory_after_cleanup"] = monitor.read()
            receipt["cleanup_complete"] = True
        except Exception as exc:
            receipt["cleanup_error"] = str(exc); failure = failure or exc
        finally:
            if monitor is not None:
                try: monitor.close()
                except Exception as exc: receipt["monitor_close_error"] = str(exc); failure = failure or exc
        try:
            receipt["source_sha256_after"] = sources()
            receipt["source_unchanged"] = receipt.get("source_sha256_before") == receipt["source_sha256_after"]
            if checkpoint is not None:
                receipt["source_identity_after"] = bench.identity(checkpoint)
                receipt["source_unchanged"] &= receipt["source_identity_before"] == receipt["source_identity_after"]
        except Exception as exc:
            receipt["source_check_error"] = str(exc); receipt["source_unchanged"] = False; failure = failure or exc
        receipt["elapsed_seconds"] = time.perf_counter()-started
        receipt["qualified"] &= receipt.get("cleanup_complete", False) and receipt["source_unchanged"] and receipt["elapsed_seconds"] <= args.max_seconds and failure is None
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle: json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT "+str(output), flush=True)
    if failure: raise failure
    return 0 if receipt["qualified"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
