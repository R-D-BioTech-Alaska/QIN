"""Matched native-runtime regression/performance run; no independent engine calls.

Cold means empty QIN packed caches, not a cold OS file cache. Every case resets
sequence state. Old Arabic reference failure remains a separate visible gate.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, socket, sys, threading, time, traceback
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from qin.runtime import QINRuntime
from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
from qin.learned_projection import attach_learned_projection
from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS

ROOT = Path(__file__).resolve().parents[1]
ARABIC, ENGLISH = " \u0627\u0644\u0645\u0637", "The capital of Alaska is"
GIB = 1 << 30
def identity(path):
    s = path.stat()
    return dict(size_bytes=s.st_size, mtime_ns=s.st_mtime_ns, device=s.st_dev, inode=s.st_ino)

def no_listener():
    import psutil
    if any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == 8261
           for c in psutil.net_connections(kind="tcp")):
        raise RuntimeError("port 8261 is occupied; refusing a duplicate model runtime")
def capacity(monitor, needed):
    no_listener()
    observed = monitor.read()
    if observed["free_bytes"] < needed:
        raise RuntimeError("insufficient observed global GPU headroom: "+json.dumps(observed))
    return observed
def case(runtime, label, prompt, tokens, monitor, deadline):
    no_listener()
    if time.perf_counter() >= deadline:
        raise TimeoutError("whole-run deadline reached before "+label)
    runtime.reset_sequence()  # packed weights persist; no matching-prefix shortcut
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = runtime.decoder.weight_memory.stats()
    samples = dict(gpu_global_used_max_bytes=0, process_rss_max_bytes=None,
                   interval_seconds=.25, errors=[])
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
        samples["process_rss_unavailable"] = "psutil is not installed"
    stopped, cancel = threading.Event(), threading.Event()
    def observe():
        while True:
            try:
                samples["gpu_global_used_max_bytes"] = max(samples["gpu_global_used_max_bytes"], monitor.read()["used_bytes"])
                if process:
                    samples["process_rss_max_bytes"] = max(samples["process_rss_max_bytes"] or 0, process.memory_info().rss)
            except Exception as exc:
                samples["errors"].append(str(exc))
                break
            if stopped.wait(.25):
                break
    sampler = threading.Thread(target=observe, daemon=True)
    timer = threading.Timer(max(.01, deadline-time.perf_counter()), cancel.set)
    sampler.start(); timer.start()
    print("CASE_START "+label, flush=True)
    started = time.perf_counter()
    try:
        result = runtime.generate(prompt, max_new_tokens=tokens, temperature=0, cancel=cancel)
        torch.cuda.synchronize()
    finally:
        elapsed = time.perf_counter()-started
        timer.cancel(); stopped.set(); sampler.join(timeout=2)
    after = runtime.decoder.weight_memory.stats()
    record = dict(label=label, prompt=prompt, input_token_ids=runtime.tokenizer.encode(prompt),
        result=result, synchronized_wall_seconds=elapsed, memory_before=before, memory_after=after,
        source_fetch_bytes_delta=after["source_fetch_bytes"]-before["source_fetch_bytes"],
        host_to_device_bytes_delta=after["host_to_device_bytes"]-before["host_to_device_bytes"],
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(), observed_memory_peaks=samples,
        final_logits_sha256=hashlib.sha256(runtime._logits.detach().cpu().numpy().tobytes()).hexdigest())
    if result["finish_reason"] == "cancelled" or len(result["token_ids"]) != tokens:
        raise RuntimeError("case did not complete requested token count: "+label)
    print("CASE_COMPLETE "+json.dumps(dict(label=label, seconds=elapsed, ids=result["token_ids"],
        decode_tokens_per_second=result["metrics"]["decode_tokens_per_second"])), flush=True)
    return record
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--pinned-host-gib", type=int, choices=(0, 12), default=12)
    parser.add_argument("--higher-gpu-gib", type=int, choices=(0, 12), default=0)
    parser.add_argument("--max-seconds", type=int, default=600)
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith(".json") or not 120 <= args.max_seconds <= 1800:
        raise ValueError("require new JSON basename and 120..1800 second cap")
    output = ROOT/"benchmarks/results"/args.output
    if output.exists():
        raise FileExistsError("preserve prior receipt: "+str(output))
    previous_path = ROOT/"benchmarks/results/qwen38_memory_inference_verified_20261120.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    prior = {c["label"]: c for c in previous["native_cases"]}
    artifact = ROOT/"runtime/structured/qin_learned_projection_distillation_20261121_r1.json"
    if not artifact.is_file():
        raise FileNotFoundError("trained shadow artifact is required: "+str(artifact))
    checkpoint = STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
    started, runtime, failure = time.perf_counter(), None, None
    receipt = dict(schema="qin.matched_memory_runtime.v1", started_utc=datetime.now(timezone.utc).isoformat(),
        cases=[], regression_passed=False, source_counter_is_physical_disk_io=False,
        cold_means_empty_qin_caches=True, os_file_cache_flushed=False, ollama_called=False,
        source_identity_before=identity(checkpoint), declared_checkpoint_sha256=EXPECTED_BLOB_DIGESTS[0],
        full_checkpoint_sha256_recomputed=False, parameters=vars(args), benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        previous_receipt_sha256=hashlib.sha256(previous_path.read_bytes()).hexdigest(),
        trained_artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (ROOT/"qin").glob("*.py")})
    deadline = started+args.max_seconds
    try:
        with NvmlDeviceMemory(cuda_device_uuid(torch.cuda.current_device())) as monitor:
            for stage, pinned in (("baseline", 0), ("candidate", args.pinned_host_gib)):
                if time.perf_counter() >= deadline: raise TimeoutError("deadline before "+stage)
                receipt[stage+"_initial_global_memory"] = capacity(monitor, int(7.5*GIB))
                runtime = QINRuntime(checkpoint, device="cuda", host_budget_gib=24,
                    gpu_budget_gib=6, workspace_mib=256, max_context=512, pinned_host_budget_gib=pinned)
                receipt[stage+"_initialization_seconds"] = runtime.initialization_seconds
                if runtime.tokenizer.encode(ARABIC) != [151644]:
                    raise RuntimeError("Arabic raw token identity changed")
                if stage == "baseline":
                    wrapped = type(runtime.decoder).forward_token
                    if not hasattr(wrapped, "__wrapped__"):
                        raise RuntimeError("cannot establish immediate-validation baseline")
                    runtime.decoder.forward_token = MethodType(wrapped.__wrapped__, runtime.decoder)
                    plan = (("baseline_cold_one", ARABIC, 1), ("baseline_arabic_warm", ARABIC, 8))
                else:
                    plan = (("candidate_arabic_cold", ARABIC, 8), ("candidate_arabic_warm", ARABIC, 8),
                            ("candidate_english_warm", ENGLISH, 8))
                for label, prompt, tokens in plan:
                    receipt["cases"].append(case(runtime, label, prompt, tokens, monitor, deadline))
                if stage == "baseline":
                    runtime.close(); runtime = None; gc.collect(); torch.cuda.empty_cache()
            if args.higher_gpu_gib:
                memory = runtime.decoder.weight_memory
                needed = args.higher_gpu_gib*GIB-memory.stats()["gpu_resident_bytes"]+int(1.5*GIB)
                try:
                    receipt["higher_initial_global_memory"] = capacity(monitor, needed)
                except RuntimeError as exc:
                    receipt["higher_stage_skipped"] = str(exc)
                else:
                    memory.gpu_budget_bytes = args.higher_gpu_gib*GIB
                    for label in ("higher_arabic_admission", "higher_arabic_warm"):
                        receipt["cases"].append(case(runtime, label, ARABIC, 8, monitor, deadline))
            attach_learned_projection(runtime.decoder, artifact, mode="shadow")
            receipt["cases"].append(case(runtime, "structured_shadow_arabic", ARABIC, 8, monitor, deadline))
            cases = {c["label"]: c for c in receipt["cases"]}
            baseline, candidate = cases["baseline_arabic_warm"], cases["candidate_arabic_warm"]
            arabic_cases = [c for c in receipt["cases"] if c["prompt"] == ARABIC and len(c["result"]["token_ids"]) == 8]
            shadow = cases["structured_shadow_arabic"]["memory_after"]["structured"]
            gates = dict(arabic_ids_preserved=all(c["result"]["token_ids"] == prior["arabic_warm"]["result"]["token_ids"] for c in arabic_cases),
                arabic_final_logits_bit_exact=all(c["final_logits_sha256"] == baseline["final_logits_sha256"] for c in arabic_cases),
                english_ids_preserved=cases["candidate_english_warm"]["result"]["token_ids"] == prior["english_warm"]["result"]["token_ids"],
                english_reference_match=cases["candidate_english_warm"]["result"]["text"].encode().hex() == previous["references"]["english"]["response_utf8_hex"],
                budgets_respected=all(c["memory_after"][tier+"_resident_bytes"] <= c["memory_after"][tier+"_budget_bytes"] for c in receipt["cases"] for tier in ("host", "gpu")),
                workspace_respected=all(c["memory_after"]["peak_decode_workspace_estimate"] <= c["memory_after"]["workspace_budget_bytes"] for c in receipt["cases"]),
                memory_observation_valid=all(not c["observed_memory_peaks"]["errors"] for c in receipt["cases"]),
                pinned_budget_respected=all(c["memory_after"].get("pinned_host_resident_bytes", 0) <= c["memory_after"].get("pinned_host_budget_bytes", 0) for c in receipt["cases"]),
                warm_source_only_embeddings=all(c["source_fetch_bytes_delta"] <= 8*runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"] for c in (baseline, candidate, cases["structured_shadow_arabic"])),
                shadow_executed_without_replacement=shadow["attempts"] == 8 and shadow["shadow_calls"] == 8 and shadow["replacements"] == 0)
            receipt.update(gates=gates, regression_passed=all(gates.values()),
                matched_warm_speedup=baseline["synchronized_wall_seconds"]/candidate["synchronized_wall_seconds"],
                arabic_reference_match=candidate["result"]["text"].encode().hex() == previous["references"]["arabic"]["response_utf8_hex"],
                trained_model_quality_established=False)
            receipt["full_reference_acceptance_passed"] = bool(receipt["arabic_reference_match"] and gates["english_reference_match"])
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        try:
            if runtime is not None: runtime.close()
        except Exception as exc:
            receipt["cleanup_error"] = str(exc); failure = failure or exc
        try:
            receipt["source_identity_after"] = identity(checkpoint)
            receipt["source_identity_unchanged"] = receipt["source_identity_before"] == receipt["source_identity_after"]
        except OSError as exc:
            receipt["source_identity_after_error"] = str(exc); receipt["source_identity_unchanged"] = False
        receipt["regression_passed"] &= receipt["source_identity_unchanged"] and failure is None
        receipt["elapsed_seconds"] = time.perf_counter()-started
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT "+str(output), flush=True)
    if failure:
        raise failure
    return 0 if receipt["regression_passed"] else 1
if __name__ == "__main__":
    raise SystemExit(main())
