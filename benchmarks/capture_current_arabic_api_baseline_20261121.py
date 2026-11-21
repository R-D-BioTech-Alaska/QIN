"""Capture one current eight-token Arabic completion from the existing QIN API.

Uses only standard-library HTTP and file-stat/hash operations. Never imports
Torch, initializes a GPU, calls Ollama, or opens checkpoint payload bytes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8261"
MODEL = "huihui_ai/Qwen3.8-abliterated:27b"
PROMPT = " \u0627\u0644\u0645\u0637"
BASELINE_NAME = "qwen38_memory_inference_verified_20261120.json"
BASELINE_SHA256 = "df53f40f511d84211701fd2136e4c13f544979ef044c5220de4d59389721b63a"
EXPECTED_HEX = ("d8a7d984d8b9d8a9d88c20d988d987d98a20d982d8b1d8a7d8a1d8a9"
                "20d8a7d984d983d8aad8a7d8a820d982d8b1d8a7d8a1d8a920d985d8aa")
BUDGETS = {"host_budget_bytes": 24 << 30, "gpu_budget_bytes": 6 << 30,
           "pinned_host_budget_bytes": 12 << 30, "workspace_budget_bytes": 256 << 20}
CACHE_KEYS = tuple(tier + suffix for tier in ("host", "gpu", "pinned_host")
                   for suffix in ("_resident_bytes", "_resident_tensors"))
IDENTITY_KEYS = ("checkpoint_path", "checkpoint_size_bytes", "checkpoint_mtime_ns")
MAX_JSON_BYTES = 131072


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("redirect refused; the QIN API must remain fixed loopback")


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = list((ROOT / "qin").glob("*.py")) + [Path(__file__).resolve(),
        ROOT / "benchmarks/check_arabic_live_divergence_20261121.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in sorted(paths)}


def identity(path):
    stat = path.stat()
    return dict(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                device=stat.st_dev, inode=stat.st_ino)


def invalid_constant(value):
    raise ValueError("nonfinite JSON number: " + value)


def get_json(path, payload=None, *, timeout=5):
    if path not in ("/health", "/api/status", "/v1/completions"):
        raise ValueError("unsupported local endpoint")
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(BASE + path, data=data,
        headers={"Content-Type": "application/json"}, method="GET" if data is None else "POST")
    with OPENER.open(request, timeout=timeout) as response:
        if response.status != 200 or response.headers.get_content_type() != "application/json":
            raise RuntimeError("unexpected QIN HTTP status or content type")
        length = response.headers.get("Content-Length")
        if length is not None and not 0 <= int(length) <= MAX_JSON_BYTES:
            raise RuntimeError("declared JSON response exceeds byte bound")
        raw = response.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise RuntimeError("JSON response exceeds byte bound")
        result = json.loads(raw.decode("utf-8"), parse_constant=invalid_constant)
        if not isinstance(result, dict) or "error" in result:
            raise RuntimeError("QIN returned an invalid/error JSON response")
        return result


def check_status(status):
    if (status.get("model") != MODEL or status.get("engine") != "qin_native"
            or status.get("device") != "cuda" or status.get("ready") is not True
            or status.get("busy") is not False or status["server"].get("busy") is not False
            or status.get("prefill_chunk_size") != 8):
        raise RuntimeError("existing QIN service is not the expected ready, idle native CUDA runtime")
    memory = status["weight_memory"]
    if (any(memory.get(key) != value for key, value in BUDGETS.items())
            or memory.get("closed") is not False or memory.get("packed_weights_preserved") is not True
            or memory.get("kernel_backend") != "qin_nvrtc_packed_q4k_q6k_fp32"
            or any(not 0 < memory[tier+"_resident_bytes"] <= memory[tier+"_budget_bytes"]
                   for tier in ("host", "gpu", "pinned_host"))
            or memory["peak_decode_workspace_estimate"] > memory["workspace_budget_bytes"]):
        raise RuntimeError("live memory policy, warm retained caches, or budgets differ")
    return memory


def wait_idle():
    deadline = time.perf_counter() + 5
    while True:
        status = get_json("/api/status")
        if not status.get("busy") and not status["server"].get("busy"):
            return status
        if time.perf_counter() >= deadline:
            raise RuntimeError("QIN did not become idle after the completion")
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json", args.output):
        raise ValueError("require a new JSON basename")
    output = ROOT / "benchmarks/results" / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    baseline_path = ROOT / "benchmarks/results" / BASELINE_NAME
    checkpoint, failure = None, None
    receipt = dict(schema="qin.current_arabic_api_baseline.v1", status="running", passed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), baseline_receipt_sha256=BASELINE_SHA256,
        expected_output_utf8_hex=EXPECTED_HEX, live_token_ids_available=False,
        generation_requests_attempted=0, ollama_called=False, gpu_initialized_by_capture=False,
        full_checkpoint_sha256_recomputed=False, source_counter_is_physical_disk_io=False,
        request=dict(model=MODEL, prompt=PROMPT, max_tokens=8, temperature=0, stream=False), gates={})
    # Exclusive reservation occurs before any HTTP call. Failures retain this receipt.
    with output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.flush()
        try:
            receipt["source_sha256_before"] = source_hashes()
            if sha256(baseline_path) != BASELINE_SHA256:
                raise RuntimeError("immutable eight-token native baseline receipt changed")
            baseline = json.loads(baseline_path.read_bytes())
            old = next(c for c in baseline["native_cases"] if c["label"] == "arabic_cold")
            warm = next(c for c in baseline["native_cases"] if c["label"] == "arabic_warm")
            if (baseline.get("native_diagnostics_passed") is not True or baseline.get("model") != MODEL
                    or old["prompt"] != PROMPT or old["input_token_ids"] != [151644]
                    or len(old["result"]["token_ids"]) != 8 or old["complete_output_utf8"] is not True
                    or old["output_utf8_hex"] != EXPECTED_HEX or warm["output_utf8_hex"] != EXPECTED_HEX
                    or old["result"]["text"].encode("utf-8").hex() != EXPECTED_HEX):
                raise RuntimeError("bound native baseline is not the complete eight-token Arabic case")
            receipt["baseline_token_ids"] = old["result"]["token_ids"]
            checkpoint = Path(old["memory_after"]["checkpoint_path"])
            receipt["source_identity_before"] = identity(checkpoint)
            if receipt["source_identity_before"] != baseline["source_identity_after"]:
                raise RuntimeError("checkpoint stat identity differs from the preserved baseline")
            receipt["health_before"] = get_json("/health")
            if (receipt["health_before"].get("ok") is not True
                    or receipt["health_before"].get("engine") != "qin_native"
                    or receipt["health_before"].get("busy") is not False):
                raise RuntimeError("existing native QIN service is not healthy and idle")
            receipt["status_before"] = get_json("/api/status")
            before = check_status(receipt["status_before"])
            if any(before[key] != old["memory_after"][key] for key in IDENTITY_KEYS):
                raise RuntimeError("live provider uses a different checkpoint identity")
            receipt["generation_requests_attempted"] = 1
            request_started = time.perf_counter()
            served = get_json("/v1/completions", receipt["request"], timeout=90)
            receipt.update(response=served, request_wall_seconds=time.perf_counter()-request_started)
            receipt["status_after"] = wait_idle()
            after = check_status(receipt["status_after"])
            text = served["choices"][0]["text"]
            receipt["live_output_utf8_hex"] = text.encode("utf-8").hex()
            metrics = served["qin_metrics"]
            keys = CACHE_KEYS + tuple(BUDGETS) + IDENTITY_KEYS
            receipt["gates"] = dict(
                exact_complete_native_output=receipt["live_output_utf8_hex"] == EXPECTED_HEX,
                expected_model=served.get("model") == MODEL,
                one_prompt_eight_output=served.get("usage") == dict(prompt_tokens=1, completion_tokens=8, total_tokens=9),
                single_length_completion=len(served["choices"]) == 1 and served["choices"][0].get("finish_reason") == "length",
                fresh_prefix=metrics.get("reused_prefix_tokens") == 0,
                native_execution=metrics.get("native_qin") is True and metrics.get("ollama_inference_used") is False,
                seven_decode_steps=len(metrics.get("decode_step_seconds", [])) == 7,
                retained_cache_and_policy_unchanged=all(before[key] == metrics["weight_memory"][key] == after[key] for key in keys),
                warm_source_only_embeddings=after["source_fetch_bytes"]-before["source_fetch_bytes"] == warm["source_fetch_bytes_delta"],
                measured_counter_matches=metrics["memory_counter_delta"]["source_fetch_bytes"] == after["source_fetch_bytes"]-before["source_fetch_bytes"],
                fused_native_projections=metrics["memory_counter_delta"]["fused_projections"] == metrics["memory_counter_delta"]["projections"] > 0,
                ready_idle_after=receipt["status_after"]["ready"] and not receipt["status_after"]["busy"] and not receipt["status_after"]["server"]["busy"])
            if not all(receipt["gates"].values()):
                raise RuntimeError("current Arabic baseline gate failed: " + ", ".join(k for k, v in receipt["gates"].items() if not v))
        except Exception as exc:
            failure = exc
            receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=6))
        finally:
            try:
                if checkpoint is not None:
                    receipt["source_identity_after"] = identity(checkpoint)
                    receipt["source_identity_unchanged"] = receipt.get("source_identity_before") == receipt["source_identity_after"]
                receipt["source_sha256_after"] = source_hashes()
                receipt["source_code_unchanged"] = receipt.get("source_sha256_before") == receipt["source_sha256_after"]
                receipt["baseline_receipt_unchanged"] = sha256(baseline_path) == BASELINE_SHA256
            except Exception as exc:
                failure = failure or exc
                receipt["preservation_check_error"] = str(exc)
            receipt["passed"] = (failure is None and bool(receipt["gates"]) and all(receipt["gates"].values())
                and receipt.get("source_identity_unchanged", False) and receipt.get("source_code_unchanged", False)
                and receipt.get("baseline_receipt_unchanged", False))
            receipt["status"] = "passed" if receipt["passed"] else "failed"
            receipt["elapsed_seconds"] = time.perf_counter()-started
            handle.seek(0)
            json.dump(receipt, handle, indent=2, ensure_ascii=True, allow_nan=False)
            handle.write("\n")
            handle.truncate()
            handle.flush()
    print("RESULT " + str(output), flush=True)
    if failure:
        raise failure
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
