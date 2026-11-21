"""Live native chat, retained weights, prefix reuse and cancellation acceptance.

Uses preserved independent reference receipts. Never loads another model or
starts/stops a server. All HTTP calls target the verified local QIN listener.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qin.qwen35_checkpoint import MODEL_ID

BASE = "http://127.0.0.1:8261"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
CHAT = "What is 17 multiplied by 19? Answer with the integer only."
RAW = "The capital of Alaska is"


def request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    return OPENER.open(urllib.request.Request(BASE+path, data=data,
        headers={"Content-Type": "application/json"}), timeout=240)


def read(path, payload=None):
    with request(path, payload) as response:
        body = response.read(8*1024*1024+1)
        if len(body) > 8*1024*1024:
            raise RuntimeError("bounded HTTP response exceeded")
        return response.status, response.headers.get_content_type(), body


def get_json(path, payload=None):
    code, mime, body = read(path, payload)
    if code != 200 or mime != "application/json":
        raise RuntimeError("unexpected JSON response: "+path)
    return json.loads(body)


def wait_idle():
    deadline = time.perf_counter()+15
    while True:
        status = get_json("/api/status")
        if not status["busy"] and not status["server"]["busy"]:
            return status
        if time.perf_counter() >= deadline:
            raise RuntimeError("QIN did not become idle at the request boundary")
        time.sleep(.1)


def stream(path, payload, *, cancel_after_first=False):
    started = time.perf_counter()
    record = dict(text="", sse_done=False, final=None, first_text_seconds=None,
                  cancel_response=None, event_count=0)
    with request(path, dict(payload, stream=True)) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise RuntimeError("expected an SSE response")
        for line in response:
            if (record["cancel_response"] is not None and
                    time.perf_counter()-started-record["cancel_requested_seconds"] > 15):
                raise TimeoutError("cancellation did not close the active stream within 15 seconds")
            if not line.startswith(b"data: "):
                continue
            value = line[6:].strip()
            if value == b"[DONE]":
                record["sse_done"] = True
                break
            event = json.loads(value)
            if "error" in event:
                raise RuntimeError(event["error"]["message"])
            if event.get("model") != MODEL_ID:
                raise RuntimeError("stream model identity changed")
            record["event_count"] += 1
            choice = event["choices"][0]
            text = choice.get("delta", {}).get("content", choice.get("text", ""))
            record["text"] += text
            if text and record["first_text_seconds"] is None:
                record["first_text_seconds"] = time.perf_counter()-started
                if cancel_after_first:
                    record["cancel_response"] = get_json("/api/cancel", {})
                    record["cancel_requested_seconds"] = time.perf_counter()-started
            if choice.get("finish_reason") is not None:
                record["final"] = event
    record["wall_seconds"] = time.perf_counter()-started
    if record["cancel_response"] is not None:
        record["cancel_to_close_seconds"] = record["wall_seconds"]-record["cancel_requested_seconds"]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu-gib", type=int, choices=(6, 11, 12), required=True)
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith(".json"):
        raise ValueError("require a new JSON basename")
    target = ROOT/"benchmarks/results"/args.output
    if target.exists():
        raise FileExistsError(target)
    old_path = ROOT/"benchmarks/results/qin_live_memory_server_successor_20261121.json"
    raw_reference = old_path.read_bytes()
    if hashlib.sha256(raw_reference).hexdigest() != "a82b34d51d528291f069c455c654f90b3ea14b28c0a02240a0406d385e1e807e":
        raise ValueError("saved live/reference receipt changed")
    old = json.loads(raw_reference)
    if old["prompt"] != CHAT or old["reference"]["model"] != MODEL_ID:
        raise ValueError("saved reference is not the selected acceptance prompt")
    previous_path = ROOT/"benchmarks/results/qwen38_memory_inference_verified_20261120.json"
    previous_raw = previous_path.read_bytes()
    if hashlib.sha256(previous_raw).hexdigest() != "df53f40f511d84211701fd2136e4c13f544979ef044c5220de4d59389721b63a":
        raise ValueError("saved memory/reference receipt changed")
    previous = json.loads(previous_raw)
    if (previous["model"] != MODEL_ID or previous["references"]["english"]["model"] != MODEL_ID
            or previous["references"]["english"]["prompt"] != RAW
            or previous["references"]["english"]["raw"] is not True):
        raise ValueError("saved English reference identity differs")
    expected_raw = bytes.fromhex(previous["references"]["english"]["response_utf8_hex"]).decode("utf-8")
    receipt = dict(schema="qin.live_memory_service_acceptance.v1", passed=False,
        model=MODEL_ID, reference_receipt_sha256=hashlib.sha256(raw_reference).hexdigest(),
        previous_memory_receipt_sha256=hashlib.sha256(previous_raw).hexdigest(),
        ollama_called=False, weights_modified=False,
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    failure = None
    started = time.perf_counter()
    try:
        status = get_json("/api/status")
        receipt["status_before"] = status
        if (status.get("engine") != "qin_native" or status.get("model") != MODEL_ID
                or not status.get("ready") or status.get("busy") or status["server"]["busy"]):
            raise RuntimeError("selected native QIN service is not ready and idle")
        memory = status["weight_memory"]
        if (memory["gpu_budget_bytes"] != args.gpu_gib*(1 << 30)
                or memory["pinned_host_budget_bytes"] != 12*(1 << 30)):
            raise RuntimeError("live server does not have the selected verified budgets")
        receipt["health"] = get_json("/health")
        receipt["models"] = get_json("/v1/models")
        code, mime, body = read("/")
        receipt["ui_served"] = code == 200 and mime == "text/html" and b"Message QIN" in body
        payload = dict(model=MODEL_ID, temperature=0, max_tokens=8,
                       messages=[dict(role="user", content=CHAT)])
        print("ACCEPTANCE chat start", flush=True)
        receipt["chat"] = stream("/v1/chat/completions", payload)
        receipt["status_after_chat"] = wait_idle()
        print("ACCEPTANCE chat complete "+json.dumps(receipt["chat"]), flush=True)
        raw_payload = dict(model=MODEL_ID, temperature=0, max_tokens=1, prompt=RAW)
        first = get_json("/v1/completions", raw_payload)
        wait_idle()
        first_text = first["choices"][0]["text"]
        second = get_json("/v1/completions", dict(raw_payload, prompt=RAW+first_text))
        receipt["prefix_first"], receipt["prefix_continuation"] = first, second
        receipt["status_after_prefix"] = wait_idle()
        print("ACCEPTANCE cancellation start", flush=True)
        receipt["cancellation"] = stream("/v1/completions",
            dict(raw_payload, max_tokens=128), cancel_after_first=True)
        after = wait_idle()
        receipt["status_after"] = after
        snapshots = [receipt[k]["weight_memory"] for k in
                     ("status_after_chat", "status_after_prefix", "status_after")]
        chat, cancel = receipt["chat"], receipt["cancellation"]
        combined = first_text+second["choices"][0]["text"]
        from qin.gguf_matrix import GGUFMatrixRows
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
        reader = GGUFMatrixRows(STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0]))
        row_bytes = reader.tensor_info("token_embd.weight")["row_bytes"]
        prefix_fetch = snapshots[1]["source_fetch_bytes"]-snapshots[0]["source_fetch_bytes"]
        cancel_fetch = snapshots[2]["source_fetch_bytes"]-snapshots[1]["source_fetch_bytes"]
        receipt["warm_source_fetch_checks"] = dict(embedding_row_bytes=row_bytes,
            prefix_bytes=prefix_fetch, cancellation_bytes=cancel_fetch,
            source_counter_is_physical_disk_io=False)
        gates = dict(ui_served=receipt["ui_served"],
            model_list_matches=receipt["models"]["data"][0]["id"] == MODEL_ID,
            chat_reference_match=chat["text"] == old["reference"]["response"],
            arithmetic_correct=chat["text"].strip() == "323",
            chat_stream_complete=bool(chat["sse_done"] and chat["final"]),
            raw_prefix_matches_reference=(combined == " Juneau"
                and expected_raw.startswith(combined) and first["usage"]["completion_tokens"] == 1
                and second["usage"]["completion_tokens"] == 1
                and second["usage"]["prompt_tokens"] == first["usage"]["prompt_tokens"]+1),
            state_prefix_reused=second["qin_metrics"]["reused_prefix_tokens"] == first["usage"]["prompt_tokens"],
            packed_weights_persist=all(m["gpu_resident_bytes"] > 0 and m["host_resident_bytes"] > 0 for m in snapshots),
            counters_monotonic=all(snapshots[i+1][k] >= snapshots[i][k]
                for i in (0, 1) for k in ("projections", "source_fetches", "source_fetch_bytes", "row_requests", "host_to_device_bytes", "gpu_hits", "host_hits")),
            warm_source_only_embeddings=all(
                snapshots[i+1]["source_fetch_bytes"]-snapshots[i]["source_fetch_bytes"] <= row_bytes*(snapshots[i+1]["row_requests"]-snapshots[i]["row_requests"])
                and snapshots[i+1]["source_fetches"]-snapshots[i]["source_fetches"] <= snapshots[i+1]["row_requests"]-snapshots[i]["row_requests"]
                for i in (0, 1)),
            checkpoint_identity_preserved=all(m[k] == old["status_after"]["weight_memory"][k]
                for m in snapshots for k in ("checkpoint_path", "checkpoint_size_bytes", "checkpoint_mtime_ns")),
            pinned_weights_used=all(m["pinned_host_resident_bytes"] > 0 for m in snapshots),
            fixed_budgets_respected=all(m[t+"_resident_bytes"] <= m[t+"_budget_bytes"]
                for m in snapshots for t in ("host", "gpu", "pinned_host")),
            workspace_respected=all(m["peak_decode_workspace_estimate"] <= m["workspace_budget_bytes"] for m in snapshots),
            physical_accounting_active=all(m["physical_gpu_memory"].get("source") == "nvml_device_global" for m in snapshots),
            cancel_requested=bool(cancel["cancel_response"] and cancel["cancel_response"]["cancel_requested"]),
            cancellation_curtailed_generation=(cancel.get("cancel_to_close_seconds", 999) <= 15
                and cancel["event_count"] < 128 and cancel["final"] is None and not cancel["sse_done"]),
            idle_after_cancel=(after["ready"] and after["engine"] == "qin_native" and after["model"] == MODEL_ID
                and not after["busy"] and not after["server"]["busy"]))
        receipt["gates"] = gates
        receipt["passed"] = all(gates.values())
    except Exception as exc:
        failure = exc
        receipt["error"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=6))
    finally:
        receipt["elapsed_seconds"] = time.perf_counter()-started
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, ensure_ascii=True, allow_nan=False)
        print("ACCEPTANCE_RESULT "+json.dumps(dict(path=str(target), passed=receipt["passed"])), flush=True)
    if failure:
        raise failure
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
