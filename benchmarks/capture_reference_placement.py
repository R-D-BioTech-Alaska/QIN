"""Capture one exact Arabic reference plus its live, bounded placement metadata.

Run only after the managed QIN service is stopped and the shared GPU is free.
This measures independent Ollama inference, never QIN-native inference. The
installed checkpoint is not copied or changed. No full process command line,
environment, outside-project log, or unrelated model metadata is persisted.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import ntpath
from pathlib import Path
import re
import socket
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "huihui_ai/Qwen3.8-abliterated:27b"
MODEL_DIGEST = "6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6"
REFERENCE_VERSION = "0.40.14"
SOURCE_OLLAMA = "9a3e8177767245acc62b735eba7d5d8a553606d0"
SOURCE_LLAMA = "39febd2adb947b70da35e95f9351b3bf58ad170a"
REFERENCE_RECEIPT_SHA256 = "2069476478733d2cd0640d40e3ac694effafe845c5e96a1ca1dd272e82fb6923"
MAX_API_BYTES = 16_000_000
FLAG_NAMES = {
    "-ngl": "gpu_layers", "--gpu-layers": "gpu_layers", "--n-gpu-layers": "gpu_layers",
    "--cache-type-k": "key_cache_type", "-ctk": "key_cache_type",
    "--cache-type-v": "value_cache_type", "-ctv": "value_cache_type",
    "-c": "context_size", "--ctx-size": "context_size",
    "--flash-attn": "flash_attention", "-fa": "flash_attention",
    "-np": "parallel_sequences", "--parallel": "parallel_sequences",
    "-b": "batch_size", "--batch-size": "batch_size",
    "-ub": "microbatch_size", "--ubatch-size": "microbatch_size",
    "--split-mode": "split_mode", "--main-gpu": "main_gpu",
    "-t": "threads", "--threads": "threads",
}
FLAG_VALUE = re.compile(r"(?:[0-9]{1,7}|auto|on|off|none|layer|row|tensor|f16|f32|bf16|q[0-9]+_[0-9]+)\Z")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def progress(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=True), flush=True)


def expected_payload():
    return {"model": MODEL_ID, "prompt": " المط", "stream": False, "raw": True,
            "think": False, "keep_alive": 0, "logprobs": True, "top_logprobs": 20,
            "options": {"num_predict": 8, "num_ctx": 512, "seed": 20261121,
                        "draft_num_predict": 0, "temperature": 0.0, "top_k": 1,
                        "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
                        "repeat_last_n": 0, "presence_penalty": 0.0,
                        "frequency_penalty": 0.0, "stop": []}}


def api_ps():
    """One fixed local read-only endpoint; environment proxies are disabled."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request("http://127.0.0.1:11434/api/ps",
                                     headers={"Accept": "application/json"})
    with opener.open(request, timeout=5) as response:
        data = response.read(MAX_API_BYTES + 1)
    if len(data) > MAX_API_BYTES:
        raise RuntimeError("Reference process-list response exceeds its bound.")
    result = json.loads(data.decode("utf-8"))
    if not isinstance(result, dict) or not isinstance(result.get("models"), list):
        raise RuntimeError("Reference process-list response has an unexpected shape.")
    return result


def selected_process_models(response):
    """Persist only this selected model; count other entries without names."""
    selected = []
    other = 0
    for item in response["models"]:
        if not isinstance(item, dict):
            raise RuntimeError("Reference process-list contains an invalid model entry.")
        if MODEL_ID not in (item.get("name"), item.get("model")):
            other += 1
            continue
        value = {key: item[key] for key in ("name", "model", "size", "digest", "size_vram",
                                           "context_length", "runner", "expires_at") if key in item}
        details = item.get("details")
        if isinstance(details, dict):
            value["details"] = {key: details[key] for key in ("format", "family", "parameter_size", "quantization_level")
                                if key in details}
        selected.append(value)
    return {"selected_models": selected, "other_loaded_model_count": other,
            "total_loaded_model_count": len(response["models"])}


def argument_value(command, names):
    for index, value in enumerate(command[1:], 1):
        key, equals, attached = value.partition("=")
        if key in names:
            if equals:
                return attached
            return command[index + 1] if index + 1 < len(command) else None
    return None


def safe_runner_flags(command):
    """Whitelist and validate configuration scalars; never return the command."""
    result = {}
    rejected = []
    for flag, name in FLAG_NAMES.items():
        value = argument_value(command, {flag})
        if value is None:
            continue
        if FLAG_VALUE.fullmatch(value):
            result[name] = value
        else:
            rejected.append(name)  # Do not retain the rejected value.
    return {"explicit_flags": result, "unrecorded_invalid_flag_names": sorted(set(rejected)),
            "actual_gpu_layer_count": None,
            "note": "Flags are configured values. Absent/auto GPU-layer flags do not reveal actual fitted offload; absent cache flags are not an observed cache type."}


def runner_configuration(model_paths, process_module=None):
    """Inspect only selected-model llama-server children of an Ollama process."""
    try:
        if process_module is None:
            import psutil as process_module
    except ImportError:
        return {"status": "unavailable", "reason": "psutil is not installed", "runners": []}
    normalized = {ntpath.normcase(ntpath.normpath(path.strip('"'))) for path in model_paths}
    runners = []
    failures = 0
    for process in process_module.process_iter(["pid", "name"]):
        if (process.info.get("name") or "").casefold() not in ("llama-server", "llama-server.exe"):
            continue
        try:
            if ntpath.basename(process.exe()).casefold() not in ("llama-server", "llama-server.exe"):
                continue
            parent = process.parent()
            if parent is None or parent.name().casefold() not in ("ollama", "ollama.exe"):
                continue
            if ntpath.basename(parent.exe()).casefold() not in ("ollama", "ollama.exe"):
                continue
            command = process.cmdline()
            model = argument_value(command, {"--model", "-m"})
            if model is None:
                continue
            model_norm = ntpath.normcase(ntpath.normpath(model.strip('"')))
            digest_match = ntpath.basename(model_norm) == "sha256-" + MODEL_DIGEST
            if model_norm not in normalized and not digest_match:
                continue
            created = float(process.create_time())
            if not math.isfinite(created) or not process.is_running():
                continue
            runners.append({"pid": process.pid, "process_create_time": created,
                            "role": "selected_model_llama_server_child_of_ollama",
                            "executable_basename": ntpath.basename(process.exe()),
                            "model_matches_identity_metadata": model_norm in normalized,
                            "model_basename_matches_staged_digest": digest_match,
                            **safe_runner_flags(command)})
        except Exception:
            failures += 1
    return {"status": "captured" if runners else "no_verified_selected_model_runner",
            "runners": runners, "inspection_failure_count": failures,
            "full_commands_or_environments_recorded": False}


def qin_port_open():
    # An OS listener-table read avoids Windows loopback refusal timing.
    # Failure to inspect the table never establishes an absent listener.
    import psutil
    return any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == 8261
               for c in psutil.net_connections(kind="tcp"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New JSON basename under benchmarks/results")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json", args.output):
        parser.error("output must be a simple JSON basename")
    results = ROOT / "benchmarks" / "results"
    old_path = results / "nonspec_reference_20261121.json"
    raw = old_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != REFERENCE_RECEIPT_SHA256:
        raise RuntimeError("Saved reference receipt changed; inspect it before running.")
    old = json.loads(raw)
    previous = old["references"]["arabic"]
    if previous["request"] != expected_payload() or old["status"] != "complete":
        raise RuntimeError("Saved reference request differs from the audited Arabic test.")
    output = results / args.output
    data = {"schema": "qin.reference_placement.v1", "status": "running", "started_utc": utc_now(),
            "engine": "independent_local_Ollama_reference", "qin_native_inference": False,
            "weights_modified": False, "source_audit": {"ollama": SOURCE_OLLAMA, "llama_cpp": SOURCE_LLAMA},
            "previous_reference_sha256": digest, "request_changed_fields": ["keep_alive"],
            "placement_note": "API size/size_vram are reported runtime memory estimates, not a measured count of offloaded layers or physical disk IO."}
    results.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as receipt:
        json.dump(data, receipt, indent=2)
        receipt.flush()
        issued_generation = False
        request_json = None
        try:
            if qin_port_open():
                raise RuntimeError("Port 8261 is occupied; stop the verified managed QIN service before reference loading.")
            sys.path.insert(0, str(ROOT))
            from qin.qwen38_reference import _request_json, identify
            request_json = _request_json
            data["version"] = request_json("/api/version")
            if data["version"].get("version") != REFERENCE_VERSION:
                raise RuntimeError("Independent reference version differs from the audited version.")
            before = selected_process_models(api_ps())
            data["process_models_before"] = before
            if before["total_loaded_model_count"]:
                raise RuntimeError("An Ollama model is already loaded; refusing to disturb its existing session.")
            identity, details = identify()
            data["identity"] = {key: getattr(identity, key) for key in
                                ("model_id", "architecture", "quantization", "embedding_width", "total_blocks")}
            data["identity"]["model_file_bytes"] = details.get("ollama_weight_file_bytes")
            model_paths = details["gguf_blob_locations"]
            data["identity"]["language_blob_basename_matches_staged_digest"] = any(
                ntpath.basename(path.strip('"')) == "sha256-" + MODEL_DIGEST for path in model_paths)
            data["identity"]["full_model_sha256_recomputed"] = False
            if not data["identity"]["language_blob_basename_matches_staged_digest"]:
                raise RuntimeError("Installed reference does not identify the previously verified language blob.")
            payload = deepcopy(previous["request"])
            payload["keep_alive"] = "20s"
            data["request"] = payload
            progress("reference_placement_start", tokens=8, model=MODEL_ID)
            issued_generation = True
            started = time.perf_counter()
            response = request_json("/api/generate", payload, timeout=300.0)
            data["response"] = response
            data["generation_elapsed_seconds"] = time.perf_counter() - started
            data["process_models_loaded"] = selected_process_models(api_ps())
            data["runner_configuration"] = runner_configuration(model_paths)
            if not response.get("done") or response.get("model") != MODEL_ID or len(response.get("logprobs") or []) != 8:
                raise RuntimeError("The exact eight-token independent reference did not complete.")
            if len(data["process_models_loaded"]["selected_models"]) != 1:
                raise RuntimeError("The selected model was not observable during the bounded keep-alive window.")
            entries = response["logprobs"]
            old_entries = previous["response"]["logprobs"]
            data["comparison"] = {
                "output_text_matches_saved_reference": response.get("response") == previous["response"].get("response"),
                "all_token_bytes_match_saved_reference": [x.get("bytes") for x in entries] == [x.get("bytes") for x in old_entries],
                "sixth_selected_token": entries[5].get("token"),
                "sixth_top5": entries[5].get("top_logprobs", [])[:5],
                "prompt_eval_count": response.get("prompt_eval_count"), "eval_count": response.get("eval_count")}
            data["status"] = "complete"
        except Exception as exc:
            data["status"] = "failed"
            data["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if issued_generation and request_json is not None:
                try:
                    unloaded = request_json("/api/generate", {"model": MODEL_ID, "keep_alive": 0}, timeout=30.0)
                    data["unload_response"] = {key: unloaded.get(key) for key in ("model", "done", "done_reason")}
                    for attempt in range(4):
                        after = selected_process_models(api_ps())
                        if not after["selected_models"]:
                            break
                        if attempt < 3:
                            time.sleep(0.25)
                    data["process_models_after_unload"] = after
                    data["selected_model_unloaded"] = not after["selected_models"]
                    if not data["selected_model_unloaded"]:
                        data["status"] = "failed"
                        data["unload_error"] = "Selected model remains listed after unload; no extra load/unload requests were issued."
                except Exception as exc:
                    data["selected_model_unloaded"] = False
                    data["status"] = "failed"
                    data["unload_error"] = type(exc).__name__
            else:
                data["reference_generation_not_started"] = True
            data["finished_utc"] = utc_now()
            receipt.seek(0)
            json.dump(data, receipt, indent=2, ensure_ascii=True)
            receipt.write("\n")
            receipt.truncate()
            receipt.flush()
    progress("reference_placement_receipt", status=data["status"], path=str(output),
             selected_model_unloaded=data.get("selected_model_unloaded"),
             comparison=data.get("comparison"))
    return 0 if data["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
