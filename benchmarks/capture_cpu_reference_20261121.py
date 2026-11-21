"""One explicit CPU-placement Arabic reference control; never QIN inference.

The original eight-token request changes only options.num_gpu=0 and a 20s
keep-alive. Completion requires an observed loaded, source-bound model with
integer size_vram==0. No outside logs, model payload reads, or Torch imports.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import http.client
import importlib.util
import json
import math
import ntpath
from pathlib import Path
import re
import socket
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "huihui_ai/Qwen3.8-abliterated:27b"
VERSION = "0.40.14"
LANGUAGE_SHA256 = "6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6"
MODEL_DIGEST = "bdc5e13cd1645bc409e95a7d9e864dc3ce3e5fe5beeb24a43c193e8041edd3e0"
CHECKPOINT = Path(r"B:\QELM-Training\Brain\QIN_MODEL_STAGING\Qwen38Abliterated") / ("sha256-" + LANGUAGE_SHA256)
MAX_JSON_BYTES = 16_000_000
MAX_EVIDENCE_BYTES = 2_000_000
TOTAL_SECONDS = 300.0
WORK_SECONDS = 245.0
CLEANUP_SECONDS = 295.0
GENERATION_SECONDS = 240.0
RAM_RESERVE = 8 << 30

# These bind original N-drive/Git bytes, not normalized materialized text.
PINNED = {
    "benchmarks/capture_reference_placement.py": "f478e17925c713fa58b290072a9a91fb1c4b8fb6c22f78a73dfc998181415194",
    "qin/qwen38_reference.py": "83fc7ff74f6936be9f01f114b6113d61c6492b5b7c3f8d1ae181f9a201160bdd",
    "qin/qwen35_checkpoint.py": "8dba5d8db0ee9e13763776d3b09ba6dfc2fdf18a2d9bbc4b2065b43aafabf4b8",
    "benchmarks/results/nonspec_reference_20261121.json": "2069476478733d2cd0640d40e3ac694effafe845c5e96a1ca1dd272e82fb6923",
    "benchmarks/results/qin_reference_placement_20261121_r2.json": "352b9ccd419d6937961a2387a6312e8da18fc25fd4716f56a53f97008e071e8b",
    "benchmarks/results/qwen38_memory_inference_verified_20261120.json": "df53f40f511d84211701fd2136e4c13f544979ef044c5220de4d59389721b63a",
    "benchmarks/results/qin_arabic_native_sixth_logits_20261121.json": "2c63c1dd9edd8e26229859bb8e74fccdcc7e58e3fccc6473d718663defe8fda4",
    "benchmarks/results/qin_arabic_token_identity_20261121.json": "05d95e4a651b8dd4d5acca3be018f7653db170cc8bd1f1d8541b22515f47b53f",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_identity(path):
    value = path.stat()
    return dict(size_bytes=value.st_size, mtime_ns=value.st_mtime_ns,
                device=value.st_dev, inode=value.st_ino)


def read_bounded(path, cap=MAX_EVIDENCE_BYTES):
    with path.open("rb") as handle:
        raw = handle.read(cap + 1)
    if len(raw) > cap:
        raise ValueError("local evidence exceeds its byte limit: " + path.name)
    return raw


def evidence_hashes(root):
    result = {}
    for relative, expected in PINNED.items():
        value = hashlib.sha256(read_bounded(root / relative)).hexdigest()
        if value != expected:
            raise ValueError("pinned source/evidence changed: " + relative)
        result[relative] = value
    result["this_diagnostic"] = hashlib.sha256(read_bounded(Path(__file__).resolve())).hexdigest()
    return result


def token_bytes(entry):
    value = entry.get("bytes") if isinstance(entry, dict) else None
    if (not isinstance(value, list) or not 1 <= len(value) <= 4096
            or any(type(item) is not int or not 0 <= item <= 255 for item in value)):
        raise ValueError("reference token has no valid original byte array")
    return bytes(value)


def validate_response(response):
    if (not isinstance(response, dict) or response.get("model") != MODEL_ID
            or response.get("done") is not True
            or type(response.get("prompt_eval_count")) is not int
            or response["prompt_eval_count"] != 1
            or type(response.get("eval_count")) is not int or response["eval_count"] != 8
            or response.get("prompt_eval_cached_count", 0) != 0
            or not isinstance(response.get("response"), str)):
        raise ValueError("exact one-prompt/eight-output-token reference did not complete")
    entries = response.get("logprobs")
    if not isinstance(entries, list) or len(entries) != 8:
        raise ValueError("reference must retain all eight probability positions")
    selected = []
    for entry in entries:
        selected.append(token_bytes(entry))
        alternatives = entry.get("top_logprobs")
        if not isinstance(alternatives, list) or len(alternatives) != 20:
            raise ValueError("reference must retain all twenty alternatives per position")
        for item in [entry, *alternatives]:
            token_bytes(item)
            probability = item.get("logprob")
            if (type(probability) not in (int, float) or not math.isfinite(probability)
                    or probability > 1e-6):
                raise ValueError("invalid reference log probability")
    if b"".join(selected) != response["response"].encode("utf-8"):
        raise ValueError("reference output text differs from retained token bytes")
    return selected


def load_evidence(root):
    hashes = evidence_hashes(root)
    spec = importlib.util.spec_from_file_location("qin_preserved_placement_control", root / "benchmarks/capture_reference_placement.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    def read(name):
        return json.loads(read_bounded(root / "benchmarks/results" / name))
    nonspec = read("nonspec_reference_20261121.json")
    placement = read("qin_reference_placement_20261121_r2.json")
    native = read("qwen38_memory_inference_verified_20261120.json")
    sixth = read("qin_arabic_native_sixth_logits_20261121.json")
    identity = read("qin_arabic_token_identity_20261121.json")
    old = nonspec["references"]["arabic"]
    if nonspec.get("status") != "complete" or old["request"] != helper.expected_payload():
        raise ValueError("original non-speculative Arabic request differs")
    expected_placement = deepcopy(old["request"])
    expected_placement["keep_alive"] = "20s"
    if (placement.get("status") != "complete" or placement["request"] != expected_placement
            or placement["version"] != {"version": VERSION}):
        raise ValueError("preserved mixed-placement control differs")
    mixed_bytes = validate_response(placement["response"])
    if validate_response(old["response"]) != mixed_bytes:
        raise ValueError("preserved reference outputs disagree")
    loaded = placement["process_models_loaded"]["selected_models"]
    if len(loaded) != 1 or loaded[0].get("digest") != MODEL_DIGEST or loaded[0].get("size_vram", 0) <= 0:
        raise ValueError("preserved reference lacks its observed mixed-placement identity")
    case = next(c for c in native["native_cases"] if c["label"] == "arabic_cold")
    ids = case["result"]["token_ids"]
    if (native["model"] != MODEL_ID or case["input_token_ids"] != [151644]
            or len(ids) != 8 or native["source_identity_before"] != native["source_identity_after"]
            or native["expected_staged_language_sha256"] != LANGUAGE_SHA256
            or sixth["prefix"] != [151644, *ids[:5]]
            or sixth["native_argmax"] != ids[5]):
        raise ValueError("preserved native Arabic identity differs")
    mapping = {}
    for position, row in enumerate(identity["positions"], 1):
        if row["position"] != position or row["qin_token_id"] != ids[position-1]:
            raise ValueError("preserved native byte audit differs")
        mapping[row["qin_token_id"]] = bytes.fromhex(row["qin_raw_hex"])
    if len(identity["positions"]) != 6 or any(tid not in mapping for tid in ids[:7]):
        raise ValueError("preserved native prefix byte evidence is incomplete")
    native_bytes = [mapping[tid] for tid in ids[:7]]
    whole = bytes.fromhex(case["output_utf8_hex"])
    prefix = b"".join(native_bytes)
    if (case["complete_output_utf8"] is not True or not whole.startswith(prefix)
            or whole != case["result"]["text"].encode("utf-8") or len(whole) == len(prefix)):
        raise ValueError("preserved native complete-output byte evidence differs")
    native_bytes.append(whole[len(prefix):])  # Exactly one final token remains.
    if native_bytes[:5] != mixed_bytes[:5]:
        raise ValueError("preserved native/reference prefix is no longer aligned")
    return dict(hashes=hashes, request=old["request"], mixed_response=placement["response"],
                mixed_loaded_model=loaded[0], native_bytes=native_bytes,
                native_sixth_margin=sixth["sixth_candidate_margin"]["qin_fused_logits"],
                native_sixth_id=ids[5], reference_sixth_id=154876,
                checkpoint_identity=native["source_identity_before"],
                source_audit=placement["source_audit"], runner_inspector=helper.runner_configuration)


def finite_json_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("nonfinite number in reference JSON")
    return value


def reject_json_constant(text):
    raise ValueError("invalid reference JSON constant: " + text)


class LoopbackAPI:
    """Bounded fixed-host JSON transport with absolute socket deadlines."""
    ENDPOINTS = {"/api/version", "/api/tags", "/api/show", "/api/ps", "/api/generate"}

    def __init__(self, clock=time.monotonic, connection_factory=http.client.HTTPConnection):
        self.clock, self.connection_factory = clock, connection_factory
        self.last_metadata = None

    def request(self, endpoint, payload=None, *, deadline, timeout):
        if endpoint not in self.ENDPOINTS:
            raise ValueError("unknown fixed local reference endpoint")
        remaining = min(float(timeout), deadline-self.clock())
        if not math.isfinite(remaining) or remaining <= 0:
            raise TimeoutError("reference request deadline exhausted")
        request_deadline = self.clock()+remaining
        connection = self.connection_factory("127.0.0.1", 11434, timeout=remaining)
        active_socket = [None]
        expired = threading.Event()
        def abort():
            expired.set()
            sock = active_socket[0] or connection.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            connection.close()
        timer = threading.Timer(remaining, abort)
        timer.daemon = True
        response = None
        timer.start()
        try:
            body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
            connection.request("GET" if body is None else "POST", endpoint, body=body,
                               headers={"Content-Type": "application/json", "Accept": "application/json"})
            active_socket[0] = connection.sock
            response = connection.getresponse()
            declared = response.getheader("Content-Length")
            if declared is not None and (not declared.isdigit() or int(declared) > MAX_JSON_BYTES):
                raise ValueError("reference JSON length exceeds bound or is invalid")
            chunks, size = [], 0
            while True:
                left = request_deadline-self.clock()
                if expired.is_set() or left <= 0:
                    raise TimeoutError("absolute reference request deadline reached")
                if active_socket[0] is not None:
                    active_socket[0].settimeout(left)
                part = response.read1(min(65536, MAX_JSON_BYTES+1-size))
                if not part:
                    break
                chunks.append(part)
                size += len(part)
                if size > MAX_JSON_BYTES:
                    raise ValueError("reference JSON exceeds byte limit")
            raw = b"".join(chunks)
            if expired.is_set() or self.clock() >= request_deadline:
                raise TimeoutError("absolute reference request deadline reached")
            self.last_metadata = dict(endpoint=endpoint, status=response.status, bytes=len(raw),
                                      response_sha256=hashlib.sha256(raw).hexdigest())
            if response.status != 200:
                raise RuntimeError("reference HTTP status " + str(response.status))
            value = json.loads(raw, parse_float=finite_json_float, parse_constant=reject_json_constant)
            if not isinstance(value, dict):
                raise ValueError("reference JSON must be an object")
            return value
        finally:
            timer.cancel()
            if response is not None:
                response.close()
            connection.close()


def selected_models(response):
    models = response.get("models") if isinstance(response, dict) else None
    if not isinstance(models, list) or any(not isinstance(x, dict) for x in models):
        raise ValueError("invalid reference process-list shape")
    selected, other = [], 0
    for item in models:
        if MODEL_ID not in (item.get("name"), item.get("model")):
            other += 1
            continue
        selected.append({key: item[key] for key in
                         ("name", "model", "digest", "size", "size_vram", "context_length", "runner") if key in item})
    return dict(selected_models=selected, other_loaded_model_count=other,
                total_loaded_model_count=len(models))


def observed_cpu_model(observation, expected_context):
    selected = observation["selected_models"]
    if len(selected) != 1 or observation["other_loaded_model_count"]:
        raise ValueError("exact selected model must remain loaded and isolated")
    model = selected[0]
    if (any(model.get(key, MODEL_ID) != MODEL_ID for key in ("name", "model"))
            or model.get("digest") != MODEL_DIGEST or type(model.get("size")) is not int or model["size"] <= 0
            or type(model.get("size_vram")) is not int or model["size_vram"] != 0
            or model.get("runner") != "llamacpp"
            or type(model.get("context_length")) is not int or model["context_length"] != expected_context):
        raise ValueError("CPU placement, loaded model digest, or context was not observed exactly")
    return model


def preflight_system(system, checkpoint_size):
    if any(c.status == system.CONN_LISTEN and c.laddr and c.laddr.port == 8261
           for c in system.net_connections(kind="tcp")):
        raise RuntimeError("QIN listener present; stop only the verified managed service before this control")
    available = system.virtual_memory().available
    required = checkpoint_size + RAM_RESERVE
    if type(available) is not int or available < required:
        raise MemoryError("available RAM is below checkpoint size plus 8 GiB")
    return dict(available_ram_bytes=available, required_ram_bytes=required,
                qin_listener_absent=True, gpu_library_imported=False)


def validate_model_identity(tags, shown):
    models = tags.get("models") if isinstance(tags, dict) else None
    if not isinstance(models, list):
        raise ValueError("invalid reference model inventory")
    selected = [x for x in models if isinstance(x, dict) and x.get("name") == MODEL_ID]
    if len(selected) != 1 or selected[0].get("digest") != MODEL_DIGEST:
        raise ValueError("installed selected-model digest differs from the preserved reference")
    metadata, details = shown.get("model_info", {}), shown.get("details", {})
    if (metadata.get("general.architecture") != "qwen35"
            or metadata.get("qwen35.embedding_length") != 5120
            or metadata.get("qwen35.block_count") != 65
            or details.get("quantization_level") != "Q4_K_M"):
        raise ValueError("installed selected-model architecture differs")
    paths = [line[5:].strip().strip('"') for line in shown.get("modelfile", "").splitlines()
             if line.startswith("FROM ")]
    if not any(ntpath.basename(path) == "sha256-"+LANGUAGE_SHA256 for path in paths):
        raise ValueError("installed language blob differs from staged checkpoint identity")
    return dict(model=MODEL_ID, model_digest=MODEL_DIGEST, architecture="qwen35",
                embedding_width=5120, blocks=65, quantization="Q4_K_M",
                language_blob_basename_matches=True, full_checkpoint_sha256_recomputed=False)


def sequence_comparison(candidate, baseline):
    first = next((i+1 for i, (a, b) in enumerate(zip(candidate, baseline)) if a != b), None)
    return dict(all_eight_token_bytes_match=first is None and len(candidate) == len(baseline) == 8,
                first_divergent_position_1_based=first,
                shared_generated_prefix_tokens=len(candidate) if first is None else first-1,
                positions_with_aligned_input_prefix=list(range(1, (first or len(candidate))+1)))


def compare_response(response, evidence):
    candidate = validate_response(response)
    old = evidence["mixed_response"]
    mixed = sequence_comparison(candidate, validate_response(old))
    native = sequence_comparison(candidate, evidence["native_bytes"])
    mixed["aligned_probability_comparisons"] = []
    for position in mixed["positions_with_aligned_input_prefix"]:
        left = {token_bytes(x): x["logprob"] for x in response["logprobs"][position-1]["top_logprobs"]}
        right = {token_bytes(x): x["logprob"] for x in old["logprobs"][position-1]["top_logprobs"]}
        shared = sorted(left.keys() & right.keys())
        mixed["aligned_probability_comparisons"].append(dict(position=position, common_top20_count=len(shared),
            common_top20_logprob_rmse=(math.sqrt(sum((left[k]-right[k])**2 for k in shared)/len(shared)) if shared else None)))
    sixth = dict(prefix_aligned_to_both=(mixed["shared_generated_prefix_tokens"] >= 5
                                        and native["shared_generated_prefix_tokens"] >= 5),
                 margin_comparison_available=False)
    if sixth["prefix_aligned_to_both"]:
        reference_bytes = token_bytes(old["logprobs"][5])
        native_bytes = evidence["native_bytes"][5]
        alternatives = {token_bytes(x): x["logprob"] for x in response["logprobs"][5]["top_logprobs"]}
        old_alternatives = {token_bytes(x): x["logprob"] for x in old["logprobs"][5]["top_logprobs"]}
        sixth["both_candidates_in_cpu_top20"] = reference_bytes in alternatives and native_bytes in alternatives
        if sixth["both_candidates_in_cpu_top20"]:
            sixth.update(margin_comparison_available=True,
                reference_winner_bytes_hex=reference_bytes.hex(), native_winner_bytes_hex=native_bytes.hex(),
                cpu_reference_minus_native_margin=alternatives[reference_bytes]-alternatives[native_bytes],
                preserved_mixed_reference_minus_native_margin=old_alternatives[reference_bytes]-old_alternatives[native_bytes],
                preserved_qin_reference_minus_native_margin=evidence["native_sixth_margin"])
    return dict(mixed_reference=mixed, preserved_qin_native=native, sixth=sixth,
                native_byte_scope="first six audited; seventh repeats an audited ID; eighth is the remaining byte span of the complete eight-token native receipt",
                raw_reference_token_ids_available=False,
                interpretation="placement/backend sensitivity control; not layer localization or QIN numerical certification")


def run_capture(output_name, *, root=ROOT, api=None, system=None, clock=time.monotonic,
                evidence_loader=load_evidence, hash_reader=evidence_hashes, stat_reader=file_identity,
                sleep=time.sleep):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json", output_name):
        raise ValueError("output must be a new JSON basename")
    output = root / "benchmarks/results" / output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    started = clock()
    work_deadline, cleanup_deadline = started+WORK_SECONDS, started+CLEANUP_SECONDS
    receipt = dict(schema="qin.cpu_arabic_reference_control.v1", status="running", started_utc=utc_now(),
        model=MODEL_ID, requested_device="cpu", generation_tokens=8, qin_native_inference=False,
        weights_modified=False, production_arithmetic_modified=False,
        request_changed_fields=["options.num_gpu", "keep_alive"],
        total_limit_seconds=TOTAL_SECONDS, generation_timeout_max_seconds=GENERATION_SECONDS,
        deadline_policy="absolute socket deadlines; work ends by 245s, cleanup by 295s, final receipt allowance to 300s",
        owned_load_request_issued=False, generation_request_completed=False,
        owned_unload_acknowledged=False, cleanup_absence_observed=False,
        selected_model_unloaded=False, cpu_placement_verified=False)
    evidence = None
    api = api or LoopbackAPI(clock=clock)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2); handle.flush()
        try:
            evidence = evidence_loader(root)
            receipt["source_and_receipt_hashes_before"] = evidence["hashes"]
            receipt["source_audit"] = evidence["source_audit"]
            receipt["checkpoint_identity_before"] = stat_reader(CHECKPOINT)
            if receipt["checkpoint_identity_before"] != evidence["checkpoint_identity"]:
                raise ValueError("staged checkpoint stat identity differs from preserved native evidence")
            if system is None:
                import psutil as system
            receipt["system_preflight"] = preflight_system(system, evidence["checkpoint_identity"]["size_bytes"])
            def call(endpoint, payload=None, timeout=5.0):
                return api.request(endpoint, payload, deadline=work_deadline, timeout=timeout)
            receipt["version"] = call("/api/version")
            if receipt["version"].get("version") != VERSION:
                raise ValueError("installed reference version differs from audited 0.40.14")
            before = selected_models(call("/api/ps"))
            receipt["models_before"] = before
            if before["total_loaded_model_count"]:
                raise RuntimeError("existing Ollama session; refusing to load or unload any model")
            tags, shown = call("/api/tags"), call("/api/show", {"model": MODEL_ID})
            receipt["identity"] = validate_model_identity(tags, shown)
            receipt["system_before_load"] = preflight_system(system, evidence["checkpoint_identity"]["size_bytes"])
            before_load = selected_models(call("/api/ps"))
            receipt["models_before_load"] = before_load
            if before_load["total_loaded_model_count"]:
                raise RuntimeError("Ollama session appeared during preflight; refusing generation")
            payload = deepcopy(evidence["request"])
            payload["options"]["num_gpu"] = 0
            payload["keep_alive"] = "20s"
            receipt["request"] = payload
            if work_deadline-clock() < 10:
                raise TimeoutError("insufficient work deadline remains for generation")
            print(json.dumps({"event": "cpu_reference_start", "tokens": 8, "num_gpu": 0}), flush=True)
            generation_started = clock()
            receipt["owned_load_request_issued"] = True
            response = call("/api/generate", payload, timeout=GENERATION_SECONDS)
            receipt["response"] = response  # Retain complete API byte and probability evidence even on gate failure.
            receipt["response_transport"] = getattr(api, "last_metadata", None)
            receipt["generation_seconds"] = clock()-generation_started
            validate_response(response)
            receipt["generation_request_completed"] = True
            loaded = selected_models(call("/api/ps"))
            receipt["models_loaded"] = loaded
            observed_cpu_model(loaded, evidence["mixed_loaded_model"]["context_length"])
            receipt["cpu_placement_verified"] = True
            inspector = evidence.get("runner_inspector")
            if callable(inspector):
                try:
                    paths = [line[5:].strip() for line in shown.get("modelfile", "").splitlines()
                             if line.startswith("FROM ")]
                    receipt["runner_configuration"] = inspector(paths, process_module=system)
                except Exception as exc:
                    receipt["runner_configuration"] = dict(status="unavailable", reason=type(exc).__name__)
            receipt["comparison"] = compare_response(response, evidence)
            receipt["status"] = "complete"
        except Exception as exc:
            receipt["status"] = "failed"
            receipt["failure"] = dict(type=type(exc).__name__, message=str(exc))
        finally:
            if receipt["owned_load_request_issued"]:
                try:
                    observed = selected_models(api.request("/api/ps", deadline=cleanup_deadline, timeout=5))
                    receipt["models_before_cleanup"] = observed
                    selected = observed["selected_models"]
                    receipt["cleanup_absence_observed"] = not selected
                    if not selected and not receipt["generation_request_completed"]:
                        raise RuntimeError("model absent after incomplete generation; point-in-time absence does not verify cleanup")
                    if selected:
                        if len(selected) != 1 or selected[0].get("digest") != MODEL_DIGEST:
                            raise RuntimeError("refusing unload of an unverified selected-model identity")
                        unloaded = api.request("/api/generate", {"model": MODEL_ID, "keep_alive": 0},
                                               deadline=cleanup_deadline, timeout=15)
                        receipt["unload_response"] = {k: unloaded.get(k) for k in ("model", "done", "done_reason")}
                        if (unloaded.get("model") != MODEL_ID or unloaded.get("done") is not True
                                or unloaded.get("done_reason") != "unload"):
                            raise RuntimeError("owned-model unload did not acknowledge completion")
                        receipt["owned_unload_acknowledged"] = True
                    for attempt in range(4):
                        after = selected_models(api.request("/api/ps", deadline=cleanup_deadline, timeout=5))
                        receipt["models_after_cleanup"] = after
                        if not after["selected_models"]:
                            receipt["cleanup_absence_observed"] = True
                            receipt["selected_model_unloaded"] = True
                            receipt["cleanup_verification"] = ("owned unload acknowledged and absence confirmed"
                                if receipt["owned_unload_acknowledged"] else "completed generation and absence confirmed")
                            break
                        if attempt < 3:
                            if cleanup_deadline-clock() <= .25:
                                raise TimeoutError("cleanup observation deadline reached")
                            sleep(.25)
                    if not receipt["selected_model_unloaded"]:
                        raise RuntimeError("owned selected model remains loaded after bounded cleanup")
                except Exception as exc:
                    receipt["status"] = "failed"
                    receipt["cleanup_failure"] = dict(type=type(exc).__name__, message=str(exc))
            else:
                receipt["reference_generation_not_started"] = True
            try:
                if evidence is not None:
                    receipt["source_and_receipt_hashes_after"] = hash_reader(root)
                    receipt["source_and_receipts_unchanged"] = receipt["source_and_receipt_hashes_after"] == evidence["hashes"]
                    receipt["checkpoint_identity_after"] = stat_reader(CHECKPOINT)
                    receipt["checkpoint_identity_unchanged"] = (receipt["checkpoint_identity_after"] ==
                        receipt.get("checkpoint_identity_before") == evidence["checkpoint_identity"])
                    if not receipt["source_and_receipts_unchanged"] or not receipt["checkpoint_identity_unchanged"]:
                        receipt["status"] = "failed"
            except Exception as exc:
                receipt["status"] = "failed"
                receipt["final_identity_failure"] = dict(type=type(exc).__name__, message=str(exc))
            receipt["elapsed_seconds"] = clock()-started
            receipt["overall_deadline_met"] = receipt["elapsed_seconds"] <= TOTAL_SECONDS
            if not receipt["overall_deadline_met"] or (receipt["owned_load_request_issued"] and not receipt["selected_model_unloaded"]):
                receipt["status"] = "failed"
            receipt["finished_utc"] = utc_now()
            handle.seek(0)
            json.dump(receipt, handle, indent=2, ensure_ascii=True, allow_nan=False)
            handle.write("\n"); handle.truncate(); handle.flush()
    print(json.dumps({"event": "cpu_reference_receipt", "path": str(output), "status": receipt["status"],
                      "cpu_placement_verified": receipt["cpu_placement_verified"],
                      "selected_model_unloaded": receipt["selected_model_unloaded"]}), flush=True)
    return 0 if receipt["status"] == "complete" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New JSON basename under QIN benchmarks/results")
    args = parser.parse_args(argv)
    return run_capture(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
