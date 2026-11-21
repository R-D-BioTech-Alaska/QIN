"""Collect independent, non-speculative raw Ollama reference probabilities.

This script performs no QIN inference and imports no GPU library. Run only when
the shared model/GPU slot has been released. It never modifies model files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROMPTS = {"arabic": " المط", "english": "The capital of Alaska is"}
MODEL_ID = "huihui_ai/Qwen3.8-abliterated:27b"
NATIVE_SIXTH = {"token_id": 182191, "token": " الكتاب"}
SOURCE_OLLAMA = "9a3e8177767245acc62b735eba7d5d8a553606d0"
SOURCE_LLAMA = "39febd2adb947b70da35e95f9351b3bf58ad170a"


def progress(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=True), flush=True)


def build_payload(prompt, tokens=8, logprobs=True):
    return {
        "model": MODEL_ID, "prompt": prompt, "stream": False, "raw": True,
        "think": False, "keep_alive": 0, "logprobs": bool(logprobs),
        "top_logprobs": 20 if logprobs else 0,
        "options": {
            "num_predict": tokens, "num_ctx": 512, "seed": 20261121,
            "draft_num_predict": 0, "temperature": 0.0,
            "top_k": 1, "top_p": 1.0, "min_p": 0.0,
            "repeat_penalty": 1.0, "repeat_last_n": 0,
            "presence_penalty": 0.0, "frequency_penalty": 0.0,
            "stop": [],
        },
    }


def token_detail(entry):
    """Preserve API fields; text re-encoding is not an original token-byte claim."""
    result = dict(entry)
    result.pop("top_logprobs", None)
    token = entry.get("token")
    if isinstance(token, str):
        result["api_token_text_utf8_hex"] = token.encode("utf-8").hex()
    value = entry.get("logprob")
    if isinstance(value, (int, float)) and math.isfinite(value) and value <= 0:
        result["probability_from_logprob"] = math.exp(value)
    return result


def summarize(response, case):
    entries = response.get("logprobs") or []
    summary = {
        "returned_logprob_positions": len(entries),
        "first_five_api_token_texts": [item.get("token") for item in entries[:5]],
        "returned_token_ids_available": False,
        "original_token_bytes_available": bool(entries) and all("bytes" in item for item in entries),
        "sixth": None,
    }
    if len(entries) < 6:
        return summary
    entry = entries[5]
    alternatives = [dict(token_detail(item), rank=rank)
                    for rank, item in enumerate(entry.get("top_logprobs") or [], 1)]
    sixth = {"selected": token_detail(entry), "top_logprobs": alternatives}
    if len(alternatives) >= 2:
        sixth["top_two_logprob_margin"] = alternatives[0]["logprob"] - alternatives[1]["logprob"]
    if case == "arabic":
        sixth["native_baseline_candidate"] = {
            **NATIVE_SIXTH,
            "origin": "supplied from the existing QIN baseline; API does not expose token IDs",
        }
        match = next((item for item in alternatives if item.get("token") == NATIVE_SIXTH["token"]), None)
        sixth["native_candidate_in_top20"] = match is not None
        if match is not None:
            sixth["native_candidate_rank"] = match["rank"]
            sixth["native_candidate_logprob"] = match["logprob"]
            sixth["reference_minus_native_logprob"] = entry["logprob"] - match["logprob"]
    summary["sixth"] = sixth
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New JSON basename under benchmarks/results")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--without-logprobs", action="store_true",
                        help="Optional control: probability requests disable llama backend sampling")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json", args.output):
        parser.error("--output must be a simple JSON basename")
    if not 6 <= args.tokens <= 32:
        parser.error("--tokens must be between 6 and 32")
    output = Path(__file__).resolve().parent / "results" / args.output
    if output.exists():
        raise FileExistsError("receipt exists; refusing all reference work: " + str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the receipt before even the identity requests; another process
    # cannot silently overwrite an existing measurement after inference.
    with output.open("x", encoding="utf-8") as handle:
        receipt = {
            "schema": "qin_nonspec_reference_v1", "status": "running",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "engine": "independent_local_Ollama_reference", "qin_native_inference": False,
            "source_audit": {"ollama": SOURCE_OLLAMA, "llama_cpp": SOURCE_LLAMA},
            "logprobs_requested": not args.without_logprobs,
            "probability_semantics": "llama pre-sampling log probabilities, default post_sampling_probs=false",
            "execution_note": "Requesting pre-sampling probabilities disables llama backend sampling; do not attribute any output change solely to draft0.",
            "byte_note": "API token text UTF-8 hex is re-encoded JSON text, not proof of original token bytes; raw API bytes are retained when supplied.",
            "references": {},
        }
        json.dump(receipt, handle, ensure_ascii=True, indent=2)
        handle.flush()
        try:
            from qin.qwen38_reference import _request_json, identify
            receipt["ollama_version"] = _request_json("/api/version")
            if receipt["ollama_version"].get("version") != "0.40.14":
                raise RuntimeError("reference version changed from the audited Ollama 0.40.14")
            identity, details = identify()
            receipt["identity"] = {key: getattr(identity, key) for key in (
                "model_id", "architecture", "quantization", "embedding_width", "total_blocks")}
            receipt["identity"]["model_file_bytes"] = details["ollama_weight_file_bytes"]
            for case, prompt in PROMPTS.items():
                payload = build_payload(prompt, args.tokens, not args.without_logprobs)
                progress("reference_start", case=case, draft_num_predict=0,
                         logprobs=payload["logprobs"], prompt=prompt)
                started = time.perf_counter()
                response = _request_json("/api/generate", payload, timeout=300.0)
                result = {"request": payload, "response": response,
                          "elapsed_seconds": time.perf_counter() - started}
                receipt["references"][case] = result
                if not response.get("done") or response.get("model") != MODEL_ID:
                    raise RuntimeError("reference did not complete with the exact installed model")
                result["summary"] = summarize(response, case)
                if not args.without_logprobs and not response.get("logprobs"):
                    raise RuntimeError("audited reference API returned no requested log probabilities")
                progress("reference_complete", case=case, text=response.get("response"),
                         prompt_eval_count=response.get("prompt_eval_count"),
                         eval_count=response.get("eval_count"), summary=result["summary"])
            receipt["status"] = "complete"
        except Exception as exc:
            receipt["status"] = "failed"
            receipt["error"] = f"{type(exc).__name__}: {exc}"
            receipt["traceback"] = traceback.format_exc()
            progress("reference_error", error=receipt["error"])
        finally:
            receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
            handle.seek(0)
            json.dump(receipt, handle, ensure_ascii=True, indent=2)
            handle.write("\n")
            handle.truncate()
            handle.flush()
    progress("reference_receipt", path=str(output), status=receipt["status"])
    return 0 if receipt["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
