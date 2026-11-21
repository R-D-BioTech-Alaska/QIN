"""Collect exact full-FFN activation pairs; no fitting or quality/speed claim.

Default job: one fixed document, at most 32 teacher-forced positions. The
deadline is cooperative around bounded hashes/chunks; the owner job runner
must supply its usual process timeout for a stalled runtime constructor or
native call. Committed documents survive interruption and are never replaced.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qin.activation_replay import (DOCUMENT_IDS, MAX_DATASET_BYTES, ExactProjectionCapture,
    ReplayError, ReplayStore, bind_full_target, collect_document, file_digest,
    file_identity, load_corpus, store_lock, token_plan, value_digest)

CORPUS_PATH = ROOT / "benchmarks/ffn_up_replay_corpus_20261121.json"
CORPUS_SHA256 = "52cbea282fefa4cace12cef48d9163c2e37326311ad6d09bafb919b02330806d"


def source_hashes():
    paths = sorted((ROOT / "qin").glob("*.py")) + [Path(__file__).resolve(), CORPUS_PATH]
    return {path.relative_to(ROOT).as_posix(): file_digest(path) for path in paths}


def no_listener():
    import psutil
    if any(connection.status == psutil.CONN_LISTEN and connection.laddr
           and connection.laddr.port == 8261 for connection in psutil.net_connections(kind="tcp")):
        raise ReplayError("stop the existing QIN service before starting an independent collector")


def main():
    import numpy as np
    import torch
    from qin.runtime import QINRuntime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="fixed basename under runtime/activation_replay")
    parser.add_argument("--output", required=True, help="new JSON job receipt basename")
    parser.add_argument("--document-start", type=int, default=0)
    parser.add_argument("--document-count", type=int, default=1)
    parser.add_argument("--max-seconds", type=int, default=240)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--host-budget-gib", type=float, default=24)
    parser.add_argument("--gpu-budget-gib", type=float, default=6)
    parser.add_argument("--pinned-host-budget-gib", type=float, default=12)
    parser.add_argument("--workspace-mib", type=int, default=256)
    args = parser.parse_args()
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.dataset)
            or Path(args.output).name != args.output or not args.output.endswith(".json")
            or not 0 <= args.document_start < 24 or not 1 <= args.document_count <= 24
            or args.document_start+args.document_count > 24 or not 1 <= args.chunk_size <= 16
            or not 30 <= args.max_seconds <= 1800 or not 16 <= args.workspace_mib <= 256
            or any(not math.isfinite(value) or not 0 <= value <= ceiling for value, ceiling in
                   ((args.host_budget_gib, 32), (args.gpu_budget_gib, 12), (args.pinned_host_budget_gib, 16)))
            or args.pinned_host_budget_gib > args.host_budget_gib
            or args.device == "cpu" and (args.gpu_budget_gib or args.pinned_host_budget_gib)):
        raise ReplayError("collection arguments exceed fixed bounds")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve prior collection receipt")
    dataset = ROOT / "runtime/activation_replay" / args.dataset
    started, failure, runtime, capture, reader = time.perf_counter(), None, None, None, None
    receipt = dict(schema="qin.ffn_up_replay_job.v1", started_utc=datetime.now(timezone.utc).isoformat(),
        completed=False, collection_only=True, quality_qualified=False, speed_qualified=False,
        structured_training_performed=False, learned_replacement_enabled=False,
        model_generation=False, full_decoder_teacher_forcing=True,
        target="blk.63.ffn_up.weight", full_projection_not_crop=True,
        corpus_sha256=CORPUS_SHA256, dataset_path=str(dataset),
        requested_documents=list(DOCUMENT_IDS[args.document_start:args.document_start+args.document_count]),
        maximum_positions_per_document=32, maximum_dataset_bytes=MAX_DATASET_BYTES,
        max_seconds=args.max_seconds, deadline_kind="cooperative; owner process timeout required for blocked native calls",
        committed_documents=[], reused_documents=[], model_weights_modified=False)

    last_phase = [None]
    def phase(stage):
        receipt["last_stage"] = stage
        if stage != last_phase[0]:
            print("PHASE " + json.dumps(dict(stage=stage, document=receipt.get("active_document"),
                elapsed_seconds=time.perf_counter()-started)), flush=True)
            last_phase[0] = stage

    def check(stage):
        phase(stage)
        if time.perf_counter()-started > args.max_seconds:
            raise TimeoutError("collection deadline reached: " + stage)

    cancelled = lambda: time.perf_counter()-started > args.max_seconds
    try:
        corpus = load_corpus(CORPUS_PATH, CORPUS_SHA256)
        receipt["source_sha256_before"] = source_hashes()
        with store_lock(dataset):
            no_listener()
            check("before runtime initialization")
            runtime = QINRuntime(device=args.device, host_budget_gib=args.host_budget_gib,
                gpu_budget_gib=args.gpu_budget_gib, pinned_host_budget_gib=args.pinned_host_budget_gib,
                workspace_mib=args.workspace_mib, max_context=64, prefill_chunk_size=args.chunk_size)
            check("after runtime initialization")
            memory = runtime.decoder.weight_memory
            reader = memory.reader
            check("before initial full-target source check")
            source = bind_full_target(reader, check)
            check("after initial full-target source check")
            receipt["source_before"] = source
            documents = token_plan(corpus, runtime.tokenizer.encode)
            stats = memory.stats()
            config = dict(device=args.device, host_budget_gib=args.host_budget_gib,
                gpu_budget_gib=args.gpu_budget_gib, pinned_host_budget_gib=args.pinned_host_budget_gib,
                workspace_mib=args.workspace_mib, max_context=64, chunk_size=args.chunk_size,
                torch_version=str(torch.__version__), numpy_version=np.__version__,
                python_version=sys.version, torch_threads=torch.get_num_threads(),
                arithmetic="original FP32 native decoder, no logits or generation",
                allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                kernel_backend=stats["kernel_backend"], host_transfer_mode=stats["host_transfer_mode"],
                packed_staging_capacity_bytes=stats["packed_staging_capacity_bytes"],
                gpu_uuid=stats.get("physical_gpu_memory", {}).get("gpu_uuid"))
            identity = dict(corpus_sha256=CORPUS_SHA256, tokenization=corpus["tokenization"],
                source=source, source_code_sha256=receipt["source_sha256_before"],
                runtime_configuration=config, documents=documents)
            store = ReplayStore(dataset, identity)
            receipt["dataset_identity_sha256"] = value_digest(identity)
            receipt["runtime_configuration"] = config
            receipt["recovered_partial_directories"] = store.recovered_partials
            completed = {doc["id"]: store.completed(doc["id"]) for doc in documents}
            receipt["existing_completed_documents"] = [key for key, value in completed.items() if value is not None]
            receipt["memory_before_collection"] = memory.stats()
            with ExactProjectionCapture(memory) as capture:
                for document in documents[args.document_start:args.document_start+args.document_count]:
                    receipt["active_document"] = document["id"]
                    check("before document " + document["id"])
                    if completed[document["id"]] is not None:
                        receipt["reused_documents"].append(document["id"])
                        continue
                    no_listener()
                    with torch.inference_mode():
                        inputs, targets, observations = collect_document(runtime, capture, document,
                            chunk_size=args.chunk_size, check=check, cancelled=cancelled)
                    memory.assert_source()
                    if (file_identity(reader.gguf.path) != source["checkpoint_identity"]
                            or source_hashes() != receipt["source_sha256_before"]):
                        raise ReplayError("source identity changed before document commit")
                    entry = store.commit(document["id"], inputs, targets, observations)
                    completed[document["id"]] = entry
                    receipt["committed_documents"].append(dict(id=document["id"], rows=entry["rows"],
                        arrays_sha256=entry["arrays_sha256"], arrays_bytes=entry["arrays_bytes"]))
                    del inputs, targets
                    print("DOCUMENT " + document["id"] + " COMMITTED", flush=True)
            receipt["memory_after_collection"] = memory.stats()
            receipt["dataset_storage_bytes"] = store.storage_bytes()
            receipt["completed_document_count"] = sum(value is not None for value in completed.values())
            receipt["dataset_complete"] = receipt["completed_document_count"] == 24
            receipt["completed"] = True
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        receipt["callbacks_attached"] = capture is not None
        receipt["callbacks_restored"] = capture is None or capture.restored
        try:
            if reader is not None:
                phase("before final full-target source check")
                receipt["source_after"] = bind_full_target(reader)
                receipt["source_unchanged"] = receipt.get("source_before") == receipt["source_after"]
                phase("after final full-target source check")
            phase("before final code identity check")
            receipt["source_sha256_after"] = source_hashes()
            receipt["source_code_unchanged"] = receipt.get("source_sha256_before") == receipt["source_sha256_after"]
            phase("after final code identity check")
        except Exception as exc:
            receipt["final_identity_error"] = str(exc)
            failure = failure or exc
        finally:
            try:
                if runtime is not None:
                    try:
                        phase("before runtime close")
                    finally:
                        runtime.close()
                        receipt["runtime_closed"] = True
                    phase("after runtime close")
                receipt["runtime_closed"] = True
            except Exception as exc:
                receipt["cleanup_error"] = str(exc)
                failure = failure or exc
        receipt["elapsed_seconds"] = time.perf_counter()-started
        receipt["completed"] &= failure is None and receipt["elapsed_seconds"] <= args.max_seconds and all(
            receipt.get(key, False) for key in ("callbacks_restored", "runtime_closed", "source_unchanged", "source_code_unchanged"))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT " + str(output), flush=True)
    if failure:
        raise failure
    return 0 if receipt["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
