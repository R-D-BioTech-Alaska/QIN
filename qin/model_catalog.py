"""QIN's installed, abliterated Qwen3-Coder local model target.

Read-only checkpoints; no external downloads; no false Qwen3.8 substitution.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .gguf_index import inspect_gguf_header

LOCAL_MODEL_NAME="huihui_ai/qwen3-coder-abliterated:30b-a3b-instruct-q4_K_M"
LOCAL_MODEL_DESCRIPTION="Huihui Qwen3 Coder 30B A3B Instruct Abliterated"
LOCAL_SHA256="9fddd9b57b678ca9f9f7b07b02c6f7107bc0f8b307e2383a68cf7a513e6ae0f5"
DEFAULT_BLOB=Path("N:/Ollama/Models/blobs/sha256-"+LOCAL_SHA256)
DEFAULT_MANIFEST=Path(
    "N:/Ollama/Models/manifests/registry.ollama.ai/huihui_ai/"
    "qwen3-coder-abliterated/30b-a3b-instruct-q4_K_M"
)
EXPECTED_BYTES=18_556_688_736
EXPECTED_ARCHITECTURE="qwen3moe"
EXPECTED_PARAMETERS=30_532_122_624
EXPECTED_EXPERTS=128
EXPECTED_LAYERS=48

def _contains_manifest_digest(manifest, digest):
    if isinstance(manifest,dict):
        if manifest.get("digest")=="sha256:"+digest:return True
        return any(_contains_manifest_digest(value,digest) for value in manifest.values())
    if isinstance(manifest,list):
        return any(_contains_manifest_digest(item,digest) for item in manifest)
    return False

def preflight_model(blob=None, manifest=None):
    """Identify the model and its declared tensor spans, not full inference readiness.

    Does not read the full 18.6 GB blob, verify a whole-file SHA-256 or change files.
    """
    blob=Path(blob or os.getenv("QIN_ABLITERATED_GGUF",str(DEFAULT_BLOB)))
    manifest=Path(manifest or DEFAULT_MANIFEST)
    result={
        "model":LOCAL_MODEL_NAME,
        "path":str(blob),
        "manifest":str(manifest),
        "checkpoint_exists":blob.is_file(),
        "manifest_exists":manifest.is_file(),
        "architecture_expected":EXPECTED_ARCHITECTURE,
        "model_inference_ready":False,
        "full_checkpoint_sha256_verified":False,
        "model_was_downloaded":False,
        "model_was_modified":False,
        "diagnostics":[],
    }
    if not blob.is_file():
        result["diagnostics"].append("MISSING_LOCAL_MODEL_BLOB")
        return result
    result["blob_bytes"]=blob.stat().st_size
    result["expected_blob_bytes"]=EXPECTED_BYTES
    result["byte_count_matches_known_installation"]=blob.stat().st_size==EXPECTED_BYTES
    try:
        header=inspect_gguf_header(blob)
        result["architecture"]=header["architecture"]
        result["logical_parameter_count"]=header["tensor_elements"]
        result["tensor_count"]=header["tensor_count"]
        result["tensor_spans_complete"]=header["all_declared_tensor_spans_fit"]
        result["expert_count"]=header["metadata"].get("qwen3moe.expert_count")
        result["layer_count"]=header["metadata"].get("qwen3moe.block_count")
        result["index_matches_target"]=bool(
            header["architecture"]==EXPECTED_ARCHITECTURE
            and header["tensor_elements"]==EXPECTED_PARAMETERS
            and header["metadata"].get("qwen3moe.expert_count")==EXPECTED_EXPERTS
            and header["metadata"].get("qwen3moe.block_count")==EXPECTED_LAYERS
            and header["all_declared_tensor_spans_fit"]
        )
        if not result["index_matches_target"]:
            result["diagnostics"].append("TENSOR_INDEX_MISMATCH")
    except (OSError,ValueError) as exc:
        result["index_matches_target"]=False
        result["diagnostics"].append("GGUF_INDEX_INVALID: "+str(exc))
    if manifest.is_file():
        try:
            m=json.loads(manifest.read_text(encoding="utf-8"))
            result["manifest_links_blob"]=bool(_contains_manifest_digest(m,LOCAL_SHA256))
            if not result["manifest_links_blob"]:
                result["diagnostics"].append("OLLAMA_MANIFEST_DIGEST_MISMATCH")
        except (OSError,ValueError) as exc:
            result["manifest_links_blob"]=False
            result["diagnostics"].append("OLLAMA_MANIFEST_INVALID: "+str(exc))
    else:
        result["manifest_links_blob"]=False
        result["diagnostics"].append("OLLAMA_MANIFEST_MISSING")
    result["weight_index_ready"]=bool(
        result.get("index_matches_target") and result["manifest_links_blob"]
        and result["byte_count_matches_known_installation"]
    )
    result["model_inference_ready"]=False
    result["scope"]="Native GGUF weight indexing and individual MoE expert inference; full autoregressive decoder not implemented"
    return result
