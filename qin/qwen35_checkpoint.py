"""QIN's exact owner-selected abliterated Qwen3.8 GGUF staging gate.

The original Ollama checkpoint remains on I: and is never moved/deleted by
QIN. Two exact sha256-named blobs are copied to an approved B: root by the
owner-side helper script. QIN can inspect their GGUF tensor directories and
stream independently selected matrix rows, without using Ollama inference.

This module checks checkpoint files only. The native qwen35 decoder and
memory inference runtime are implemented separately; live runtime readiness
is reported by the running server's /api/status endpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from .gguf_index import inspect_gguf_header

MODEL_ID = "huihui_ai/Qwen3.8-abliterated:27b"
EXPECTED_MAIN_ARCHITECTURE = "qwen35"
EXPECTED_BLOB_DIGESTS = (
    "6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6",
    "c9a09064683620bea3d3bfed5d4462e1a97a7d2fff7e5045d6862a0a85eeb5b5",
)
STAGING_ROOT = Path(
    r"B:\QELM-Training\Brain\QIN_MODEL_STAGING\Qwen38Abliterated"
)

class Qwen35CheckpointError(ValueError):
    pass

def _digest(path):
    sha=hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(8*1024*1024),b""):
            sha.update(block)
    return sha.hexdigest()

def inspect_staging(
    directory: str | Path = STAGING_ROOT,
    *,
    verify_sha256: bool = False,
    digests: tuple[str,...] = EXPECTED_BLOB_DIGESTS,
):
    """Read-only checkpoint completeness & architecture verification.

    No filesystem writes, model migrations, or broad disk crawling.
    The optional SHA-256 gate checks all bytes and is recommended on first
    staging. Merely naming a file sha256-... is not an integrity proof.
    """
    root=Path(directory)
    if not digests or any(
        len(d)!=64 or any(c not in "0123456789abcdef" for c in d)
        for d in digests
    ):
        raise Qwen35CheckpointError("invalid expected immutable blob digests")
    files=[]
    complete=True
    archs=[]
    logical_parameters=0
    for digest in digests:
        file=root/("sha256-"+digest)
        row={"name":file.name, "exists":file.is_file(),
             "hash_verified":False, "architecture":None,
             "tensor_records":None, "all_spans_present":False}
        if not row["exists"]:
            complete=False
            if file.with_name(file.name+".qin-partial").exists():
                row["warning"]="COPY_INCOMPLETE_OR_UNVERIFIED"
            else:
                row["warning"]="NOT_COPIED_YET"
            files.append(row)
            continue
        row["bytes"]=file.stat().st_size
        if row["bytes"]<24:
            row["warning"]="EMPTY_OR_TRUNCATED_SOURCE"
            complete=False
            files.append(row)
            continue
        if verify_sha256:
            row["hash_verified"]=_digest(file)==digest
            if not row["hash_verified"]:
                row["warning"]="FULL_SHA256_MISMATCH"
                complete=False
                files.append(row)
                continue
        try:
            meta=inspect_gguf_header(file)
            row["architecture"]=meta["architecture"]
            row["tensor_records"]=meta["tensor_count"]
            row["gguf_tensor_elements"]=meta["tensor_elements"]
            row["all_spans_present"]=meta["all_declared_tensor_spans_fit"]
            row["gguf_version"]=meta["version"]
            logical_parameters+=meta["tensor_elements"]
            archs.append(meta["architecture"])
            if not row["all_spans_present"]:
                complete=False
                row["warning"]="GGUF_HAS_INCOMPLETE_TENSOR_SPANS"
        except (ValueError,OSError) as exc:
            row["warning"]="GGUF_METADATA_INVALID: "+str(exc)
            complete=False
        files.append(row)

    architecture_ok = bool(
        archs and EXPECTED_MAIN_ARCHITECTURE in archs
    )
    if len(archs)!=len(digests):
        complete=False
    staged=bool(complete and architecture_ok)
    if verify_sha256:
        staged=staged and all(x["hash_verified"] for x in files)

    reasons=[]
    if any(not x["exists"] for x in files):reasons.append("WAITING_FOR_EXACT_MODEL_BLOBS")
    if complete and not architecture_ok:reasons.append("NO_QWEN35_GGUF_IN_STAGING")
    if not complete and all(x["exists"] for x in files):reasons.append("GGUF_INTEGRITY_OR_COMPLETENESS_FAILED")
    if not verify_sha256:reasons.append("FULL_SHA256_NOT_REQUESTED")
    reasons.append("LIVE_RUNTIME_READINESS_NOT_CHECKED")
    return {
        "model":MODEL_ID,
        "staging_directory":str(root),
        "files":files,
        "exact_file_count_expected":len(digests),
        "all_expected_model_files_present":all(x["exists"] for x in files),
        "model_gguf_indices_ready":staged,
        "full_blob_hashes_verified":verify_sha256 and all(x["hash_verified"] for x in files),
        "expected_architecture_present":architecture_ok,
        "declared_total_tensor_elements":logical_parameters,
        "inspection_scope":"checkpoint_files_only",
        "full_qwen35_decoder_implemented":True,
        "memory_inference_implemented":True,
        "full_qwen35_decoder_ready":None,
        "language_generation_ready":None,
        "live_runtime_checked":False,
        "live_runtime_ready":None,
        "live_status_url":"http://127.0.0.1:8261/api/status",
        "expected_format":"GGUF v3 Q4_K_M mix (actual per-tensor types checked at read)",
        "no_model_data_modified":True,
        "next_native_gate":"live runtime status at /api/status",
        "reasons":reasons,
    }

def indexed_weight_matrices(directory: str | Path = STAGING_ROOT, *, limit=80):
    """Inspect bounded model tensor names; no tensor payload is read."""
    from .gguf_matrix import GGUFMatrixRows
    report=inspect_staging(directory)
    if not report["model_gguf_indices_ready"]:
        raise Qwen35CheckpointError("model shards absent or index incomplete")
    found=[]
    for row in report["files"]:
        view=GGUFMatrixRows(Path(directory)/row["name"])
        for name,info in view.available().items():
            if name.startswith("blk.") or name.endswith("weight"):
                found.append({
                    "blob":row["name"],
                    "name":name,
                    "dims":info["dims"],
                    "type":info["ggml_type"],
                })
                if len(found)>=limit:return found
    return found

