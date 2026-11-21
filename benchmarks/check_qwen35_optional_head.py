"""Preflight optional output-head/projector paths for exact staged Qwen3.8.

Matches optional tensors read from independent llama.cpp model definition.
Read-only GGUF directory metadata; no checkpoint contents changed.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from qin.gguf_native import NativeGGUF
reader=NativeGGUF(STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0]))
names=list(reader.tensors)
misc=[(k,list(reader.tensors[k].dims),reader.tensors[k].ggml_type) for k in names if not k.startswith("blk.")]
cls=[(k,list(reader.tensors[k].dims),reader.tensors[k].ggml_type) for k in names if "cls_out" in k or "output" in k and not k.startswith("blk.")]
print("MODEL_NONBLOCKS "+json.dumps({"all_nonblock":misc[:70],"optional_cls_out":cls,"output_present":"output.weight" in names,"output_norm_present":"output_norm.weight" in names})[:7600],flush=True)
