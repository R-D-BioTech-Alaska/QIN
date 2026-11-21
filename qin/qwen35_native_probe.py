"""QIN staged Qwen3.8 native weight-slice probe.

After the owner copies the two exact blobs into approved B: staging, this
selects a real matrix from qwen35 GGUF and runs a bounded CPU/CUDA row matvec
against native QIN dequantization. No transformer claims or checkpoint writes.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import time

from .qwen35_checkpoint import STAGING_ROOT, inspect_staging
from .gguf_matrix import GGUFMatrixRows
from .gguf_native import GGUFWeightError

def probe_staged_tensor(directory: str | Path = STAGING_ROOT, *, verify_sha256=False):
    import torch
    p=Path(directory)
    gate=inspect_staging(p, verify_sha256=verify_sha256)
    if not gate["model_gguf_indices_ready"]:
        raise GGUFWeightError("Qwen3.8 model not staged or failed index gate")
    possible=[]
    for row in gate["files"]:
        view=GGUFMatrixRows(p/row["name"], architecture=None)
        if view.architecture!="qwen35":
            continue
        for name,info in view.available().items():
            if name.startswith("blk.") and (
                "ffn" in name or "attn" in name or "ssm" in name
            ):
                # 2D Q4_K and Q6_K matrices are the main stage-one target.
                if info["ggml_type"] not in (12,14):
                    continue
                possible.append((view,row["name"],name,info))
        if possible:break
    if not possible:
        raise GGUFWeightError("No bounded Q4_K/Q6_K two-dimensional qwen35 projection found")
    view,blob,name,info=possible[0]
    width=info["dims"][0]
    test_rows=min(4,info["dims"][1])
    if width>32768:
        raise GGUFWeightError("projection input too wide for QIN bounded probe")
    v=torch.sin(torch.arange(width,dtype=torch.float32)*0.0011)
    tic=time.perf_counter()
    cpu=view.matvec_rows(name,v,start=0,count=test_rows,device="cpu")
    cpu_ms=round((time.perf_counter()-tic)*1000,4)
    output={
        "schema":"qin.qwen38_native_gguf_weight_probe.v1",
        "model":"huihui_ai/Qwen3.8-abliterated:27b",
        "tensor":name,
        "source_blob":blob,
        "architecture":view.architecture,
        "gguf_type":info["ggml_type"],
        "matrix_dims":info["dims"],
        "rows_evaluated":test_rows,
        "input_width":width,
        "cpu_result_l2":float(torch.linalg.vector_norm(cpu).item()),
        "cpu_output_finite":bool(torch.isfinite(cpu).all()),
        "cpu_elapsed_ms_including_read_and_decode":cpu_ms,
        "stored_weight_bytes_modified":False,
        "ollama_inference_used":False,
        "full_model_token_generation":False,
        "subbit_model_quality_proved":False
    }
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        tic=time.perf_counter()
        cuda=view.matvec_rows(name,v,start=0,count=test_rows,device="cuda")
        torch.cuda.synchronize()
        err=float(torch.linalg.vector_norm(cuda.cpu()-cpu).item())
        denom=float(torch.linalg.vector_norm(cpu).clamp(min=1e-12).item())
        output.update(
            cuda_elapsed_ms_including_read_decode_transfer=round((time.perf_counter()-tic)*1000,4),
            cpu_cuda_relative_l2_error=err/denom,
            cpu_cuda_max_abs_error=float((cuda.cpu()-cpu).abs().max().item()),
        )
        if err/denom>1e-4:
            raise GGUFWeightError("real staged Qwen3.8 tensor CPU/CUDA parity failed")
    return output

if __name__=="__main__":
    print(json.dumps(probe_staged_tensor(),indent=2))
