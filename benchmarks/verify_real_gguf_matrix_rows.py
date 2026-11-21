"""QIN real-pretrained-GGUF matrix-reader verification on existing N: checkpoint.

Different model (legacy Qwen3-Coder 30B MoE), used ONLY to independently
verify the generic quantized/F32 row reader before target Qwen3.8 is staged.
No model data is modified or uploaded.
"""
from __future__ import annotations
from pathlib import Path
import json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from qin.gguf_matrix import GGUFMatrixRows
from qin.gguf_native import NativeGGUF

MODEL=Path(r"N:\Ollama\Models\blobs\sha256-9fddd9b57b678ca9f9f7b07b02c6f7107bc0f8b307e2383a68cf7a513e6ae0f5")
if not MODEL.is_file():
    raise RuntimeError("the separate existing Qwen3-Coder GGUF is missing")
native=NativeGGUF(MODEL)
reader=GGUFMatrixRows(MODEL,architecture="qwen3moe")
name="blk.0.ffn_gate_inp.weight"
matrix=native.router(0)
rows=reader.rows(name,start=17,count=7)
baseline=matrix[17:24,:]
err=float(np.max(np.abs(rows-baseline)))
assert err==0.,f"F32 pretrained row read mismatch: {err}"
x=torch.sin(torch.arange(2048,dtype=torch.float32)*.007)
torch_ref=torch.from_numpy(baseline)@x
torch_out=reader.matvec_rows(name,x,start=17,count=7)
cpu_diff=float((torch_ref-torch_out).abs().max())
assert cpu_diff<=1e-7
result={
  "model":"different existing Qwen3-Coder legacy checkpoint",
  "source":"original pretrained GGUF FP32 router tensor",
  "tensor":name,
  "rows":7,
  "cols":2048,
  "max_abs_row_difference":err,
  "max_abs_cpu_matvec_difference":cpu_diff,
  "native_Qwen38_generation":False,
  "weights_modified":False
}
if torch.cuda.is_available():
  torch.cuda.synchronize()
  t=time.perf_counter()
  torch_gpu=reader.matvec_rows(name,x,start=17,count=7,device="cuda").cpu()
  torch.cuda.synchronize()
  result["cuda_ms"]=round((time.perf_counter()-t)*1000,3)
  result["cuda_max_abs_diff"]=float((torch_ref-torch_gpu).abs().max())
  assert result["cuda_max_abs_diff"]<=1e-4
out=Path(__file__).resolve().parent/"results"/"qwen35_generic_pretrained_matrix_reader_20261120.json"
out.parent.mkdir(exist_ok=True,parents=True)
out.write_text(json.dumps(result,indent=2),encoding="utf-8")
print("REAL_WEIGHT_READER_VERIFIED "+json.dumps(result),flush=True)
