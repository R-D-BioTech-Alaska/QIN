"""Proof of physical QIN structured workload co-residency with target model.

Read-only local API query; CUDA independent QIN operator computation.
Does not claim the 27B model uses the QIN operator.
"""
from __future__ import annotations
import json, urllib.request,torch,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.subbit import SubBitOperator
try:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/ps",timeout=6) as r:
        active=json.load(r)
except Exception as ex:
    print("ACTIVE_MODEL_QUERY_ERROR "+repr(ex),flush=True)
    active={"models":[]}
models=[{"name":m.get("name"),"size":m.get("size"),"size_vram":m.get("size_vram")} for m in active.get("models",[])]
name="huihui_ai/Qwen3.8-abliterated:27b"
target_active=any(m["name"]==name for m in models)
print("RESIDENT_MODELS "+json.dumps({"models":models,"target_active":target_active}),flush=True)
if not torch.cuda.is_available():raise SystemExit("CUDA unavailable")
torch.set_num_threads(4)
device="cuda"
factors=[torch.tensor([[1.0,.01],[.01,1.0-.0002*i]],dtype=torch.float32,device=device) for i in range(20)]
op=SubBitOperator.from_kron(factors)
x=torch.sin(torch.arange(1<<20,device=device,dtype=torch.float32)*.00077)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
samples=[]
for index in range(7):
    start=time.perf_counter()
    y=op.matvec(x)
    torch.cuda.synchronize()
    samples.append(round((time.perf_counter()-start)*1000,4))
ms=sorted(samples[1:])[len(samples[1:])//2]

result={"resident_qwen38_model_at_benchmark":target_active,
        "resident_models":models,
        "qin_virtual_coefficients":str(op.virtual_coefficients),
        "qin_core_scalars":op.stored_scalars,
        "qin_cuda_warm_median_ms":ms,
        "qin_cuda_samples_ms":samples,
        "first_sample_includes_warmup":True,
        "qin_output_norm":float(torch.linalg.vector_norm(y).item()),
        "qin_gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
        "supports_model_quality_parity":False,
        "qin_weights_integrated_into_qwen38":False}
print("COEXISTENCE "+json.dumps(result),flush=True)
path=Path(__file__).resolve().parent/"results"/"qwen38_qin_coexistence_20261120.json"
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(result,indent=2),encoding="utf8")
