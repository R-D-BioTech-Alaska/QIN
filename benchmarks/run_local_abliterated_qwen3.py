"""QIN read-only local abliterated checkpoint execution receipt."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.model_catalog import preflight_model
from qin.gguf_native import NativeGGUF
import numpy as np
import torch
p=preflight_model()
print("PREFLIGHT "+json.dumps(p),flush=True)
if not p["weight_index_ready"]:
 raise SystemExit("checkpoint preflight failed")
reader=NativeGGUF(p["path"])
assert reader.metadata.get("general.architecture")=="qwen3moe"
assert reader.metadata.get("qwen3moe.expert_count")==128
print("NATIVE_INDEX "+json.dumps({"total_tensors":len(reader.tensors),"model_arch":reader.metadata["general.architecture"],"expert_used_count":reader.metadata.get("qwen3moe.expert_used_count"),"layers":reader.metadata.get("qwen3moe.block_count")}),flush=True)
x=torch.randn(2048,generator=torch.Generator().manual_seed(619),dtype=torch.float32)/2048**.5
r=reader.router(0)
scores=torch.from_numpy(r)@x
k=min(int(reader.metadata.get("qwen3moe.expert_used_count",8)),128)
indices=torch.topk(scores,k).indices.tolist()
print("ROUTER "+json.dumps({"layer":0,"router_shape":list(r.shape),"top_k":k,"top_experts":indices,"score_norm":float(scores.norm().item())}),flush=True)
t0=time.perf_counter()
result_cpu=reader.forward_expert(x,0,int(indices[0]),device="cpu")
ms_cpu=1000*(time.perf_counter()-t0)
rec={"layer":0,"selected_expert":int(indices[0]),"cpu_forward_ms":round(ms_cpu,3),
     "cpu_output_norm":float(result_cpu.norm()),"cpu_output_finite":bool(torch.isfinite(result_cpu).all()),
     "checkpoint_modified":False,"complete_model_inference":False}
if torch.cuda.is_available():
 t0=time.perf_counter()
 result_gpu=reader.forward_expert(x,0,int(indices[0]),device="cuda")
 torch.cuda.synchronize()
 rec["gpu_forward_ms_including_weight_decode_and_transfer"]=round(1000*(time.perf_counter()-t0),3)
 rec["max_abs_cpu_cuda_error"]=float((result_cpu-result_gpu.cpu()).abs().max().item())
 rec["relative_cpu_cuda_error"]=float(torch.linalg.vector_norm(result_cpu-result_gpu.cpu())/torch.linalg.vector_norm(result_cpu).clamp(min=1e-8))
 if rec["relative_cpu_cuda_error"]>1e-4:raise AssertionError("CPU/GPU real expert mismatch")
print("EXPERT "+json.dumps(rec),flush=True)
