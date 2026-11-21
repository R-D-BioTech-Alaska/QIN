"""Read-only QIN Qwen3-Coder abliterated full sparse-MoE layer receipt.

Executes router+all selected 8 pretrained experts, no attention/decoder.
Does not serialize model tensors or modify the source GGUF checkpoint.
"""
from __future__ import annotations
import json,time,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.model_catalog import preflight_model
from qin.gguf_native import NativeGGUF

def main():
    p=preflight_model()
    if not p["weight_index_ready"]:
        raise RuntimeError("QIN checkpoint index preflight not passed")
    native=NativeGGUF(p["path"])
    x=torch.randn(2048,generator=torch.Generator().manual_seed(88320))/2048**.5
    t=time.perf_counter()
    with torch.no_grad():cpu,receipt=native.forward_routed(x,0,device="cpu")
    cpu_ms=(time.perf_counter()-t)*1000
    out={"model":p["model"],"layer":0,"top_k":len(receipt["expert_ids"]),
         "expert_ids":receipt["expert_ids"],"expert_weights_sum":sum(receipt["expert_weights"]),
         "cpu_ms_including_reads_and_dequant":round(cpu_ms,4),
         "cpu_output_norm":float(cpu.norm().item()),"cpu_finite":bool(torch.isfinite(cpu).all()),
         "tensor_source":"local_original_abliterated_pretrained_GGUF",
         "language_generation":False,
         "all_checkpoint_reads_read_only":True}
    if torch.cuda.is_available():
        t=time.perf_counter()
        with torch.no_grad():gpu,rgpu=native.forward_routed(x,0,device="cuda")
        torch.cuda.synchronize()
        out["cuda_ms_including_reads_dequant_transfers"]=round((time.perf_counter()-t)*1000,4)
        out["gpu_expert_ids"]=rgpu["expert_ids"]
        difference=cpu-gpu.cpu()
        out["max_abs_cpu_cuda_error"]=float(difference.abs().max().item())
        out["relative_cpu_cuda_error"]=float(difference.norm()/cpu.norm().clamp(min=1e-8))
        if out["relative_cpu_cuda_error"]>3e-4 or out["expert_ids"]!=rgpu["expert_ids"]:
            raise AssertionError("routed pretrained MoE computation CPU/CUDA parity failed")
    path=Path(__file__).resolve().parent/"results"/"qwen3_abliterated_routed_layer_20261120.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print("PASS "+json.dumps(out),flush=True)
if __name__=="__main__":
    main()
