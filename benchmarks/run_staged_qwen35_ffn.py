"""Run one complete native pretrained Qwen3.8 SwiGLU FFN sublayer on RTX 4080.

Uses actual staged Q4_K/Q6_K matrices; CPU and GPU results checked.
This does NOT execute Gated DeltaNet or entire transformer; no tokens.
"""
import sys,json,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from qin.qwen35_ffn import Qwen35NativeFFN,MODEL_WIDTH

def main():
    torch.set_num_threads(4)
    model=Qwen35NativeFFN()
    torch.manual_seed(20261120)
    x=torch.randn(MODEL_WIDTH,dtype=torch.float32)
    x=x/(x.square().mean().sqrt())
    results={
        "schema":"qin.qwen38_staged_native_ffn.v1",
        "source":"actual owner-staged abliterated Qwen3.8 27B qwen35 GGUF",
        "layer":0,"input_width":MODEL_WIDTH,"intermediate_width":17408,
        "weights_read_only":True,"downloaded":False,
        "used_ollama_inference":False,"complete_transformer":False,
        "full_language_generation":False,
    }
    for device in ("cpu","cuda"):
        if device=="cuda" and not torch.cuda.is_available():continue
        torch.cuda.synchronize() if device=="cuda" else None
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        t0=time.perf_counter()
        with torch.inference_mode():
            y=model.forward(x,0,device=device,block_rows=256)
        if device=="cuda":torch.cuda.synchronize()
        elapsed=time.perf_counter()-t0
        results[device+"_elapsed_s_including_gguf_reads_decode"]=round(elapsed,5)
        results[device+"_norm"]=float(y.norm().item())
        results[device+"_min"]=float(y.min().item())
        results[device+"_max"]=float(y.max().item())
        results[device+"_finite"]=bool(torch.isfinite(y).all().item())
        if device=="cpu":cpu=y.detach().clone()
        else:
            err=(y.cpu()-cpu)
            results["cpu_cuda_max_abs_error"]=float(err.abs().max().item())
            results["cpu_cuda_relative_l2_error"]=float(err.norm()/cpu.norm().clamp(min=1e-8))
            results["cuda_peak_allocated_bytes"]=int(torch.cuda.max_memory_allocated())
            if results["cpu_cuda_relative_l2_error"]>3e-4:
                raise AssertionError("Qwen35 real trained FFN CPU/CUDA parity failed")
        print("FFN "+json.dumps({"device":device,"elapsed_s":round(elapsed,3),
          "output_l2":float(y.norm().item()),"finite":results[device+"_finite"]}),flush=True)
    path=Path(__file__).resolve().parent/"results"/"qwen38_staged_native_ffn_20261120.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(results,indent=2),encoding="utf8")
    print("RESULT "+json.dumps(results),flush=True)
if __name__=="__main__":main()
