"""QIN FFN streaming-vs-resident GPU experiment on the real 27B checkpoint.

Caches exactly one real FFN layer's gate/up/down in bounded FP16 VRAM.
No Ollama weight modification, no full 64-layer model loading.
"""
import sys,time,statistics,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from qin.qwen35_ffn import Qwen35NativeFFN
from qin.qwen35_ffn_cache import cache_qwen35_ffn

def main():
    if not torch.cuda.is_available():raise RuntimeError("RTX 4080 CUDA required")
    torch.set_num_threads(4)
    torch.manual_seed(3891)
    x=torch.randn(5120)
    x=x/x.square().mean().sqrt()
    model=Qwen35NativeFFN()
    # Fresh full-precision streamed CPU reference, once, from actual B: GGUF.
    t=time.perf_counter()
    with torch.inference_mode():ref=model.forward(x,0,device="cpu")
    cpu_s=time.perf_counter()-t
    free,total=torch.cuda.mem_get_info()
    print("ADMISSION "+json.dumps({"free_vram_before":free,"total_vram":total,
          "cpu_reference_s":round(cpu_s,3)}),flush=True)
    t=time.perf_counter()
    cached=cache_qwen35_ffn(model,layer=0,device="cuda",dtype=torch.float16,
        max_cache_bytes=768*1024**2,reserve_free_bytes=384*1024**2)
    torch.cuda.synchronize()
    cold_s=time.perf_counter()-t
    v=x.to("cuda")
    tlist=[]
    for _ in range(9):
        t=time.perf_counter()
        with torch.inference_mode():y=cached.forward(v)
        torch.cuda.synchronize()
        tlist.append((time.perf_counter()-t)*1000)
    diff=y.cpu()-ref
    relative=float(diff.norm()/ref.norm().clamp(min=1.e-8))
    result={
        "model":"huihui_ai/Qwen3.8-abliterated:27b",
        "sublayer":"layer0 post-attention RMSNorm + SwiGLU + residual",
        "source_model_gguf_read_only":True,
        "cache_only_layer0":True,
        "dtype":"float16",
        "cpu_streamed_fp32_reference_elapsed_s":round(cpu_s,5),
        "gpu_cache_build_s_including_dequant_and_transfer":round(cold_s,5),
        "gpu_cached_warm_median_ms":round(statistics.median(tlist[1:]),5),
        "gpu_cached_timings_ms":[round(v,5) for v in tlist],
        "gpu_model_cached_weight_bytes":cached.allocated_weight_bytes,
        "gpu_free_bytes_before_cache":free,
        "gpu_total_bytes":total,
        "cpu_vs_gpu_cache_max_abs_error":float(diff.abs().max().item()),
        "cpu_vs_gpu_cache_relative_l2_error":relative,
        "checkpoint_weight_modified":False,
        "full_model_native_decoder":False,
        "subbit_weights_used":False
    }
    if not bool(torch.isfinite(y).all()) or relative>.01:
        raise AssertionError("cached real Qwen3.8 FFN failed numerical fidelity gate")
    path=Path(__file__).resolve().parent/"results"/"qwen38_ffn_cache_20261120.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2),encoding="utf8")
    print("PASS_CACHED_REAL_MODEL_FFN "+json.dumps(result),flush=True)
if __name__=="__main__":main()
