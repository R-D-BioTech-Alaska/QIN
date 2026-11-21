"""Real staged Qwen3.8 full-attention layer3 native QIN test.

Independent CPU/CUDA numerical execution using actual model weights,
at the first token of an initially empty KV cache. No token decoding.
"""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from qin.qwen35_attention import Qwen35NativeAttentionBlock,Qwen35AttentionCache
def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261120)
    x=torch.randn(5120)
    x=x/x.square().mean().sqrt()
    model=Qwen35NativeAttentionBlock()
    report={
        "schema":"qin.qwen38_full_attn_ffn_first_token.v1",
        "model":"huihui_ai/Qwen3.8-abliterated:27b",
        "target_layer":3,"pretrained_weights":True,
        "ro_pretrained_checkpoint":True,"gated_query_norm_rope":True,
        "grouped_query_attention":True,"real_swiglu_ffn":True,
        "input_token_history":"empty KV cache, first token",
        "ollama_inference_used":False,
        "whole_language_generation":False,
        "reference_layer_activation_parity":False,
    }
    for device in ("cpu","cuda"):
        if device=="cuda" and not torch.cuda.is_available():continue
        if device=="cuda":torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            y,cache=model.forward_step(x,Qwen35AttentionCache.empty(device),layer=3,device=device)
        if device=="cuda":torch.cuda.synchronize()
        sec=time.perf_counter()-start
        report[device+"_elapsed_seconds_including_reads"]=round(sec,4)
        report[device+"_result_norm"]=float(y.norm().item())
        report[device+"_cache_tokens"]=cache.length
        report[device+"_cache_norm"]=float(cache.keys.norm().item()+cache.values.norm().item())
        report[device+"_finite"]=bool(torch.isfinite(y).all())
        print("ATTENTION "+json.dumps({"device":device,"seconds":round(sec,3),
                      "output_norm":float(y.norm().item()),"tokens":cache.length}),flush=True)
        if device=="cpu":
            cpu_y=y.detach().clone()
            cpu_k=cache.keys.detach().clone()
            cpu_v=cache.values.detach().clone()
        else:
            err=float((cpu_y-y.cpu()).norm()/cpu_y.norm().clamp(min=1e-8))
            stateerr=float((cpu_k-cache.keys.cpu()).norm()/cpu_k.norm().clamp(min=1e-8))
            report["cpu_cuda_relative_output_error"]=err
            report["cpu_cuda_relative_k_cache_error"]=stateerr
            if err>4e-4 or stateerr>4e-4:
                raise AssertionError("Qwen3.8 gated full attention CPU/CUDA parity failed")
    p=Path(__file__).resolve().parent/"results"/"qwen38_real_attention_block_20261120.json"
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("ATTENTION_RESULT "+json.dumps(report),flush=True)
if __name__=="__main__":main()
