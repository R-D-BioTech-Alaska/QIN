"""Run one full real pretrained Qwen3.8 GatedDeltaNet+FFN block in QIN.

Computes block 0 with genuine B: model weights and zero recurrent history,
compares independent CPU vs CUDA numerical execution.
No tokenizer, LM head, full decoder or language-quality claim.
"""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from qin.qwen35_delta import Qwen35NativeDeltaBlock,Qwen35DeltaState

def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261120)
    x=torch.randn(5120)
    x=x/x.square().mean().sqrt()
    block=Qwen35NativeDeltaBlock()
    result={
        "schema":"qin.qwen38_real_gated_delta_block.v1",
        "model":"huihui_ai/Qwen3.8-abliterated:27b",
        "architecture":"qwen35",
        "layer":0,
        "true_staged_pretrained_gguf":True,
        "qkv_and_convolution":True,
        "delta_state_channels":[48,128,128],
        "rmsnorm_gated_projection":True,
        "swiglu_ffn":True,
        "stored_weights_modified":False,
        "ollama_native_inference_used":False,
        "reference_layer_activation_parity_verified":False,
        "whole_model_text_generation":False,
    }
    for device in ("cpu","cuda"):
        if device=="cuda" and not torch.cuda.is_available():continue
        state=Qwen35DeltaState.zero(device)
        if device=="cuda":torch.cuda.synchronize()
        t0=time.perf_counter()
        with torch.inference_mode():
            y,state=block.forward_step(x,state,layer=0,device=device)
        if device=="cuda":torch.cuda.synchronize()
        duration=time.perf_counter()-t0
        result[device+"_seconds_including_dequant_reads"]=round(duration,4)
        result[device+"_output_norm"]=float(y.norm().item())
        result[device+"_state_norm"]=float(state.memory.norm().item())
        result[device+"_conv_norm"]=float(state.conv.norm().item())
        result[device+"_finite"]=bool(torch.isfinite(y).all() and torch.isfinite(state.memory).all())
        print("BLOCK "+json.dumps({"device":device,"duration_s":round(duration,3),
              "output_norm":float(y.norm().item()),"memory_norm":float(state.memory.norm().item())}),flush=True)
        if device=="cpu":
            cpu_y=y.detach().clone()
            cpu_state=state.memory.detach().clone()
        else:
            error=float((cpu_y-y.cpu()).norm()/cpu_y.norm().clamp(min=1.e-8))
            state_error=float((cpu_state-state.memory.cpu()).norm()/cpu_state.norm().clamp(min=1e-8))
            result["cpu_cuda_relative_output_error"]=error
            result["cpu_cuda_relative_delta_state_error"]=state_error
            if error>4e-4 or state_error>4e-4:
                raise AssertionError("Qwen3.8 native full GatedDeltaNet+FFN block CPU/GPU parity failed")
    path=Path(__file__).resolve().parent/"results"/"qwen38_real_gated_delta_block_20261120.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2),encoding="utf8")
    print("BLOCK_RESULT "+json.dumps(result),flush=True)
if __name__=="__main__":main()
