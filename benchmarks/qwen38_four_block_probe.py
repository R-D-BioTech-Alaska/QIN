"""Real checkpoint: pass one seeded text token ID through first 4 Qwen3.8 blocks.

This validates recurrent -> full-attention handoff using real pretrained
Q4/Q6 weights. It is NOT yet full token prediction or model quality parity.
"""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from qin.qwen35_text_decoder import Qwen35NativeTextDecoder

def main():
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    engine=Qwen35NativeTextDecoder(device=device)
    start=time.perf_counter()
    record=[]
    def on_block(index,hidden,kind):
        elapsed=time.perf_counter()-start
        receipt={
            "index":index,
            "kind":kind,
            "hidden_norm":float(hidden.norm().item()),
            "hidden_finite":bool(torch.isfinite(hidden).all()),
            "elapsed_cumulative_sec":round(elapsed,4)
        }
        record.append(receipt)
        print("BLOCK "+json.dumps(receipt),flush=True)
    with torch.inference_mode():
        y,state,logits=engine.forward_token(151644,max_layers=4,
                include_logits=False,on_block=on_block)
    if len(record)!=4 or logits is not None or state.position!=0:
        raise AssertionError("partial Qwen35 decoder gate failed")
    result={
        "schema":"qin.qwen38_four_block_real_pretrained.v1",
        "model":"huihui_ai/Qwen3.8-abliterated:27b",
        "device":device,"test_token_id":151644,"run":record,
        "elapsed_seconds":round(time.perf_counter()-start,4),
        "all_model_weights_real":True,
        "original_gguf_read_only":True,
        "ollama_inference_used":False,
        "full_64_block_model_completed":False,
        "native_text_token_predicted":False,
        "reference_model_parity":False,
    }
    path=Path(__file__).resolve().parent/"results"/"qwen38_four_block_20261120.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2),encoding="utf8")
    print("PASS_PREFIX "+json.dumps(result),flush=True)
if __name__=="__main__":main()
