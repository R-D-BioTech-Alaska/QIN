"""QIN actual staged Qwen3.8 27B complete 64-layer single-token diagnostic.

Consumes one exact GGUF token ID and computes the complete 64 main
transformer layers and real output LM head without invoking Ollama.
This is a candidate native path; independent token parity/accuracy
is NOT certified. The model is read-only and no weights are uploaded.
Runtime can be long because streamed CPU GGUF dequantization occurs per
layer; a one-time diagnosis, not steady-state tokens/sec.
"""
from __future__ import annotations
import sys,json,time,statistics,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from qin.qwen35_text_decoder import Qwen35NativeTextDecoder

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="qwen38_real_full64_native_first_token_20261120.json")
    args=parser.parse_args()
    if "/" in args.output or "\\" in args.output or not args.output.endswith(".json"):
        parser.error("output must be a local JSON filename, not a path")
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.manual_seed(20261120)
    engine=Qwen35NativeTextDecoder(device=device,block_rows=256)
    token=151644
    print("NATIVE_START "+json.dumps({
        "model":"huihui_ai/Qwen3.8-abliterated:27b",
        "device":device,
        "token_id":token,
        "main_blocks":64,
        "vocab_size":engine.vocab_size,
        "no_ollama_execution":True,
        "weights_read_only":True,
        "native_qwen35_candidate":True,
    }),flush=True)
    start=time.perf_counter()
    previous=start
    checkpoints=[]
    def on_block(i,hidden,kind):
        nonlocal previous
        now=time.perf_counter()
        if not bool(torch.isfinite(hidden).all()):
            raise RuntimeError("native QIN hidden nonfinite at layer "+str(i))
        receipt={
            "layer":i,
            "kind":kind,
            "delta_seconds":round(now-previous,4),
            "elapsed_seconds":round(now-start,4),
            "output_l2":round(float(hidden.norm().item()),6),
            "output_abs_max":round(float(hidden.abs().max().item()),6),
        }
        checkpoints.append(receipt)
        previous=now
        if i%4==3 or i in (0,63):
            print("NATIVE_4BLOCK_GATE "+json.dumps(receipt),flush=True)
    with torch.inference_mode():
        output,state,logits=engine.forward_token(
            token,None,max_layers=64,on_block=on_block,include_logits=True)
    if device=="cuda":torch.cuda.synchronize()
    if logits is None or logits.shape!=(engine.vocab_size,):
        raise RuntimeError("full native LM head did not return 248320 logits")
    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError("native LM head returned nonfinite logits")
    vals,ids=torch.topk(logits,10)
    result={
        "schema":"qin.qwen38_real_full_64_block_logit_probe.v1",
        "model":"huihui_ai/Qwen3.8-abliterated:27b",
        "model_architecture":"qwen35",
        "source_token_id":token,
        "device":device,
        "processed_main_layers":len(checkpoints),
        "recurrent_blocks":sum(x["kind"]=="gated_deltanet" for x in checkpoints),
        "full_attention_blocks":sum(x["kind"]=="causal_attention" for x in checkpoints),
        "output_vocab_size":int(logits.numel()),
        "argmax_token_id":int(ids[0].item()),
        "top10_token_ids":[int(v) for v in ids.tolist()],
        "top10_logits":[float(v) for v in vals.tolist()],
        "logit_norm":float(logits.norm().item()),
        "final_hidden_norm":float(output.norm().item()),
        "elapsed_seconds_including_all_gguf_reads_and_dequant":round(time.perf_counter()-start,4),
        "checkpoint_read_only":True,
        "ollama_inference_used":False,
        "full_language_generation_with_text":False,
        "independent_reference_next_token_parity_verified":False,
        "recurrent_state_persisted_for_one_token":True,
        "per_block_diagnostics":checkpoints,
    }
    path=Path(__file__).resolve().parent/"results"/args.output
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError("refusing to overwrite previous native experiment receipt: "+str(path))
    path.write_text(json.dumps(result,indent=2),encoding="utf8")
    print("NATIVE_FINISHED "+json.dumps({k:v for k,v in result.items()
        if k!="per_block_diagnostics"}),flush=True)
if __name__=="__main__":main()
