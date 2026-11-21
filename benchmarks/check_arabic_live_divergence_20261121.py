"""Compare existing QIN-native Arabic six-token output with saved Ollama reference.

Runs only one localhost native request; uses the already-running QIN service.
"""
from __future__ import annotations
import json, sys, urllib.request, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from qin.gguf_tokenizer import Qwen35GGUFTokenizer

def main():
    results=ROOT/"benchmarks"/"results"
    output=results/"qin_arabic_first_divergence_live_20261121.json"
    if output.exists(): raise FileExistsError(output)
    baseline=json.loads((results/"qwen38_memory_inference_verified_20261120.json").read_text(encoding="utf-8"))
    independent=json.loads((results/"nonspec_reference_20261121.json").read_text(encoding="utf-8"))
    if independent["status"]!="complete": raise RuntimeError("Independent reference incomplete")
    token_ids=next(c["result"]["token_ids"] for c in baseline["native_cases"] if c["label"]=="arabic_cold")
    tokenizer=Qwen35GGUFTokenizer()
    qin_text_tokens=[tokenizer.decode_bytes([i]).decode("utf-8","replace") for i in token_ids[:6]]
    references=independent["references"]["arabic"]["response"]["logprobs"]
    reference_text_tokens=[v["token"] for v in references[:6]]
    first_diff=next((i+1 for i,(a,b) in enumerate(zip(qin_text_tokens,reference_text_tokens)) if a!=b),None)
    payload={"model":"huihui_ai/Qwen3.8-abliterated:27b","prompt":" المط",
             "temperature":0,"max_tokens":6,"stream":False}
    request=urllib.request.Request("http://127.0.0.1:8261/v1/completions",
             data=json.dumps(payload).encode("utf-8"),
             headers={"Content-Type":"application/json"},method="POST")
    started=time.perf_counter()
    with urllib.request.urlopen(request,timeout=900) as response: served=json.load(response)
    elapsed=time.perf_counter()-started
    native_out=served["choices"][0]["text"]
    expected_native=tokenizer.decode(token_ids[:6])
    receipt={"schema":"qin.arabic_live_divergence.v1","created_utc":datetime.now(timezone.utc).isoformat(),
             "model":"huihui_ai/Qwen3.8-abliterated:27b",
             "native_baseline_tokens":token_ids[:6],
             "native_baseline_token_texts":qin_text_tokens,
             "independent_reference_token_texts":reference_text_tokens,
             "reference_first_text_divergence_position_1_based":first_diff,
             "reference_sixth_top3":[{"token":v.get("token"),"logprob":v.get("logprob")} for v in references[5].get("top_logprobs",[])[:3]],
             "live_native_output":native_out,
             "baseline_native_six_token_text":expected_native,
             "live_matches_native_baseline":native_out==expected_native,
             "live_usage":served.get("usage"),
             "live_metrics":served.get("qin_metrics"),
             "live_request_elapsed_seconds":elapsed}
    output.write_text(json.dumps(receipt,ensure_ascii=True,indent=2)+"\n",encoding="utf-8")
    print("QIN_ARABIC_FIRST_DIFF "+json.dumps({"first_diff_position":first_diff,"reference_tokens":reference_text_tokens,
          "baseline_tokens":qin_text_tokens,"live":native_out,"baseline":expected_native,
          "matches":native_out==expected_native,"elapsed":elapsed,
          "metrics":{k:receipt["live_metrics"].get(k) for k in ("decode_tokens_per_second","prefill_seconds","reused_prefix_tokens")}},
          ensure_ascii=True),flush=True)
    return 0 if native_out==expected_native else 2
if __name__=="__main__":raise SystemExit(main())
