"""QIN independent baseline for exact installed Qwen3.8 abliterated model.

Ollama is the REFERENCE engine only. Never call this QIN-native model inference.
No downloads, no model mutations; bounded generation on localhost.
"""
from __future__ import annotations
import json, time, urllib.request, pathlib, sys
MODEL="huihui_ai/Qwen3.8-abliterated:27b"
prompt="What is 17 multiplied by 19? Answer with the integer only."
payload={"model":MODEL, "prompt":prompt, "stream":False, "think":False,
         "options":{"temperature":0,"seed":42,"num_ctx":1024,"num_predict":32}}
request=urllib.request.Request("http://127.0.0.1:11434/api/generate",
 json.dumps(payload).encode("utf8"),headers={"Content-Type":"application/json"})
start=time.perf_counter()
try:
 with urllib.request.urlopen(request,timeout=170) as response:
  data=json.loads(response.read(4_000_000))
 out={
  "engine":"ollama_reference_not_qin_native",
  "model":MODEL,"prompt":prompt,"completion":data.get("response",""),
  "done":data.get("done"),
  "done_reason":data.get("done_reason"),
  "prompt_eval_count":data.get("prompt_eval_count"),
  "eval_count":data.get("eval_count"),
  "total_duration_ns":data.get("total_duration"),
  "load_duration_ns":data.get("load_duration"),
  "prompt_eval_duration_ns":data.get("prompt_eval_duration"),
  "eval_duration_ns":data.get("eval_duration"),
  "wall_seconds":round(time.perf_counter()-start,3),
  "eval_tokens_per_sec":(round(data["eval_count"]*1e9/data["eval_duration"],3)
      if data.get("eval_count") and data.get("eval_duration") else None),
  "answer_correct":data.get("response","").strip()=="323",
  "qin_native_generation":False,
  "weights_downloaded":False,
 }
 path=pathlib.Path(__file__).resolve().parent/"results"/"qwen38_abliterated_ollama_reference_20261120.json"
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(out,indent=2),encoding="utf8")
 print("REFERENCE_RESULT "+json.dumps(out),flush=True)
except Exception as ex:
 print("REFERENCE_FAILURE "+type(ex).__name__+" "+str(ex),flush=True)
 raise
