"""Reproducible small exact-match text-generation benchmark on local Qwen3.8.

All prompts are sent through Ollama as an independent reference engine.
QIN's native decoder is NOT claimed to pass these tests. No model downloads.
"""
from __future__ import annotations
import json,time,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.qwen38_reference import identify,generate_reference,MODEL_ID
cases=[
 {"id":"arithmetic_multiply","prompt":"What is 17 multiplied by 19? Answer with the integer only.","expected":"323"},
 {"id":"square","prompt":"What is 29 squared? Answer with only the integer.","expected":"841"},
 {"id":"geography","prompt":"What is the capital of Alaska? Answer with the city name only.","expected":"Juneau"},
 {"id":"binary","prompt":"Convert decimal 15 to base two. Write the digits only.","expected":"1111"},
 {"id":"reverse","prompt":"Reverse the letters of the word stressed. Write only the reversed word.","expected":"desserts"},
]
description,info=identify()
print("MODEL_IDENTITY "+json.dumps({"model":description.model_id,"architecture":description.architecture,
  "hidden":description.embedding_width,"blocks_including_MTP":description.total_blocks,
  "model_disk_bytes":info["ollama_weight_file_bytes"],
  "native_decoder_ready":description.qin_native_decoder_ready}),flush=True)
rows=[]
for case in cases:
    t=time.perf_counter()
    try:
        out=generate_reference(case["prompt"],num_predict=24,think=False,temperature=0,timeout=170)
        response=out["completion"].strip().strip(".").strip()
        correct=response.lower()==case["expected"].lower()
        row={"id":case["id"],"expected":case["expected"],"actual":out["completion"],
             "correct":correct,"eval_count":out["eval_count"],"tokens_per_second":out["tokens_per_second"],
             "load_duration_ns":out["load_duration_ns"],"wall_seconds":round(time.perf_counter()-t,3)}
    except Exception as exc:
        row={"id":case["id"],"error":type(exc).__name__+": "+str(exc),"correct":False}
    rows.append(row)
    print("BASELINE_CASE "+json.dumps(row),flush=True)
result={
 "schema":"qin.qwen38_abliterated_reference_suite.v1",
 "model":MODEL_ID,"backend":"Ollama reference, not QIN-native",
 "cases":rows,"correct_cases":sum(x["correct"] for x in rows),"total_cases":len(rows),
 "qin_native_text_generation_verified":False,"subbit_token_quality_verified":False,
 "tripair_token_quality_verified":False,"model_source_weights_modified":False,
}
path=Path(__file__).resolve().parent/"results"/"qwen38_reference_suite_20261120.json"
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(result,indent=2),encoding="utf8")
print("SUMMARY "+json.dumps({"correct":result["correct_cases"],"total":result["total_cases"],"report":str(path)}),flush=True)
