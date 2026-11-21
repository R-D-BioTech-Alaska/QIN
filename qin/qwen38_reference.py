"""QIN's exact installed abliterated Qwen3.8 reference target.

Reference means: Ollama performs language-model inference. QIN measures it
but does not claim that Ollama output is QIN-native inference. All requests
go to a fixed local endpoint, use bounded IO and do not download weights.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import json, urllib.request, urllib.error
from typing import Any

MODEL_ID="huihui_ai/Qwen3.8-abliterated:27b"
ARCHITECTURE="qwen35"
EMBEDDING_WIDTH=5120
BLOCK_COUNT_INCLUDING_MTP=65
ALLOWED_ENDPOINTS={"/api/version","/api/tags","/api/show","/api/generate","/api/embed"}
LOCAL_URL="http://127.0.0.1:11434"
MAX_RESPONSE_BYTES=16_000_000

class Qwen38ReferenceError(RuntimeError):
    pass

@dataclass(frozen=True)
class Qwen38Identity:
    model_id:str
    architecture:str
    parameter_count_label:str
    quantization:str
    embedding_width:int
    total_blocks:int
    inference_engine:str="Ollama reference (not QIN native)"
    qin_native_decoder_ready:bool=False

def _request_json(endpoint,payload=None,*,timeout=35.0,opener=None):
    """Transport intentionally cannot follow arbitrary URLs or hostnames."""
    if endpoint not in ALLOWED_ENDPOINTS:
        raise Qwen38ReferenceError("unknown fixed local API endpoint")
    method="POST" if payload is not None else "GET"
    data=None if payload is None else json.dumps(payload).encode("utf8")
    req=urllib.request.Request(LOCAL_URL+endpoint,data=data,method=method,
                               headers={"Content-Type":"application/json"})
    handler=opener or urllib.request.urlopen
    try:
        with handler(req,timeout=timeout) as response:
            raw=response.read(MAX_RESPONSE_BYTES+1)
    except (OSError,TimeoutError) as exc:
        raise Qwen38ReferenceError("local Ollama reference unavailable: "+str(exc)) from exc
    if len(raw)>MAX_RESPONSE_BYTES:
        raise Qwen38ReferenceError("local model response exceeds bound")
    try:
        result=json.loads(raw.decode("utf-8"))
    except (UnicodeError,ValueError) as exc:
        raise Qwen38ReferenceError("local reference returned invalid JSON") from exc
    if not isinstance(result,dict):
        raise Qwen38ReferenceError("local reference returned invalid object")
    return result

def identify(*,opener=None) -> tuple[Qwen38Identity,dict]:
    tags=_request_json("/api/tags",opener=opener)
    present=[m for m in tags.get("models",[]) if isinstance(m,dict) and m.get("name")==MODEL_ID]
    if len(present)!=1:
        raise Qwen38ReferenceError("exact installed Qwen3.8 abliterated model ID not found")
    shown=_request_json("/api/show",{"model":MODEL_ID},opener=opener)
    details=shown.get("details",{})
    metadata=shown.get("model_info",{})
    if metadata.get("general.architecture")!=ARCHITECTURE:
        raise Qwen38ReferenceError("expected qwen35 architecture, not Qwen3MoE/Qwen4Exp")
    if metadata.get("qwen35.embedding_length")!=EMBEDDING_WIDTH:
        raise Qwen38ReferenceError("unexpected Qwen3.8 hidden width")
    if metadata.get("qwen35.block_count")!=BLOCK_COUNT_INCLUDING_MTP:
        raise Qwen38ReferenceError("unexpected Qwen3.8 block count")
    quant=details.get("quantization_level","")
    if quant!="Q4_K_M":
        raise Qwen38ReferenceError("installed Qwen3.8 quant format changed")
    desc=Qwen38Identity(
        model_id=MODEL_ID,architecture=ARCHITECTURE,
        parameter_count_label=details.get("parameter_size","unknown"),
        quantization=quant,embedding_width=EMBEDDING_WIDTH,
        total_blocks=BLOCK_COUNT_INCLUDING_MTP)
    modelfile=shown.get("modelfile","")
    roots=[]
    for line in modelfile.splitlines():
        if line.startswith("FROM "):
            # Only provide names/locations as metadata; never read files on
            # unapproved I: storage through BrainBridge project-root tools.
            roots.append(line[5:].strip())
    return desc,{
        "installed_in_ollama":True,
        "format":details.get("format"),
        "gguf_blob_locations":roots,
        "ollama_weight_file_bytes":int(present[0].get("size",0)),
        "model_metadata_entries":len(metadata),
        "known_decoder_prerequisites":{
            "main_transformer_layers":64,
            "mtp_auxiliary_block":1,
            "hybrid_architecture":True,
            "native_gated_deltanet":False,
            "native_causal_attention":False,
            "native_full_decoder":False,
        },
    }

def generate_reference(prompt,*,num_predict=24,think=False,temperature=0.0,timeout=200.0,opener=None):
    if not isinstance(prompt,str) or not prompt or len(prompt)>10_000:
        raise Qwen38ReferenceError("expected nonempty bounded prompt")
    if type(num_predict)!=int or not 1<=num_predict<=256:
        raise Qwen38ReferenceError("invalid token budget")
    if not 0<=temperature<=2:
        raise Qwen38ReferenceError("temperature outside range")
    data=_request_json("/api/generate",{
        "model":MODEL_ID,"prompt":prompt,"stream":False,
        "think":bool(think),
        "options":{"num_predict":num_predict,"temperature":temperature,
                   "num_ctx":1024,"seed":42}},
        timeout=timeout,opener=opener)
    if not data.get("done"):
        raise Qwen38ReferenceError("reference generation did not complete")
    eval_count=int(data.get("eval_count") or 0)
    eval_duration=int(data.get("eval_duration") or 0)
    return {
        "engine":"ollama_reference_not_QIN_native",
        "model":MODEL_ID,
        "prompt":prompt,
        "completion":data.get("response",""),
        "done_reason":data.get("done_reason"),
        "eval_count":eval_count,
        "eval_duration_ns":eval_duration,
        "prompt_eval_count":data.get("prompt_eval_count"),
        "load_duration_ns":data.get("load_duration"),
        "tokens_per_second":round(eval_count*1e9/eval_duration,4)
        if eval_count and eval_duration else None,
        "qin_native_generation":False,
        "subbit_capacity_proven":False,
        "tripair_quality_proven":False,
        "weights_downloaded":False,
        "weights_modified":False,
    }
