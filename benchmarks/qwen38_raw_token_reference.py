"""Independent Ollama raw single-token reference for selected GGUF token ID.

This can test reference generation for the exact decoded bytes represented
by QIN's current native 1-token input. It reports prompt_eval_count, so an
unobserved implicit BOS/prefix or multi-token split is not treated as parity.

Ollama (not QIN) performs reference generation; model bytes unchanged.
"""
from __future__ import annotations
import sys,json,time,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from qin.gguf_token_labels import token_id_labels
MODEL="huihui_ai/Qwen3.8-abliterated:27b"
TOKEN_ID=151644

def main():
    labels=token_id_labels(STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0]),[TOKEN_ID])
    raw=labels["tokens"][str(TOKEN_ID)]["decoded_utf8"]
    if not raw:raise RuntimeError("failed to decode selected token")
    payload={
        "model":MODEL,
        "prompt":raw,
        "stream":False,
        "raw":True,
        "think":False,
        "options":{"temperature":0,"seed":42,"num_ctx":256,"num_predict":1}
    }
    request=urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload,ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type":"application/json"}
    )
    start=time.perf_counter()
    with urllib.request.urlopen(request,timeout=180) as response:
        out=json.loads(response.read(2_000_000))
    receipt={
        "model":MODEL,
        "reference_backend":"Ollama, not native QIN",
        "input_native_token_id":TOKEN_ID,
        "raw_decoded_prompt":raw,
        "reference_prompt_eval_count":out.get("prompt_eval_count"),
        "reference_output_eval_count":out.get("eval_count"),
        "reference_response":out.get("response"),
        "reference_done_reason":out.get("done_reason"),
        "reference_duration_sec":round(time.perf_counter()-start,3),
        "single_token_tokenization_proven":out.get("prompt_eval_count")==1,
        "comparable_to_QIN_native_next_logit":out.get("prompt_eval_count")==1,
        "checkpoint_modified":False,
    }
    path=Path(__file__).resolve().parent/"results"/"qwen38_raw_token_reference_20261120.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(receipt,ensure_ascii=True,indent=2),encoding="utf-8")
    print("RAW_REFERENCE "+json.dumps(receipt,ensure_ascii=True),flush=True)
if __name__=="__main__":main()
