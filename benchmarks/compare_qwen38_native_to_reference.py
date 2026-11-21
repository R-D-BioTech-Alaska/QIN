"""QIN native next-token versus independent local Ollama raw-reference gate.

Never declares token parity unless both input IDs are demonstrated equivalent
and the decoded top native token equals the one-token reference text.
Does not alter either source checkpoint or call a remote inference service.
"""
from __future__ import annotations
import json,argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from qin.gguf_token_labels import token_id_labels

RESULTS=Path(__file__).resolve().parent/"results"
NATIVE=RESULTS/"qwen38_real_full64_native_first_token_20261120.json"
REFERENCE=RESULTS/"qwen38_raw_token_reference_20261120.json"
DEST=RESULTS/"qwen38_native_vs_reference_comparison_20261120.json"

def compare(native_path=NATIVE):
    if not native_path.is_file() or not REFERENCE.is_file():
        return {"gate":"INCOMPLETE","native_receipt_present":native_path.is_file(),
                "reference_receipt_present":REFERENCE.is_file(),
                "matched_inputs":False,"native_token_parity_verified":False}
    native=json.loads(native_path.read_text(encoding="utf-8"))
    reference=json.loads(REFERENCE.read_text(encoding="utf-8"))
    if native.get("model")!=reference.get("model"):
        raise ValueError("model identity mismatch")
    if int(native["source_token_id"])!=int(reference["input_native_token_id"]):
        raise ValueError("source token ID mismatch")
    input_one=reference.get("reference_prompt_eval_count")==1
    predictions=native["top10_token_ids"]
    original=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
    labels=token_id_labels(original,predictions)
    best=labels["tokens"].get(str(predictions[0]),{}).get("decoded_utf8","")
    other=labels["tokens"]
    ollama_response=reference.get("reference_response","")
    comparable=bool(input_one and reference.get("reference_output_eval_count")==1)
    exact=bool(comparable and ollama_response==best)
    receipt={
        "schema":"qin.qwen38_single_token_parity_gate.v1",
        "model":native.get("model"),
        "qin_native_full_64_layers_completed":native.get("processed_main_layers")==64,
        "qin_native_vocab_size":native.get("output_vocab_size"),
        "qin_source_token_id":native["source_token_id"],
        "independent_backend":"Ollama local reference (separate from native QIN)",
        "reference_prompt_eval_count":reference.get("reference_prompt_eval_count"),
        "reference_output_eval_count":reference.get("reference_output_eval_count"),
        "tokenization_parity_possible":input_one,
        "comparison_admissible":comparable,
        "native_top1_id":predictions[0],
        "native_top1_text":best,
        "reference_generated_text":ollama_response,
        "native_top10":[{"id":k,"decoded_text":other.get(str(k),{}).get("decoded_utf8")}
                          for k in predictions],
        "exact_one_token_output_match":exact,
        "native_token_parity_verified":exact,
        "native_model_weights_modified":False,
        "reference_model_weights_modified":False,
        "subbit_quality_improvement_proven":False,
        "tripair_quality_improvement_proven":False,
        "notes":("Exact text match is necessary, not sufficient, for full logits parity."
                 " A mismatch means candidate has not met model parity."
                 " If raw Ollama prompt tokenized to multiple tokens,"
                 " no same-input parity is claimed.")
    }
    return receipt

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--native",default=NATIVE.name)
    parser.add_argument("--output",default=DEST.name)
    args=parser.parse_args()
    for filename in (args.native,args.output):
        if filename!=Path(filename).name or not filename.endswith(".json"):
            parser.error("only JSON basenames within the QIN results directory are allowed")
    chosen_native=RESULTS/args.native
    chosen_output=RESULTS/args.output
    if chosen_output.exists():
        raise FileExistsError("refusing to overwrite prior reference parity receipt")
    result=compare(chosen_native)
    chosen_output.write_text(json.dumps(result,indent=2,ensure_ascii=True),encoding="utf-8")
    print("QIN_REFERENCE_PARITY_GATE "+json.dumps(result,ensure_ascii=True),flush=True)
