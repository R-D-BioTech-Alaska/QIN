"""Summarize checked native model parity without exposing model weights."""
from __future__ import annotations
import json
from pathlib import Path

base=Path(__file__).resolve().parent/"results"
initial=json.loads((base/"qwen38_real_full64_native_first_token_20261120.json").read_text(encoding="utf8"))
corrected=json.loads((base/"qwen38_real_full64_native_headmap_corrected_20261120.json").read_text(encoding="utf8"))
ref=json.loads((base/"qwen38_raw_token_reference_20261120.json").read_text(encoding="utf8"))
comparative=json.loads((base/"qwen38_native_headmap_corrected_parity_20261120.json").read_text(encoding="utf8"))
if not comparative["native_token_parity_verified"]:
    raise AssertionError("corrected token prediction does not match independent reference")
if initial["argmax_token_id"]==corrected["argmax_token_id"]:
    raise AssertionError("head-group correction did not change predicted token")
assert corrected["processed_main_layers"]==64
assert corrected["recurrent_blocks"]==48
assert corrected["full_attention_blocks"]==16
assert corrected["output_vocab_size"]==248320
assert corrected["source_token_id"]==ref["input_native_token_id"]==151644
assert ref["reference_prompt_eval_count"]==ref["reference_output_eval_count"]==1
receipt={
  "schema":"qin.qwen38_one_token_native_parity_evidence.v1",
  "model":"huihui_ai/Qwen3.8-abliterated:27b",
  "architecture":"qwen35",
  "checkpoints":"owner-staged two SHA256-verified immutable GGUFs on B:",
  "full_64_layers_executed":True,
  "recurrent_blocks":48,
  "full_attention_blocks":16,
  "vocabulary_logits":248320,
  "input_token_id":151644,
  "input_token_verified_unique_in_gguf_vocabulary":True,
  "reference_input_tokens":ref["reference_prompt_eval_count"],
  "reference_output_tokens":ref["reference_output_eval_count"],
  "before_correction":{
    "qin_native_top1_id":initial["argmax_token_id"],
    "qin_native_top1_decoded":"蒙古",
    "reference_prediction":ref["reference_response"],
    "match":False,
    "elapsed_seconds":initial["elapsed_seconds_including_all_gguf_reads_and_dequant"],
  },
  "after_correction":{
    "corrected_qk_head_mapping":"value_head_index % 16",
    "qin_native_top1_id":corrected["argmax_token_id"],
    "qin_native_top1_decoded":comparative["native_top1_text"],
    "reference_prediction":comparative["reference_generated_text"],
    "one_token_match":comparative["exact_one_token_output_match"],
    "elapsed_seconds":corrected["elapsed_seconds_including_all_gguf_reads_and_dequant"],
    "final_hidden_l2":corrected["final_hidden_norm"],
    "logit_l2":corrected["logit_norm"],
    "top10_token_ids":corrected["top10_token_ids"],
    "top10_logits":corrected["top10_logits"],
  },
  "software":"original QIN native PyTorch/CUDA GGUF reading",
  "external_reference":"local Ollama against the original unmodified model",
  "original_and_staged_checkpoints_modified":False,
  "model_weights_in_receipt":False,
  "whole_prompt_generation_complete":False,
  "whole_model_logit_parity_verified":False,
  "heldout_language_quality_verified":False,
  "subbit_language_improvement_verified":False,
  "tripair_language_improvement_verified":False,
}
path=base/"qwen38_native_one_token_verified_compact_20261120.json"
if path.exists():
    raise FileExistsError("will not overwrite existing QIN evidence")
path.write_text(json.dumps(receipt,ensure_ascii=True,indent=2),encoding="utf8")
print("NATIVE_PARITY_EVIDENCE "+json.dumps({"match":receipt["after_correction"]["one_token_match"],"qid":receipt["after_correction"]["qin_native_top1_id"],"seconds":receipt["after_correction"]["elapsed_seconds"],"path":str(path)}),flush=True)
