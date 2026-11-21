"""Create compact, reproducible QIN vs Ollama next-token evidence.

Stores only aggregate token IDs/logits and decoded token strings;
never captures pretrained tensor arrays or raw checkpoint bytes.
"""
import json
from pathlib import Path
root=Path(__file__).resolve().parent/"results"
old=json.loads((root/"qwen38_real_full64_native_first_token_20261120.json").read_text("utf-8"))
ref=json.loads((root/"qwen38_raw_token_reference_20261120.json").read_text("utf-8"))
cmp=json.loads((root/"qwen38_native_vs_reference_comparison_20261120.json").read_text("utf-8"))
result={
 "schema":"qin.qwen38_uncorrected_head_layout_parity_receipt.v1",
 "model":old["model"],
 "native_source_token_id":old["source_token_id"],
 "native_main_layers":old["processed_main_layers"],
 "native_delta_layers":old["recurrent_blocks"],
 "native_attn_layers":old["full_attention_blocks"],
 "native_vocab_size":old["output_vocab_size"],
 "native_argmax_token_id":old["argmax_token_id"],
 "native_argmax_text":cmp["native_top1_text"],
 "native_elapsed_sec":old["elapsed_seconds_including_all_gguf_reads_and_dequant"],
 "reference_engine":"local Ollama",
 "reference_prompt_eval_count":ref["reference_prompt_eval_count"],
 "reference_output_eval_count":ref["reference_output_eval_count"],
 "reference_response":ref["reference_response"],
 "same_input_token_evidence":"QIN staged GGUF ID151644 exact unique byte-string, Ollama raw prompt reports 1 token",
 "one_token_output_match":cmp["exact_one_token_output_match"],
 "full_logits_parity_claimed":False,
 "result_status":"FAILED_OLD_INCORRECT_HEAD_MAPPING",
 "root_error":"QIN used repeat_interleave(3); ggml independent CUDA uses qk_head=h_idx%16",
 "source_gguf_modified":False,
}
p=root/"qwen38_first_native_logit_failed_parity_compact_20261120.json"
p.write_text(json.dumps(result,ensure_ascii=True,indent=2),encoding="utf-8")
print("SUMMARY "+json.dumps(result,ensure_ascii=True),flush=True)
