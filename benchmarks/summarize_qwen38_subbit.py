"""Create privacy-preserving compact summary of actual Qwen3.8 SubBit tests."""
import json,statistics
from pathlib import Path
base=Path(__file__).resolve().parent/"results"
source=json.loads((base/"qwen38_real_weight_subbit_fidelity_20261120.json").read_text("utf8"))
out={
    "schema":"qin.real_qwen38_subbit_compact_summary.v1",
    "model":source["model"],
    "real_checkpoint_weights_read_only":source["real_staged_original_gguf_weights"],
    "full_checkpoint_perplexity_parity_verified":False,
    "sample_shape":[256,256],
    "pretrained_tensors_tested":len({row["tensor"] for row in source["samples"]}),
    "heldout_vectors_per_crop":source["heldout_activation_vectors_per_sample"],
    "rank_summary":source["summary"],
    "sample_tensor_names":sorted({row["tensor"] for row in source["samples"]}),
    "all_trials_passed_5pct_weight_gate":all(row["minimum_95pct_weight_fidelity_met"] for row in source["samples"]),
    "total_posthoc_tt_svd_trials":len(source["samples"]),
    "checkpoint_weight_values_in_receipt":False,
}
p=base/"qwen38_real_weight_subbit_summary_20261120.json"
p.write_text(json.dumps(out,indent=2),encoding="utf8")
print("COMPACT "+json.dumps({"receipt":str(p),"bytes":p.stat().st_size,"count":out["total_posthoc_tt_svd_trials"],"rank_summary":out["rank_summary"]}),flush=True)
