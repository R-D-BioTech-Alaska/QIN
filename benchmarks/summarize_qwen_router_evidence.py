import json
from pathlib import Path
base=Path(r"N:\QIN\benchmarks\results")
full=json.loads((base/"qwen_router_weight_compression_20261120.json").read_text(encoding="utf-8"))
by={}
for row in full["samples"]:
    layer=str(row["layer"])
    if layer not in by:by[layer]={"layer":row["layer"],"weight_relative_l2_error":{},"output_relative_l2_error":{}}
    k=str(row["rank_cap"])
    by[layer]["weight_relative_l2_error"][k]=row["weight_relative_l2_error"]
    by[layer]["output_relative_l2_error"][k]=row["output_relative_l2_error"]
compact={
 "schema":"qin.qwen_pretrained_router_compression_summary.v1",
 "model_name":full["model_name"],
 "source_kind":"read-only local Qwen3-MoE GGUF unquantized FP32 routers",
 "raw_weights_or_model_files_in_report":False,
 "layers_tested":len(by),
 "patch_shape":[32,32],
 "full_model_parity_verified":False,
 "rank_summary":full["summary"],
 "layer_results":list(by.values()),
 "method":"Deterministic cropped FP32 router weights; TT-SVD MPO; 128 random activation vectors per crop."
}
p=base/"qwen_router_compression_summary_20261120.json"
p.write_text(json.dumps(compact,indent=2),encoding="utf-8")
print("COMPACT "+json.dumps({"bytes":p.stat().st_size,"lines":len(p.read_text().splitlines()),"layers":len(by),"rank_summary":compact["rank_summary"]}))
