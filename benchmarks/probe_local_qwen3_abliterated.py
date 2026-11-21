"""QIN read-only locator for the actual installed abliterated Qwen3-Coder."""
from pathlib import Path
import sys,json,collections
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.qwen_router_compress import gguf_catalog
p=Path(r"N:\Ollama\Models\blobs\sha256-9fddd9b57b678ca9f9f7b07b02c6f7107bc0f8b307e2383a68cf7a513e6ae0f5")
items,data_start,name=gguf_catalog(p)
out={"model_name":name,"bytes":p.stat().st_size,"tensors":len(items),"tensor_data_start":data_start,"expert_candidates":[],"router_candidates":[],"tensor_type_counts":{}}
out["tensor_type_counts"]=dict(collections.Counter(str(y["type"]) for y in items.values()))
out["expert_candidates"]=[{"name":n,"dims":v["dims"],"type":v["type"],"offset":v["offset"]} for n,v in items.items() if "ffn_gate_exps" in n or "ffn_up_exps" in n or "ffn_down_exps" in n][:12]
out["router_candidates"]=[{"name":n,"dims":v["dims"],"type":v["type"],"offset":v["offset"]} for n,v in items.items() if "ffn_gate_inp" in n][:3]
out["first_names"]=list(items)[:22]
print(json.dumps(out),flush=True)
