"""QIN: actual qwen35 architecture numbers from the locally running checkpoint."""
import urllib.request,json
m="huihui_ai/Qwen3.8-abliterated:27b"
req=urllib.request.Request("http://127.0.0.1:11434/api/show",
    json.dumps({"model":m}).encode(),{"Content-Type":"application/json"})
with urllib.request.urlopen(req,timeout=15) as f:obj=json.load(f)
meta=obj.get("model_info",{})
print(json.dumps({k:v for k,v in meta.items() if k.startswith("qwen35.") or k in ("general.parameter_count","general.size_label","general.type")},sort_keys=True,indent=2))
