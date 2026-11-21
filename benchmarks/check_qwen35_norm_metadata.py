import json,urllib.request
req=urllib.request.Request("http://127.0.0.1:11434/api/show",json.dumps({"model":"huihui_ai/Qwen3.8-abliterated:27b"}).encode(),{"Content-Type":"application/json"})
with urllib.request.urlopen(req,timeout=15) as r:o=json.load(r)
m=o.get("model_info",{})
print(json.dumps({k:v for k,v in m.items() if k.endswith("layer_norm_rms_epsilon") or k.endswith("embedding_length") or "activation" in k or k.endswith("head_count") or k.endswith("context_length")},indent=2),flush=True)
