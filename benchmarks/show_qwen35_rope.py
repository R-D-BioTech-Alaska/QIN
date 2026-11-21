import json,urllib.request
req=urllib.request.Request("http://127.0.0.1:11434/api/show",json.dumps({"model":"huihui_ai/Qwen3.8-abliterated:27b"}).encode(),{"Content-Type":"application/json"})
with urllib.request.urlopen(req,timeout=10) as r:obj=json.load(r)
print(json.dumps({k:v for k,v in obj["model_info"].items() if "rope" in k.lower() or "attention" in k.lower()},indent=2))
