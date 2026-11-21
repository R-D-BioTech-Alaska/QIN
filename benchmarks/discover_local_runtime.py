"""Read-only local runtime discovery for installed abliterated Qwen. No model changes."""
from __future__ import annotations
import json, importlib.util,urllib.request,urllib.error,socket,time
names=["torch","numpy","transformers","tokenizers","sentencepiece","llama_cpp","gguf","safetensors","tiktoken","requests"]
print("PACKAGES",json.dumps({n:bool(importlib.util.find_spec(n)) for n in names}),flush=True)
for path in ("/api/version","/api/tags"):
  try:
    url="http://127.0.0.1:11434"+path
    with urllib.request.urlopen(urllib.request.Request(url,headers={"Accept":"application/json"}),timeout=4) as r:
      data=r.read(9000)
    j=json.loads(data)
    if path=="/api/tags":
      models=j.get("models",[])
      j={"models":[{"name":m.get("name"),"size":m.get("size"),"details":m.get("details")} for m in models[:15]]}
    print("OLLAMA "+path+" "+json.dumps(j)[:8800],flush=True)
  except Exception as e:print("OLLAMA "+path+" ERROR "+type(e).__name__+" "+str(e)[:350],flush=True)
