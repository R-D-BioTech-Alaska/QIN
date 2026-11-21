"""Inspect the exact installed Qwen3.8 model through local Ollama and manifests.

No remote requests, no downloads, no model changes. Owner-approved read-only
discovery for QIN. Do not confuse this checkpoint with the Qwen3-Coder MoE.
"""
from __future__ import annotations
import json,urllib.request, pathlib,os
MODEL="huihui_ai/Qwen3.8-abliterated:27b"
def post(path,data,timeout=20):
    req=urllib.request.Request("http://127.0.0.1:11434"+path,json.dumps(data).encode("utf8"),{"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as r:
        return json.loads(r.read(12_000_000))
try:
    data=post("/api/show",{"model":MODEL})
    details=data.get("details",{})
    info=data.get("model_info",{})
    print("OLLAMA_SHOW "+json.dumps({"details":details,"architecture":info.get("general.architecture"),
      "keys":len(info),"fields":{k:info[k] for k in sorted(info)
        if k in ("general.architecture","general.basename","general.name","general.file_type")
        or k.endswith((".block_count",".embedding_length",".attention.head_count",".expert_count",".context_length"))},
      "modelinfo_top":list(info)[:20],"modelfile_header":data.get("modelfile","")[:1800]})[:13000],flush=True)
except Exception as ex:
    print("SHOW_ERROR "+repr(ex),flush=True)
root=pathlib.Path("N:/Ollama/Models/manifests")
for p in root.rglob("*"):
    if p.is_file() and ("qwen3.8-abliterated" in str(p).lower() or "qwen38" in str(p).lower()):
        try:
            m=json.loads(p.read_text(encoding="utf-8"))
            print("FOUND_MANIFEST "+json.dumps({"path":str(p),"config":m.get("config"),"layers":m.get("layers"),"schemaVersion":m.get("schemaVersion")})[:6500],flush=True)
        except Exception as ex:print("MANIFEST_ERR "+repr(ex),flush=True)
