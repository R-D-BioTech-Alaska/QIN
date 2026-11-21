"""Read-only local Qwen3.8 embedding probe for QIN structured adapter research.

This is Ollama reference output, not QIN-native inference.
"""
import urllib.request,json,time,sys,math
MODEL="huihui_ai/Qwen3.8-abliterated:27b"
payload={"model":MODEL,"input":[
    "A brown bear walks through the forest.",
    "A grizzly bear moves through the woods.",
    "An electric vehicle needs to charge.",
    "A laptop computer runs a program.",
]}
req=urllib.request.Request("http://127.0.0.1:11434/api/embed",json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
t=time.perf_counter()
try:
 with urllib.request.urlopen(req,timeout=150) as r:obj=json.loads(r.read(4_000_000))
 xs=obj.get("embeddings") or []
 if not xs or any(not isinstance(x,list) or not x for x in xs):raise RuntimeError("empty model embeddings")
 import numpy as np
 m=np.asarray(xs,dtype=np.float64)
 s=m/np.linalg.norm(m,axis=1,keepdims=True).clip(min=1e-12)
 cos=s@s.T
 print("EMBED_PROBE "+json.dumps({"model":MODEL,"engine":"Ollama_reference_only",
    "vectors":len(m),"width":int(m.shape[1]),
    "similar_bears":round(float(cos[0,1]),6),
    "bear_car":round(float(cos[0,2]),6),
    "bear_computer":round(float(cos[0,3]),6),
    "wall_sec":round(time.perf_counter()-t,3),"qin_native":False}),flush=True)
except Exception as ex:
 print("EMBED_UNAVAILABLE "+type(ex).__name__+" "+str(ex)[:350],flush=True)
 raise
