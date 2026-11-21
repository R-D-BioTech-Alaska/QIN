"""Inspect installed reference architecture source signatures; read-only."""
import importlib.util,inspect,json
import transformers
print("TRANSFORMERS",transformers.__version__)
for name in ("transformers.models.qwen3_5.modeling_qwen3_5","transformers.models.qwen3_5.configuration_qwen3_5","transformers.models.qwen3_next.modeling_qwen3_next"):
  try:
    spec=importlib.util.find_spec(name)
    print("MODULE",name,"available",spec is not None,"file",spec.origin if spec else None)
    if spec and "modeling" in name:
      mod=__import__(name,fromlist=["*"])
      print("CLASSES",[k for k in dir(mod) if any(s in k for s in ("GatedDelta","Attention","RMSNorm"))][:45])
  except Exception as e: print("ERROR",name,type(e).__name__,str(e)[:1000])
