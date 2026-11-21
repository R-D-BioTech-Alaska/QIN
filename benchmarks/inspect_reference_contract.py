"""Read-only sampler and library identity for native/reference comparisons."""
import sys,json,importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.qwen38_reference import _request_json,MODEL_ID
shown=_request_json("/api/show",{"model":MODEL_ID})
out={"ollama_version":_request_json("/api/version"),
     "model":MODEL_ID,"parameters":shown.get("parameters"),
     "capabilities":shown.get("capabilities"),"details":shown.get("details")}
try: out["llama_cpp_python_version"]=importlib.metadata.version("llama-cpp-python")
except importlib.metadata.PackageNotFoundError: out["llama_cpp_python_version"]=None
print(json.dumps(out,ensure_ascii=True,indent=2),flush=True)
