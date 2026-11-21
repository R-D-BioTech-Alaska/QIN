"""Read-only, weights_only inspection of a local Brain candidate checkpoint.

Never writes or publishes checkpoint contents.
"""
import torch,json
from pathlib import Path
path=Path(r"B:\QELM-Training\Brain\brain-quantum-cortex-factor-v1\matched-tiny-transaction-v1\qutrit\brain-real-cortex-candidate.pt")
print("EXISTS "+json.dumps({"exists":path.is_file(),"bytes":path.stat().st_size if path.is_file() else 0}),flush=True)
if not path.is_file():raise SystemExit(1)
try:
    obj=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
except Exception as e:
    print("SAFE_LOAD_FAILED "+repr(e),flush=True)
    raise SystemExit(2)
print("TOP_LEVEL "+str(type(obj)),flush=True)
if not isinstance(obj,dict):
    raise SystemExit(3)
for key,val in list(obj.items())[:35]:
    if isinstance(val,torch.Tensor):
        print("TENSOR "+json.dumps({"name":str(key)[:100],"shape":list(val.shape),"dtype":str(val.dtype)}),flush=True)
    elif isinstance(val,dict):
        items=[]
        for subkey,subval in list(val.items())[:20]:
            if isinstance(subval,torch.Tensor):items.append({"name":str(subkey)[:100],"shape":list(subval.shape),"dtype":str(subval.dtype)})
        print("MAP "+json.dumps({"name":str(key)[:100],"size":len(val),"tensor_examples":items}),flush=True)
    else:
        print("OTHER "+json.dumps({"name":str(key)[:100],"type":str(type(val))}),flush=True)
