"""Check exact pretrained Qwen3.8 token ID's uniqueness in GGUF vocabulary.

Reads only tokenizer metadata in the staged immutable GGUF, never weights.
"""
import struct,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from qin.gguf_tokenizer_index import inspect_token_ids

p=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
selected=inspect_token_ids(p,[151644])["requested_token_strings"]["151644"]
if not selected:raise RuntimeError("target token missing")
with p.open("rb") as f:
 def read(n):
  b=f.read(n)
  if len(b)!=n:raise ValueError("truncated")
  return b
 def value(fmt):return struct.unpack("<"+fmt,read(struct.calcsize("<"+fmt)))[0]
 def string(return_=False):
  n=value("Q")
  if n>16_000_000:raise ValueError("too long")
  if return_:return read(n).decode("utf-8","replace")
  f.seek(n,1)
 def skip(t):
  if t==8:string()
  elif t==9:
   sub=value("I");count=value("Q")
   if sub==8:
    for i in range(count):string()
   else:
    size={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}.get(sub)
    if size is None or count>1_000_000:
     raise ValueError("unhandled array")
    f.seek(count*size,1)
  else:
   length={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}.get(t)
   if not length:raise ValueError("unknown scalar")
   f.seek(length,1)
 if read(4)!=b"GGUF":raise ValueError("bad magic")
 version,tensors,metadata=value("I"),value("Q"),value("Q")
 hits=[]
 for _ in range(metadata):
  key=string(True);t=value("I")
  if key=="tokenizer.ggml.tokens":
   if t!=9 or value("I")!=8:raise ValueError("wrong token array")
   count=value("Q")
   for n in range(count):
    v=string(True)
    if v==selected:hits.append(n)
   break
  skip(t)
 print("TOKEN_UNIQUENESS "+json.dumps({"target_id":151644,"matches":hits,
       "count":len(hits),"vocab_size":count,"one_token_text":" \\u0627\\u0644\\u0645\\u0637",
       "no_weights_read":True}),flush=True)
