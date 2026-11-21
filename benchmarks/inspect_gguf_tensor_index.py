"""Read-only GGUF tensor directory inspector; never maps/loads bulk weights."""
from __future__ import annotations
import collections,json,struct
from pathlib import Path
path=Path(r"N:\Ollama\Models\blobs\sha256-9fddd9b57b678ca9f9f7b07b02c6f7107bc0f8b307e2383a68cf7a513e6ae0f5")
SCALARS={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
NAMES={0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K"}
with path.open("rb") as f:
    def readfmt(fmt):
        size=struct.calcsize(fmt)
        data=f.read(size)
        if len(data)!=size:raise ValueError("truncated GGUF")
        return struct.unpack("<"+fmt,data)[0]
    def string(decode=False):
        n=readfmt("Q")
        if n>100_000_000:raise ValueError("GGUF string exceeds cap")
        if decode:return f.read(n).decode("utf-8","replace")
        f.seek(n,1)
    def skip(t):
        if t==8:return string(False)
        if t==9:
            inner=readfmt("I")
            count=readfmt("Q")
            if count>10_000_000:raise ValueError("GGUF array exceeds cap")
            if inner in SCALARS:
                f.seek(SCALARS[inner]*count,1)
            else:
                for _ in range(count):skip(inner)
            return
        if t in SCALARS:
            f.seek(SCALARS[t],1)
            return
        raise ValueError("unknown GGUF metadata type "+str(t))
    magic=f.read(4)
    assert magic==b"GGUF",magic
    version=readfmt("I")
    count=readfmt("Q")
    keys=readfmt("Q")
    assert count<50000 and keys<10000
    print("HEADER "+json.dumps({"version":version,"tensors":count,"metadata_keys":keys,"bytes":path.stat().st_size}),flush=True)
    for _ in range(keys):
        key=string(True)
        t=readfmt("I")
        if key in {"general.name","general.architecture","general.basename"} and t==8:
            print("METADATA "+json.dumps({key:string(True)}),flush=True)
        elif key in {"general.file_type","general.alignment"} and t in (4,5):
            print("METADATA "+json.dumps({key:readfmt("I")}),flush=True)
        else:skip(t)
    types=collections.Counter()
    info=[]
    for _ in range(count):
        name=string(True)
        ndim=readfmt("I")
        if ndim>8:raise ValueError("GGUF tensor ndim cap")
        shape=[readfmt("Q") for _ in range(ndim)]
        typ=readfmt("I")
        offset=readfmt("Q")
        types[NAMES.get(typ,str(typ))]+=1
        info.append((name,shape,typ,offset))
    print("TYPES "+json.dumps(types),flush=True)
    print("2D_SAMPLE "+json.dumps([{"name":n,"shape":s,"type":NAMES.get(t,str(t)),"offset":o} for n,s,t,o in info if len(s)==2 and s[0]>=32 and s[1]>=32][:45]),flush=True)
    print("UNQUANTIZED_2D "+json.dumps([{"name":n,"shape":s,"type":NAMES.get(t,str(t)),"offset":o} for n,s,t,o in info if len(s)==2 and s[0]>=32 and s[1]>=32 and t in (0,1)][:30]),flush=True)
    print("DATA_START_UNPADDED "+str(f.tell()),flush=True)
