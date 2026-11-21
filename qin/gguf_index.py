"""Bounded metadata-only GGUF reader for QIN model identification.

Does not decode transformer weights or implement Qwen4Exp inference.
"""
from __future__ import annotations
from pathlib import Path
import math
import struct

# GGUF key-value primitive sizes.
_SCALARS={0:("B",1),1:("b",1),2:("H",2),3:("h",2),
          4:("I",4),5:("i",4),6:("f",4),7:("?",1),
          10:("Q",8),11:("q",8),12:("d",8)}
# GGML quant types mapped to block entries and bytes. Unknown types fail
# closed on completeness rather than assuming valid data spans.
_GGML={0:(1,4),1:(1,2),2:(32,18),3:(32,20),
       6:(32,22),7:(32,24),8:(32,34),9:(32,36),
       10:(256,84),11:(256,110),12:(256,144),
       13:(256,176),14:(256,210),15:(256,292),
       16:(256,66),17:(256,74),18:(256,98),
       19:(256,50),20:(32,18),21:(256,110),22:(256,82),
       23:(256,136),24:(1,1),25:(1,2),26:(1,4),
       27:(1,8),28:(1,8),30:(1,2)}
_MAX_METADATA=128*1024*1024
_MAX_TENSORS=100_000

def inspect_gguf_header(path: str | Path)->dict:
    p=Path(path)
    file_bytes=p.stat().st_size
    if file_bytes<24:
        raise ValueError("file too small for GGUF")
    with p.open("rb") as f:
        if f.read(4)!=b"GGUF":
            raise ValueError("GGUF magic mismatch")
        def raw(n):
            if n<0 or n>_MAX_METADATA or f.tell()+n>file_bytes:
                raise ValueError("GGUF metadata exceeds bounds")
            data=f.read(n)
            if len(data)!=n:
                raise ValueError("GGUF metadata truncated")
            return data
        def val(fmt):
            return struct.unpack("<"+fmt,raw(struct.calcsize("<"+fmt)))[0]
        def string(decode=False):
            n=val("Q")
            if n>32*1024*1024:raise ValueError("GGUF string exceeds cap")
            if decode:return raw(n).decode("utf-8","replace")
            raw(n)
        def skip(kind):
            if kind==8:
                string()
            elif kind==9:
                subtype=val("I")
                length=val("Q")
                if length>1_000_000:raise ValueError("GGUF metadata array exceeds cap")
                if subtype in _SCALARS:
                    raw(length*_SCALARS[subtype][1])
                elif subtype==8:
                    for _ in range(length):string()
                else:
                    raise ValueError("unsupported nested GGUF metadata array")
            elif kind in _SCALARS:
                raw(_SCALARS[kind][1])
            else:
                raise ValueError("unrecognized GGUF metadata type")
        version=val("I")
        n_tensors=val("Q")
        n_fields=val("Q")
        if version not in (2,3) or n_tensors>_MAX_TENSORS or n_fields>100_000:
            raise ValueError("GGUF metadata count/version outside bounds")
        metadata={}
        alignment=32
        for _ in range(n_fields):
            key=string(True)
            t=val("I")
            retain=(key in ("general.architecture","general.name","general.alignment",
                            "split.count","split.no","split.tensors.count") or
                    key.endswith(".expert_count") or
                    key.endswith(".block_count"))
            if t==8 and retain:
                metadata[key]=string(True)
            elif t in _SCALARS and retain:
                metadata[key]=val(_SCALARS[t][0])
            else:
                skip(t)
            if f.tell()>_MAX_METADATA:
                raise ValueError("GGUF header scan exceeded cap")
        alignment=metadata.get("general.alignment",32)
        if type(alignment)!=int or alignment<1 or alignment>4096 or alignment&(alignment-1):
            raise ValueError("invalid GGUF tensor alignment")
        tensor_spans=[]
        elements=0
        for _ in range(n_tensors):
            name=string(True)
            ndim=val("I")
            if not 1<=ndim<=8:raise ValueError("GGUF tensor rank invalid")
            dims=[val("Q") for _ in range(ndim)]
            if any(d<1 or d>1_000_000_000 for d in dims):
                raise ValueError("GGUF tensor dimension invalid")
            tensor_type=val("I")
            offset=val("Q")
            count=math.prod(dims)
            elements+=count
            block=_GGML.get(tensor_type)
            needed=(count//block[0]*block[1]) if block and count%block[0]==0 else None
            tensor_spans.append((name,offset,needed))
            if f.tell()>_MAX_METADATA:raise ValueError("GGUF tensor catalog exceeded metadata cap")
        data_start=(f.tell()+alignment-1)//alignment*alignment
        complete=all(
            needed is not None and data_start+offset+needed<=file_bytes
            for _,offset,needed in tensor_spans
        )
        return {
            "version":version,
            "architecture":metadata.get("general.architecture"),
            "model_name":metadata.get("general.name"),
            "tensor_count":n_tensors,
            "tensor_elements":elements,
            "tensor_data_start":data_start,
            "file_bytes":file_bytes,
            "all_declared_tensor_spans_fit":complete,
            "metadata":metadata,
            "sample_tensor_names":[name for name,_,_ in tensor_spans[:8]],
            "weights_decoded":False,
        }
