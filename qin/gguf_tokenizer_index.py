"""Original QIN bounded GGUF tokenizer-vocabulary inspector.

This is a metadata-only identifier reader, not a BPE encoder or inference
engine. It can resolve specified token IDs to their stored GGUF token bytes
without loading or copying the complete 27B checkpoint into memory.
"""
from __future__ import annotations
from pathlib import Path
import struct

class GGUFTokenizerIndexError(ValueError):pass

_TYPE_FMT={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}

def inspect_token_ids(path,ids):
    """Extract only requested vocab entries and selected tokenizer metadata."""
    p=Path(path)
    ids=tuple(ids)
    if any(type(x)!=int or x<0 or x>1_000_000 for x in ids) or len(ids)>2048:
        raise GGUFTokenizerIndexError("invalid bounded token ID selection")
    if not p.is_file():raise GGUFTokenizerIndexError("GGUF not found")
    selected=set(ids)
    values={}
    metadata={}
    with p.open("rb") as f:
        def read(n):
            if n<0 or n>16*1024*1024:raise GGUFTokenizerIndexError("invalid GGUF metadata slice")
            b=f.read(n)
            if len(b)!=n:raise GGUFTokenizerIndexError("truncated GGUF metadata")
            return b
        def unpack(fmt):
            return struct.unpack("<"+fmt,read(struct.calcsize("<"+fmt)))[0]
        def string(get=False):
            count=unpack("Q")
            if count>16*1024*1024:raise GGUFTokenizerIndexError("oversized string")
            if get:return read(count).decode("utf-8","replace")
            f.seek(count,1)
        def scalar(typ):
            fmt=_TYPE_FMT.get(typ)
            if fmt is None:raise GGUFTokenizerIndexError("unsupported metadata scalar type")
            return unpack(fmt)
        def skip(typ):
            if typ==8:
                string(False)
            elif typ==9:
                subtype=unpack("I")
                count=unpack("Q")
                if count>1_000_000:raise GGUFTokenizerIndexError("too many array items")
                if subtype in _TYPE_FMT:
                    f.seek(struct.calcsize("<"+_TYPE_FMT[subtype])*count,1)
                elif subtype==8:
                    for _ in range(count):string(False)
                else:raise GGUFTokenizerIndexError("nested GGUF array unsupported")
            else:scalar(typ)
        if read(4)!=b"GGUF":
            raise GGUFTokenizerIndexError("not GGUF")
        version,tensors,items=unpack("I"),unpack("Q"),unpack("Q")
        if version not in (2,3) or tensors>100_000 or items>100_000:
            raise GGUFTokenizerIndexError("unsupported GGUF header")
        count_tokens=None
        for _ in range(items):
            key=string(True)
            typ=unpack("I")
            if key=="tokenizer.ggml.tokens":
                if typ!=9:raise GGUFTokenizerIndexError("token vocabulary must be array")
                subtype=unpack("I")
                size=unpack("Q")
                if subtype!=8 or size>1_000_000:
                    raise GGUFTokenizerIndexError("invalid token vocab array")
                count_tokens=size
                for index in range(size):
                    item=string(index in selected)
                    if index in selected:values[index]=item
            elif key in ("tokenizer.ggml.model","tokenizer.ggml.pre") and typ==8:
                metadata[key]=string(True)
            elif key=="tokenizer.chat_template" and typ==8:
                # Human-readable template can be very long; no need to
                # propagate it into compact weight-execution receipts.
                string(False)
            elif key in ("tokenizer.ggml.bos_token_id","tokenizer.ggml.eos_token_id",
                         "tokenizer.ggml.unknown_token_id","tokenizer.ggml.padding_token_id") and typ in _TYPE_FMT:
                metadata[key]=scalar(typ)
            else:skip(typ)
            if f.tell()>256*1024*1024:
                raise GGUFTokenizerIndexError("metadata region exceeds 256MiB bound")
    return {
        "vocab_size":count_tokens,
        "requested_token_strings":{str(i):values.get(i) for i in ids},
        "metadata":metadata,
        "weights_read":False,
        "weight_bytes_copied":0,
    }
