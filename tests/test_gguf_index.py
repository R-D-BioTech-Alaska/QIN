"""Fixture-only GGUF index parsing regression tests (no model downloads)."""
import struct
from pathlib import Path
import pytest
from benchmarks.qwen_router_compress import gguf_catalog

def _string(value):
    b=value.encode("utf-8")
    return struct.pack("<Q",len(b))+b

def test_gguf_metadata_and_router_catalog(tmp_path):
    file=tmp_path/"tiny.gguf"
    body=b"GGUF"+struct.pack("<IQQ",3,1,2)
    body+=_string("general.name")+struct.pack("<I",8)+_string("fixture")
    body+=_string("general.alignment")+struct.pack("<I",4)+struct.pack("<I",32)
    body+=_string("blk.0.ffn_gate_inp.weight")
    body+=struct.pack("<IQQIQ",2,2048,128,0,0)
    offset=((len(body)+31)//32)*32
    body+=bytes(offset-len(body))+bytes(32)
    file.write_bytes(body)
    catalog,start,name=gguf_catalog(file)
    assert name=="fixture"
    assert start==offset
    assert catalog["blk.0.ffn_gate_inp.weight"]=={
        "dims":(2048,128),"type":0,"offset":0}

def test_gguf_rejects_invalid_magic(tmp_path):
    file=tmp_path/"bad.gguf"
    file.write_bytes(b"not a gguf")
    with pytest.raises(ValueError):
        gguf_catalog(file)
