"""Test direct GGUF GPT2 byte alphabet and token label decoding."""
from qin.gguf_token_labels import token_string_to_bytes
from qin.gguf_tokenizer_index import inspect_token_ids
import pytest
from pathlib import Path
import struct

def test_qwen_gpt2_byte_unescape():
    assert token_string_to_bytes("Ġhello")==b" hello"
    assert token_string_to_bytes("hello")==b"hello"
    assert token_string_to_bytes("Ċ")==b"\n"
    assert token_string_to_bytes("<|im_start|>")==b"<|im_start|>"

def test_selected_gguf_vocab_retrieval_fixture(tmp_path):
    def string(s):
        b=s.encode("utf8")
        return struct.pack("<Q",len(b))+b
    body=b"GGUF"+struct.pack("<IQQ",3,0,3)
    body+=string("tokenizer.ggml.model")+struct.pack("<I",8)+string("gpt2")
    body+=string("tokenizer.ggml.tokens")+struct.pack("<IIQ",9,8,3)
    body+=string("!") + string("Ġhello") + string("<|im_start|>")
    body+=string("tokenizer.ggml.eos_token_id")+struct.pack("<II",4,2)
    path=tmp_path/"tiny.gguf"
    path.write_bytes(body)
    info=inspect_token_ids(path,[0,1,2,4])
    assert info["vocab_size"]==3
    assert info["requested_token_strings"]=={
        "0":"!","1":"Ġhello","2":"<|im_start|>","4":None
    }
    assert info["metadata"]["tokenizer.ggml.eos_token_id"]==2
    with pytest.raises(ValueError):
        inspect_token_ids(path,[-1])
