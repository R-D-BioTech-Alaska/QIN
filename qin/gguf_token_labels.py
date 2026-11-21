"""Native QIN GGUF GPT-2-byte-token decoding for exact output token labels.

This resolves Qwen3.8's GGUF tokenizer vocabulary IDs without calling
Ollama, Hugging Face tokenizers, or the original model runtime.

Note: decoder does not yet implement BPE segmentation of arbitrary input
text or ChatML prompt formatting, so this is a readout/inspection component.
"""
from __future__ import annotations
from pathlib import Path
from .gguf_tokenizer_index import inspect_token_ids,GGUFTokenizerIndexError

def _decode_table():
    # GPT-2 reversible byte-to-visible-Unicode alphabet.
    bytes_allowed=(
        list(range(ord("!"),ord("~")+1))+
        list(range(ord("¡"),ord("¬")+1))+
        list(range(ord("®"),ord("ÿ")+1))
    )
    chars=bytes_allowed[:]
    extra=0
    for byte in range(256):
        if byte not in bytes_allowed:
            bytes_allowed.append(byte)
            chars.append(256+extra)
            extra+=1
    return {chr(c):b for b,c in zip(bytes_allowed,chars)}

_DECODE=_decode_table()

def token_string_to_bytes(raw):
    if not isinstance(raw,str):
        raise GGUFTokenizerIndexError("token must be text")
    if raw.startswith("<|") and raw.endswith("|>"):
        return raw.encode("utf-8")
    try:
        return bytes(_DECODE[c] for c in raw)
    except KeyError as exc:
        raise GGUFTokenizerIndexError("non-GPT2-vocab character in GGUF token") from exc

def token_id_labels(checkpoint,ids):
    raw=inspect_token_ids(checkpoint,ids)
    return {
        "vocab_size":raw["vocab_size"],
        "metadata":raw["metadata"],
        "tokens":{
            key:{
                "gguf_token":value,
                "decoded_utf8":(
                    token_string_to_bytes(value).decode("utf-8","replace")
                    if value is not None else None
                )
            }
            for key,value in raw["requested_token_strings"].items()
        }
    }
