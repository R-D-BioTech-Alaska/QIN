"""Native tokenizer contracts independent of a model forward or GPU."""
from __future__ import annotations

import struct
from pathlib import Path

import pytest

from qin.gguf_tokenizer import (
    GGUFTokenizerError, Qwen35GGUFTokenizer, _BYTE_ENCODE, read_tokenizer_metadata,
)


def fixture_metadata(*, merges=()):
    tokens = list(_BYTE_ENCODE)
    for left, right in merges:
        if left + right not in tokens:
            tokens.append(left + right)
    # An available vocab entry must not bypass the declared merge ranks.
    tokens.append("unmerged")
    kinds = [1] * len(tokens)
    tokens.extend(["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>"])
    kinds.extend([3, 3, 3, 4])
    return {
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": kinds,
        "tokenizer.ggml.merges": [a + " " + b for a, b in merges],
        "tokenizer.ggml.bos_token_id": len(tokens) - 4,
        "tokenizer.ggml.eos_token_id": len(tokens) - 2,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.chat_template": (
            "{%- for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}"
            "{%- endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        ),
    }


def test_bpe_rank_precedence_and_overlap_are_stable():
    tok = Qwen35GGUFTokenizer(metadata=fixture_metadata(
        merges=[("b", "c"), ("a", "b"), ("ab", "c"), ("a", "a"), ("aa", "a")] ))
    # bc has lower merge rank, so abc cannot become the available abc token.
    assert tok.encode("abc") == [tok.token_to_id["a"], tok.token_to_id["bc"]]
    assert tok.encode("aaa") == [tok.token_to_id["aaa"]]
    assert tok.encode("unmerged") == [tok.token_to_id[c] for c in "unmerged"]


@pytest.mark.parametrize("text", [
    "", "  Hello\r\nworld\t \n", "العَرَبِيَّة", "cafe\u0301 CAFÉ", "你好🙂",
    "👨‍👩‍👧‍👦\u200b", "\x00\x01\x7f", "123456789", "I'm WE'RE she'd",
])
def test_byte_roundtrip_preserves_unicode_whitespace_and_controls(text):
    tok = Qwen35GGUFTokenizer(metadata=fixture_metadata())
    ids = tok.encode(text)
    assert tok.decode_bytes(ids) == text.encode("utf-8")
    assert tok.decode(ids, errors="strict") == text


def test_multibyte_character_is_decoded_after_joining_tokens():
    tok = Qwen35GGUFTokenizer(metadata=fixture_metadata())
    ids = tok.encode("🙂")
    assert len(ids) == 4
    assert tok.decode(ids, errors="strict") == "🙂"


def test_control_tokens_are_explicit_but_user_defined_tokens_are_retained():
    tok = Qwen35GGUFTokenizer(metadata=fixture_metadata())
    start = tok.token_to_id["<|im_start|>"]
    think = tok.token_to_id["<think>"]
    assert start not in tok.encode("<|im_start|>")
    assert tok.encode("<|im_start|>", parse_special=True) == [start]
    assert tok.encode("<think>") == [think]
    assert tok.decode([start, think]) == "<|im_start|><think>"
    assert tok.decode([start, think], skip_special=True) == ""
    assert tok.encode("", add_special=True) == []
    with pytest.raises(GGUFTokenizerError):
        tok.token_bytes(tok.vocab_size)


def test_chat_uses_stored_template_and_preserves_message_newline():
    tok = Qwen35GGUFTokenizer(metadata=fixture_metadata())
    messages = [{"role": "user", "content": "Hello\nworld"}]
    expected = "<|im_start|>user\nHello\nworld<|im_end|>\n<|im_start|>assistant\n"
    assert tok.chat_prompt(messages) == expected
    assert tok.decode(tok.chat_tokens(messages)) == expected
    with pytest.raises(GGUFTokenizerError, match="text messages"):
        tok.chat_prompt([{"role": "user", "content": [{"image_url": "unsupported"}]}])


def test_different_pretokenizer_is_rejected():
    meta = fixture_metadata()
    meta["tokenizer.ggml.pre"] = "qwen2"
    with pytest.raises(GGUFTokenizerError, match="qwen35"):
        Qwen35GGUFTokenizer(metadata=meta)


def test_metadata_reader_stops_before_tensor_directory(tmp_path):
    def string(value):
        raw = value.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 2)
    body = (string("tokenizer.ggml.model") + struct.pack("<I", 8) + string("gpt2")
            + string("tokenizer.ggml.add_bos_token") + struct.pack("<I?", 7, False))
    path = tmp_path / "metadata.gguf"
    path.write_bytes(header + body + b"UNPARSED_TENSOR_DIRECTORY")
    meta = read_tokenizer_metadata(path)
    assert meta["tokenizer.ggml.model"] == "gpt2"
    assert meta["tokenizer.ggml.add_bos_token"] is False
    assert meta["_metadata_end"] == len(header + body)
    path.write_bytes((header + body)[:-1])
    with pytest.raises(GGUFTokenizerError):
        read_tokenizer_metadata(path)


def test_selected_checkpoint_known_token_and_template_when_available():
    from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
    path = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
    if not path.is_file():
        pytest.skip("owner-selected GGUF is not available in this environment")
    tok = Qwen35GGUFTokenizer(path)
    assert tok.encode(" المط") == [151644]
    assert tok.decode([30350], errors="strict") == "ال"
    assert tok.encode("<|im_start|>", parse_special=True) == [248045]
    assert tok.eos_token_id == 248046
    assert tok.chat_prompt([{"role": "user", "content": "Hello\nworld"}]) == (
        "<|im_start|>user\nHello\nworld<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n")
