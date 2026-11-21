"""Compare QIN BPE against installed independent tokenizers, no model forward."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qin.gguf_tokenizer import Qwen35GGUFTokenizer, QWEN35_PRETOKEN_PATTERN


def main():
    if "--unit-tests" in sys.argv:
        import pytest
        status = pytest.main([str(Path(__file__).resolve().parents[1] / "tests" / "test_gguf_tokenizer.py"), "-q"])
        if status:
            raise SystemExit(status)
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    start = time.perf_counter()
    native = Qwen35GGUFTokenizer()
    merges = [tuple(pair.split(" ")) for pair in native.metadata["tokenizer.ggml.merges"]]
    corpus = [
        "", " المط", "ال", "Hello, world!", "QIN memory inference", "17 * 19 = 323",
        "\n\n  tabs\tand  spaces\r\n", "I'm WE'RE she'd they've I'LL",
        "العَرَبِيَّة والمطر", "café cafe\u0301", "你好，世界！", "नमस्ते दुनिया",
        "🙂👨‍👩‍👧‍👦🚀", "a\u200bb\u200dc", "\x00\x01\x7f", "12345678901234567890",
        "def f(x):\n    return x + 1\n", "<think>abc</think>", "<|im_start|>user\nHi<|im_end|>",
        "literal \\n and real\nnewline", "   trailing spaces   ", "\r\n\r\n", "\u00a0\u2028\u2029",
    ]
    rng = random.Random(7135)
    alphabet = "abcd ABCD0123456789!'\n\r\t" + "é\u0301中文العربية🙂\u200d"
    corpus += ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 100))) for _ in range(64)]
    corpus.append(native.chat_prompt([{"role": "user", "content": "Hello\nworld"}]))
    checks = 0
    fingerprints = hashlib.sha256()
    for parse_special in (False, True):
        oracle = Tokenizer(models.BPE(vocab=native.token_to_id, merges=merges))
        oracle.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(QWEN35_PRETOKEN_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        oracle.decoder = decoders.ByteLevel()
        added = [AddedToken(token, special=True, normalized=False)
                 for token, token_id in native.special_ids.items()
                 if parse_special or native.token_types[token_id] == 4]
        oracle.add_special_tokens(added)
        for text in corpus:
            actual = native.encode(text, parse_special=parse_special)
            expected = oracle.encode(text, add_special_tokens=False).ids
            if actual != expected:
                raise AssertionError(json.dumps({"text": text, "parse_special": parse_special,
                    "native": actual, "reference": expected}, ensure_ascii=True))
            if native.decode_bytes(actual) != text.encode("utf-8"):
                raise AssertionError("UTF-8 byte roundtrip failed")
            fingerprints.update(json.dumps(actual, separators=(",", ":")).encode())
            checks += 1
    assert native.encode(" المط") == [151644]
    result = {
        "model": "huihui_ai/Qwen3.8-abliterated:27b", "pretokenizer": "qwen35",
        "independent_reference": "installed Hugging Face tokenizers BPE implementation",
        "reference_tables": "exact same GGUF vocabulary/merges; official qwen35 regex",
        "cases": checks, "all_token_ids_equal": True, "all_utf8_bytes_roundtrip": True,
        "known_input_token_id": native.encode(" المط"), "metadata_bytes": native.metadata["_metadata_end"],
        "token_sequences_sha256": fingerprints.hexdigest(),
        "chat_template_sha256": hashlib.sha256(native.chat_template.encode()).hexdigest(),
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "weight_tensors_read": False, "model_forward_executed": False,
    }
    print(json.dumps(result, indent=2), flush=True)
    if "--output" in sys.argv:
        name = sys.argv[sys.argv.index("--output") + 1]
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError("output must be a JSON basename")
        out = Path(__file__).resolve().parent / "results" / name
        if out.exists():
            raise FileExistsError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
