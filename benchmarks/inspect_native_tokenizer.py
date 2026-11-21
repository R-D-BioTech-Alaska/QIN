"""Small read-only GGUF tokenizer/environment probe; no model tensor reads."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qin.gguf_tokenizer import read_tokenizer_metadata
from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS

meta = read_tokenizer_metadata(STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0]))
result = {}
for key, value in meta.items():
    if key == "tokenizer.ggml.tokens":
        result[key] = {"count": len(value), "selected": {str(i): value[i]
            for i in (0, 151644, 30350, 248044, 248045, 248046)}}
    elif key == "tokenizer.ggml.merges":
        result[key] = {"count": len(value), "first": value[:8], "last": value[-3:]}
    elif key == "tokenizer.ggml.token_type":
        from collections import Counter
        result[key] = {"counts": dict(Counter(value)), "specials": [
            {"id": i, "type": t, "token": meta["tokenizer.ggml.tokens"][i]}
            for i, t in enumerate(value) if t in (2, 3, 4)][:100]}
    elif key == "tokenizer.chat_template":
        import hashlib
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        template_info = {"length": len(value), "sha256": hashlib.sha256(value.encode()).hexdigest(),
            "newlines": value.count("\n"), "literal_newlines": value.count("\\n"),
            "first_repr": repr(value[:120])}
        try:
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
            template = env.from_string(value)
            def fail(message):
                raise ValueError(message)
            template_info["simple_render_repr"] = repr(template.render(
                messages=[{"role": "user", "content": "Hello\nworld"}],
                add_generation_prompt=True, enable_thinking=False,
                raise_exception=fail))
        except Exception as exc:
            template_info["render_error"] = str(exc)
        result[key] = template_info
    else:
        result[key] = value
result["available_modules"] = {name: importlib.util.find_spec(name) is not None
    for name in ("regex", "jinja2", "tokenizers", "transformers", "llama_cpp")}
print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)
