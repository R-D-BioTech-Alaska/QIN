"""Read selected model metadata through local Ollama; never run inference."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qin.qwen38_reference import MODEL_ID, _request_json

shown = _request_json("/api/show", {"model": MODEL_ID}, timeout=35.0)
metadata = shown.get("model_info", {})
assert metadata.get("general.architecture") == "qwen35"
assert metadata.get("qwen35.embedding_length") == 5120
assert metadata.get("qwen35.block_count") == 65
key = "qwen35.attention.scale"
print(json.dumps({
    "source": "local Ollama /api/show model_info", "model": MODEL_ID,
    "inference_requested": False, "attention_scale_present": key in metadata,
    "attention_scale": metadata.get(key),
    "attention_and_rope_metadata": {
        k: v for k, v in metadata.items()
        if k.startswith("qwen35.") and (".attention." in k or ".rope." in k)
    },
    "all_scale_metadata": {k: v for k, v in metadata.items() if "scale" in k.lower()},
}, ensure_ascii=True, indent=2), flush=True)
