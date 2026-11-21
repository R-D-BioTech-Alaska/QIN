"""Ensure QIN only stages the exact two selected model blobs.

This test prevents accidental whole-model-store recursive copies.
"""
from pathlib import Path
from qin.qwen35_checkpoint import EXPECTED_BLOB_DIGESTS,STAGING_ROOT

def test_transfer_script_never_copies_whole_model_store():
    path=Path(__file__).resolve().parents[1]/"scripts"/"COPY_QWEN38_TO_QIN_STAGING.ps1"
    s=path.read_text(encoding="utf-8")
    assert "$sourceRoot = 'I:\\AI\\Q3_K-GGUF\\blobs'" in s
    assert "$destinationRoot = 'B:\\QELM-Training\\Brain\\QIN_MODEL_STAGING\\Qwen38Abliterated'" in s
    for hash_id in EXPECTED_BLOB_DIGESTS:
        assert s.count(hash_id)==1
    assert s.count("Copy-Item ")==1
    assert "Copy-Item -LiteralPath $item.source -Destination $tmp" in s
    assert "-Recurse" not in s
    assert "Move-Item -LiteralPath $tmp -Destination $item.target" in s
    assert "Move-Item -LiteralPath $item.source" not in s
    assert str(STAGING_ROOT).lower().startswith("b:")
