"""QIN exact-model transfer and bounded native GGUF matrix tests.

Fixtures are entirely synthetic. No pretrained weights, model downloads, or
writes outside QIN's test directory are needed.
"""
from __future__ import annotations
import hashlib
import struct
import numpy as np
import pytest
torch=pytest.importorskip("torch")

from qin.gguf_matrix import GGUFMatrixRows
from qin.gguf_native import GGUFWeightError
from qin.qwen35_checkpoint import (
    inspect_staging,STAGING_ROOT,EXPECTED_BLOB_DIGESTS,
    Qwen35CheckpointError,
)

def _s(value):
    value=value.encode("utf-8")
    return struct.pack("<Q",len(value))+value

def synthetic_qwen35_gguf(*,data_byte=0x21,architecture="qwen35"):
    # One 256x2 Q4_K projection (two 144-byte compressed rows).
    b=b"GGUF"+struct.pack("<IQQ",3,1,2)
    b+=_s("general.architecture")+struct.pack("<I",8)+_s(architecture)
    b+=_s("general.alignment")+struct.pack("<II",4,32)
    b+=_s("blk.0.ffn_up.weight")
    b+=struct.pack("<IQQIQ",2,256,2,12,0)
    b+=bytes((-len(b))%32)
    q4block=lambda b0:struct.pack("<e",.5)+struct.pack("<e",0.)+bytes([1]*12)+bytes([b0]*128)
    return b+q4block(data_byte)+q4block(0x42)

def _save_named_sha256(parent,blob):
    sha=hashlib.sha256(blob).hexdigest()
    (parent/("sha256-"+sha)).write_bytes(blob)
    return sha

def test_staging_missing_model_is_an_explicit_blocker(tmp_path):
    result=inspect_staging(tmp_path)
    assert not result["model_gguf_indices_ready"]
    assert result["language_generation_ready"] is None
    assert result["live_runtime_checked"] is False
    assert "WAITING_FOR_EXACT_MODEL_BLOBS" in result["reasons"]
    assert len(result["files"])==2

def test_exact_staged_blobs_are_hashed_and_indexed(tmp_path):
    a=synthetic_qwen35_gguf(data_byte=0x21)
    b=synthetic_qwen35_gguf(data_byte=0x31)
    hashes=(_save_named_sha256(tmp_path,a),_save_named_sha256(tmp_path,b))
    report=inspect_staging(tmp_path,verify_sha256=True,digests=hashes)
    assert report["all_expected_model_files_present"]
    assert report["model_gguf_indices_ready"]
    assert report["full_blob_hashes_verified"]
    assert report["declared_total_tensor_elements"]==1024
    assert all(x["all_spans_present"] for x in report["files"])
    assert report["expected_architecture_present"]
    assert report["language_generation_ready"] is None
    assert report["full_qwen35_decoder_ready"] is None
    assert report["full_qwen35_decoder_implemented"] is True
    assert report["memory_inference_implemented"] is True
    assert report["live_runtime_checked"] is False
    assert report["live_runtime_ready"] is None
    assert "LIVE_RUNTIME_READINESS_NOT_CHECKED" in report["reasons"]

def test_missing_partial_is_not_treated_as_verified(tmp_path):
    digest=EXPECTED_BLOB_DIGESTS[0]
    (tmp_path/("sha256-"+digest+".qin-partial")).write_bytes(b"unfinished")
    report=inspect_staging(tmp_path)
    assert not report["model_gguf_indices_ready"]
    assert report["files"][0]["warning"]=="COPY_INCOMPLETE_OR_UNVERIFIED"

def test_full_digest_mismatch_is_rejected(tmp_path):
    raw=synthetic_qwen35_gguf()
    h=hashlib.sha256(raw).hexdigest()
    wrong="f"*64
    (tmp_path/("sha256-"+wrong)).write_bytes(raw)
    report=inspect_staging(tmp_path,verify_sha256=True,digests=(wrong,))
    assert not report["model_gguf_indices_ready"]
    assert not report["full_blob_hashes_verified"]
    assert report["files"][0]["warning"]=="FULL_SHA256_MISMATCH"

def test_unsupported_architecture_is_not_qwen35(tmp_path):
    raw=synthetic_qwen35_gguf(architecture="qwen3moe")
    digest=_save_named_sha256(tmp_path,raw)
    result=inspect_staging(tmp_path,verify_sha256=True,digests=(digest,))
    assert not result["model_gguf_indices_ready"]
    assert not result["expected_architecture_present"]

def test_selected_q4_k_matrix_rows_and_native_matvec(tmp_path):
    p=tmp_path/"test.gguf"
    p.write_bytes(synthetic_qwen35_gguf())
    view=GGUFMatrixRows(p,architecture="qwen35")
    name="blk.0.ffn_up.weight"
    info=view.tensor_info(name)
    assert info["input_width"]==256
    assert info["output_width"]==2
    assert info["row_bytes"]==144
    rows=view.rows(name,0,2)
    assert rows.shape==(2,256)
    assert rows.dtype==np.float32
    # q4 low 1, high 2; expected 0.5 and 1 in 32-value sections.
    np.testing.assert_allclose(rows[0,:32],np.full(32,.5,dtype=np.float32))
    np.testing.assert_allclose(rows[0,32:64],np.ones(32,dtype=np.float32))
    vec=torch.linspace(0,1,256,dtype=torch.float32)
    expected=torch.from_numpy(rows)@vec
    out=view.matvec_rows(name,vec,start=0,count=2)
    torch.testing.assert_close(out,expected,rtol=1e-6,atol=1e-6)
    assert "blk.0.ffn_up.weight" in view.available()

def test_matrix_read_is_bounded_and_cannot_go_outside_data(tmp_path):
    p=tmp_path/"test.gguf"
    p.write_bytes(synthetic_qwen35_gguf())
    view=GGUFMatrixRows(p,architecture="qwen35")
    with pytest.raises(GGUFWeightError):view.rows("blk.0.ffn_up.weight",-1,1)
    with pytest.raises(GGUFWeightError):view.rows("blk.0.ffn_up.weight",1,2)
    with pytest.raises(GGUFWeightError):view.rows("blk.0.ffn_up.weight",0,100)
    with pytest.raises(GGUFWeightError):view.matvec_rows(
        "blk.0.ffn_up.weight",torch.zeros(24))

def test_checkpoint_path_defaults_to_B_approved_root():
    assert str(STAGING_ROOT).lower().startswith("b:")
    assert "QIN_MODEL_STAGING" in str(STAGING_ROOT)

