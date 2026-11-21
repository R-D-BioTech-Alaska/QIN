"""Real pretrained Qwen3.8 SubBit feasibility gate.

Read-only sample of bounded real Q4_K/Q6_K projection windows from the
actual staged 27.32B model. Compare tensor-train ranks against numerical
reconstruction and held-out activation error. No model modification,
no pretrained weights or raw tensor values are written to reports.
"""
from __future__ import annotations
import json,sys,time,statistics,random
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from qin.subbit import compress_dense_mpo
from qin.gguf_matrix import GGUFMatrixRows
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS

SAMPLES=(
    ("blk.0.attn_gate.weight",0,0),
    ("blk.0.ffn_down.weight",128,1024),
    ("blk.3.attn_q.weight",256,512),
    ("blk.3.attn_v.weight",64,896),
    ("blk.63.ffn_gate.weight",400,2048),
    ("blk.63.attn_output.weight",128,1100),
)
RANKS=(1,2,4,8,16)
def main():
    torch.set_num_threads(4)
    view=GGUFMatrixRows(
        STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0]),architecture="qwen35")
    results=[]
    for i,(name,row_start,col_start) in enumerate(SAMPLES):
        tensor=view.tensor_info(name)
        if tensor["input_width"]<col_start+256 or tensor["output_width"]<row_start+256:
            raise AssertionError("real Qwen3.8 sampled tensor too small")
        # Some Qwen3.8 FFN down matrices have 17,408 input elements:
        # read 64 rows at a time to honor the decoder's 16 MiB window cap.
        patch=np.concatenate([
            view.rows(name,row_start+offset,min(64,256-offset))[
                :,col_start:col_start+256
            ].copy()
            for offset in range(0,256,64)
        ],axis=0)
        source=torch.from_numpy(patch).to(torch.float64)
        torch.manual_seed(3500+i)
        random_vectors=torch.randn(128,256,dtype=torch.float64)
        truth=random_vectors@source.T
        for rank in RANKS:
            start=time.perf_counter()
            op,receipt=compress_dense_mpo(source,max_rank=rank,
                tolerance=1.e-7,allow_lossy=True,max_bits=8)
            predicted=op.matvec(random_vectors)
            relative_output_error=float(torch.linalg.vector_norm(predicted-truth)/
                        torch.linalg.vector_norm(truth).clamp(min=1.e-12))
            record={
                "tensor":name,
                "layer":int(name.split(".")[1]),
                "gguf_type":tensor["ggml_type"],
                "crop_shape":[256,256],"rank_cap":rank,
                "original_window_scalars":256*256,
                "stored_core_scalars":int(op.stored_scalars),
                "scalar_reduction_ratio":round(256*256/op.stored_scalars,4),
                "weight_relative_l2_error":round(float(receipt["relative_l2_error"]),8),
                "heldout_vector_relative_l2_error":round(relative_output_error,8),
                "elapsed_sec":round(time.perf_counter()-start,3),
                "minimum_95pct_weight_fidelity_met":float(receipt["relative_l2_error"])<=.05,
                "beats_4_bit_original_storage_at_fp32_core_precision":op.raw_core_bytes<(256*256/2),
            }
            results.append(record)
            print("REAL_WEIGHT "+json.dumps({k:record[k] for k in (
                 "tensor","rank_cap","stored_core_scalars","scalar_reduction_ratio",
                 "weight_relative_l2_error","heldout_vector_relative_l2_error",
                 "elapsed_sec")}),flush=True)
    summary=[]
    for rank in RANKS:
        cases=[r for r in results if r["rank_cap"]==rank]
        summary.append({
            "rank_cap":rank,
            "tensors":len(cases),
            "median_weight_rel_error":round(statistics.median(r["weight_relative_l2_error"] for r in cases),6),
            "median_heldout_output_rel_error":round(statistics.median(r["heldout_vector_relative_l2_error"] for r in cases),6),
            "median_scalar_reduction":round(statistics.median(r["scalar_reduction_ratio"] for r in cases),4),
            "samples_under_5pct_weight_error":sum(r["minimum_95pct_weight_fidelity_met"] for r in cases),
            "samples_beating_original_4bit":sum(r["beats_4_bit_original_storage_at_fp32_core_precision"] for r in cases),
        })
    report={
        "schema":"qin.real_qwen38_abliterated_subbit_fidelity.v1",
        "model":"huihui_ai/Qwen3.8-abliterated:27b",
        "architecture":"qwen35",
        "real_staged_original_gguf_weights":True,
        "read_only":True,"downloaded":False,
        "samples_are_256x256_crops_not_whole_tensors":True,
        "pretrained_values_in_report":False,
        "heldout_activation_vectors_per_sample":128,
        "subbit_neural_quality_verified":False,
        "summary":summary,"samples":results,
    }
    p=Path(__file__).resolve().parent/"results"/"qwen38_real_weight_subbit_fidelity_20261120.json"
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(report,indent=2),encoding="utf8")
    print("SUMMARY "+json.dumps(summary),flush=True)
    print("RESULT_PATH "+str(p),flush=True)
if __name__=="__main__":main()
