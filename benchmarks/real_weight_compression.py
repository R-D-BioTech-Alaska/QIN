"""Read-only QIN compression probe on real Brain-trained weights.

Supply a private checkpoint locally; never uploads its contents.
Output contains only aggregate numerical fidelity and matrix shapes.
No extra packages beyond QIN test dependencies.
"""
from __future__ import annotations
import argparse,datetime as dt,json,math,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from qin.subbit import compress_dense_mpo

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True,help="Read-only local torch checkpoint path")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    checkpoint=Path(args.checkpoint)
    if not checkpoint.is_file() or checkpoint.suffix!=".pt":
        raise ValueError("an existing .pt read-only local checkpoint is required")
    torch.set_num_threads(4)
    model=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
    if not isinstance(model,dict) or "active_prompt_state_dict" not in model:
        raise ValueError("checkpoint does not expose recognized Brain state dict")
    state=model["active_prompt_state_dict"]
    if not isinstance(state,dict):raise ValueError("Brain state dict is invalid")
    crops=[
        ("prompt_projection.weight",0,0),
        ("prompt_projection.weight",160,208),
        ("prompt_gate.weight",96,128),
        ("prompt_gate.weight",448,384),
        ("decoder.weight_hh_l0",128,144),
        ("decoder.weight_hh_l0",1120,448),
    ]
    seeds=1305
    torch.manual_seed(seeds)
    results=[]
    for name,ro,co in crops:
        source=state.get(name)
        if not isinstance(source,torch.Tensor) or source.ndim!=2 or source.shape[0]<ro+32 or source.shape[1]<co+32:
            raise ValueError("Brain tensor shape does not support selected crop")
        patch=source[ro:ro+32,co:co+32].detach().to(torch.float64).clone()
        if not torch.isfinite(patch).all() or float(torch.linalg.vector_norm(patch))==0.:
            raise ValueError("empty or nonfinite model-weight crop")
        x=torch.randn(128,32,dtype=torch.float64)
        baseline=x@patch.T
        for rank in (1,2,4,8,16):
            start=time.perf_counter()
            op,receipt=compress_dense_mpo(patch,max_rank=rank,tolerance=1e-8,allow_lossy=True,max_bits=5)
            estimated=op.matvec(x)
            output_error=float(torch.linalg.vector_norm(estimated-baseline)/
                               torch.linalg.vector_norm(baseline).clamp(min=1.e-12))
            rec={"weight_name":name,"crop_row":ro,"crop_column":co,
                 "rank_cap":rank,
                 "source_rows":32,"source_cols":32,
                 "stored_core_scalars":op.stored_scalars,
                 "stored_core_bytes":op.raw_core_bytes,
                 "original_matrix_scalars":1024,
                 "scalar_compression_ratio":round(1024/op.stored_scalars,5),
                 "relative_frobenius_error":round(float(receipt["relative_l2_error"]),8),
                 "heldout_random_vector_output_rel_l2_error":round(output_error,8),
                 "elapsed_seconds":round(time.perf_counter()-start,4)}
            results.append(rec)
            print("MEASURE "+json.dumps({k:rec[k] for k in ("weight_name","crop_row","crop_column","rank_cap","relative_frobenius_error","heldout_random_vector_output_rel_l2_error","scalar_compression_ratio")}),flush=True)
    summary=[]
    for rank in (1,2,4,8,16):
        sub=[r for r in results if r["rank_cap"]==rank]
        summary.append({"rank_cap":rank,
                        "median_weight_relative_error":round(statistics.median(r["relative_frobenius_error"] for r in sub),6),
                        "median_activation_relative_error":round(statistics.median(r["heldout_random_vector_output_rel_l2_error"] for r in sub),6),
                        "scalar_compression_ratio":sub[0]["scalar_compression_ratio"],
                        "crop_count":len(sub)})
    output={
        "schema":"qin.real_neural_weight_compression.v1",
        "source_kind":"locally available experimental Brain cortex state, weights_only read",
        "private_checkpoint_copied":False,
        "private_weight_values_in_report":False,
        "checkpoint_was_modified":False,
        "source_tensor_shapes":[{ "name":n,"shape":list(state[n].shape)} for n in sorted(set(n for n,_,_ in crops))],
        "patch_shape":[32,32],
        "patch_count":len(crops),
        "heldout_random_activation_vectors_per_patch":128,
        "rank_summary":summary,
        "individual_crops":results,
        "limitation":"32x32 crops of an experimental Brain candidate; not a claim about full Brain or Qwen4 language quality."
    }
    dest=Path(args.output)
    if not dest.is_absolute():dest=ROOT/dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(output,indent=2),encoding="utf-8")
    print("SUMMARY "+json.dumps(summary),flush=True)
    print("EVIDENCE_PATH "+str(dest),flush=True)

if __name__=="__main__":
    main()
