"""QIN: read-only compression of actual pretrained Qwen-MoE FP32 router weights.

GGUF tensor data is never modified or copied. Only aggregate diagnostics
are emitted; no model weights, token data or model outputs enter the report.

Usage:
  python benchmarks/qwen_router_compress.py --gguf "N:/Ollama/Models/blobs/..." \
    --out benchmarks/results/qwen_router_weight_compression.json
"""
from __future__ import annotations
import argparse,collections,json,math,re,statistics,struct,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from qin.subbit import compress_dense_mpo

TYPES={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def gguf_catalog(path):
    with path.open("rb") as f:
        def val(fmt):
            n=struct.calcsize("<"+fmt)
            b=f.read(n)
            if len(b)!=n:raise ValueError("truncated GGUF metadata")
            return struct.unpack("<"+fmt,b)[0]
        def string(read=False):
            n=val("Q")
            if n>100_000_000:raise ValueError("oversized string")
            if read:
                data=f.read(n)
                if len(data)!=n:raise ValueError("truncated string")
                return data.decode("utf-8","replace")
            f.seek(n,1)
            return None
        def skip(t):
            if t==8:return string()
            if t==9:
                sub=val("I")
                count=val("Q")
                if count>10_000_000:raise ValueError("oversized metadata array")
                if sub in TYPES:f.seek(count*TYPES[sub],1)
                else:
                    for _ in range(count):skip(sub)
                return
            if t in TYPES:
                f.seek(TYPES[t],1)
                return
            raise ValueError("unknown metadata type "+str(t))
        if f.read(4)!=b"GGUF":raise ValueError("GGUF magic mismatch")
        version,tensor_count,kv_count=val("I"),val("Q"),val("Q")
        if version not in (2,3) or tensor_count>50000 or kv_count>10000:raise ValueError("GGUF caps")
        alignment=32
        name=""
        for _ in range(kv_count):
            key=string(True)
            kind=val("I")
            if key=="general.alignment" and kind==4:alignment=val("I")
            elif key=="general.name" and kind==8:name=string(True)
            else:skip(kind)
        if not 1<=alignment<=4096 or alignment&(alignment-1):
            raise ValueError("invalid GGUF alignment")
        directory={}
        for _ in range(tensor_count):
            tensor=string(True)
            ndim=val("I")
            if ndim>8:raise ValueError("tensor ndim cap")
            shape=tuple(val("Q") for _ in range(ndim))
            dtype=val("I")
            offset=val("Q")
            if tensor in directory:raise ValueError("duplicate tensor")
            directory[tensor]={"dims":shape,"type":dtype,"offset":offset}
        pos=f.tell()
        start=((pos+alignment-1)//alignment)*alignment
        return directory,start,name

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gguf",required=True)
    p.add_argument("--out",required=True)
    args=p.parse_args()
    path=Path(args.gguf)
    if not path.is_file() or path.stat().st_size>1_000_000_000_000:
        raise ValueError("GGUF file must exist and respect cap")
    torch.set_num_threads(4)
    directory,start,model_name=gguf_catalog(path)
    candidates=[]
    for tensor,meta in directory.items():
        m=re.fullmatch(r"blk\.(\d+)\.ffn_gate_inp\.weight",tensor)
        if m and meta["type"]==0 and meta["dims"]==(2048,128):
            candidates.append((int(m.group(1)),tensor,meta))
    candidates.sort()
    if len(candidates)<6:raise ValueError("insufficient verified FP32 MoE router tensors")
    stride=max(1,len(candidates)//12)
    selected=candidates[::stride][:12]
    crops=[]
    with path.open("rb") as f:
        for idx,(layer,name,meta) in enumerate(selected):
            raw_size=2048*128*4
            address=start+meta["offset"]
            if address+raw_size>path.stat().st_size:
                raise ValueError("GGUF tensor lies beyond file")
            f.seek(address)
            raw=f.read(raw_size)
            if len(raw)!=raw_size:raise ValueError("incomplete router tensor")
            router=np.frombuffer(raw,dtype="<f4").reshape(128,2048)
            ro=(17*idx)%97
            co=(277*idx)%2017
            patch=torch.from_numpy(router[ro:ro+32,co:co+32].copy()).to(torch.float64)
            if not bool(torch.isfinite(patch).all()) or torch.linalg.vector_norm(patch)==0:
                raise ValueError("invalid pretrained router submatrix")
            torch.manual_seed(4400+idx)
            input_vectors=torch.randn(128,32,dtype=torch.float64)
            exact_output=input_vectors@patch.T
            for rank in (1,4,8,16):
                began=time.perf_counter()
                encoded,receipt=compress_dense_mpo(patch,max_rank=rank,tolerance=1e-7,allow_lossy=True,max_bits=5)
                approx_output=encoded.matvec(input_vectors)
                error=float(torch.linalg.vector_norm(approx_output-exact_output)/
                            torch.linalg.vector_norm(exact_output).clamp(min=1.e-12))
                result={
                    "source":"real_pretrained_moe_router",
                    "layer":layer,
                    "crop":{"row_start":ro,"column_start":co,"shape":[32,32]},
                    "rank_cap":rank,
                    "stored_scalar_count":encoded.stored_scalars,
                    "source_scalar_count":1024,
                    "storage_scalar_ratio":round(1024/encoded.stored_scalars,5),
                    "weight_relative_l2_error":round(float(receipt["relative_l2_error"]),8),
                    "output_relative_l2_error":round(error,8),
                    "elapsed_sec":round(time.perf_counter()-began,3),
                }
                crops.append(result)
                print("REAL "+json.dumps({k:result[k] for k in
                    ("layer","rank_cap","storage_scalar_ratio","weight_relative_l2_error","output_relative_l2_error")}),flush=True)
    summary=[]
    for rank in (1,4,8,16):
        rows=[r for r in crops if r["rank_cap"]==rank]
        summary.append({
            "rank_cap":rank,"samples":len(rows),
            "median_weight_relative_l2_error":round(statistics.median(r["weight_relative_l2_error"] for r in rows),6),
            "median_output_relative_l2_error":round(statistics.median(r["output_relative_l2_error"] for r in rows),6),
            "scalar_storage_compression_ratio":rows[0]["storage_scalar_ratio"],
            "samples_under_10pct_weight_error":sum(r["weight_relative_l2_error"]<.1 for r in rows),
        })
    report={
        "schema":"qin.real_pretrained_moe_router_compression.v1",
        "model_name":model_name,
        "model_type":"Qwen3-MoE coder fine-tune, local quantized GGUF; tested unquantized FP32 router tensors only",
        "read_only_source":True,
        "weight_data_copied_or_emitted":False,
        "trained_routers_sampled":len(selected),
        "sample": "one deterministic 32x32 crop per sampled layer",
        "full_model_reconstruction":False,
        "full_model_parity":False,
        "summary":summary,
        "samples":crops,
        "limitations":"Patch-level router analysis; does not establish full pretrained Qwen4 model compression or tokens/sec."
    }
    dest=Path(args.out)
    if not dest.is_absolute():dest=ROOT/dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("SUMMARY "+json.dumps(summary),flush=True)
    print("EVIDENCE "+str(dest),flush=True)

if __name__=="__main__":
    main()
