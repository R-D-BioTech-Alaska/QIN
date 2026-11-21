"""QIN sixth-token logit measurement with exact trained GGUF; bounded GPU staging.

This is a separate diagnostic, using zero packed GPU residency to avoid
displacing the live QIN server. It never changes pretrained model weights.
"""
from __future__ import annotations
import json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from qin.runtime import QINRuntime
from qin.qwen35_ffn import MODEL_WIDTH,qwen35_rmsnorm
def main():
    results=ROOT/"benchmarks"/"results"
    dest=results/"qin_arabic_native_sixth_logits_20261121.json"
    if dest.exists():raise FileExistsError(dest)
    base=json.loads((results/"qwen38_memory_inference_verified_20261120.json").read_text("utf-8"))
    source=json.loads((results/"nonspec_reference_20261121.json").read_text("utf-8"))
    ids=next(c["result"]["token_ids"] for c in base["native_cases"] if c["label"]=="arabic_cold")
    prefix=[151644]+ids[:5]
    reference=source["references"]["arabic"]["response"]["logprobs"][5]["top_logprobs"]
    targets=(154876,ids[5],175334,209509)
    if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    free,total=torch.cuda.mem_get_info()
    if free<3*(1<<30):raise RuntimeError("Insufficient shared GPU headroom")
    print("QIN_SIXTH_START "+json.dumps({"prefix":prefix,"free_vram_bytes":free,"gpu_packed_budget":0}),flush=True)
    data={"schema":"qin.arabic_native_sixth_logits.v1","created_utc":datetime.now(timezone.utc).isoformat(),
          "model":base["model"],"prefix":prefix,"expected_native_sixth":ids[5],
          "gpu_budget_bytes":0,"gpu_free_before_bytes":free,"timing":[]}
    runtime=QINRuntime(device="cuda",host_budget_gib=24,gpu_budget_gib=0,workspace_mib=256)
    try:
        state=None; hidden=None; logits=None
        for i,tid in enumerate(prefix):
            started=time.perf_counter()
            with torch.inference_mode():
                hidden,state,logits=runtime.decoder.forward_token(tid,state,include_logits=i==len(prefix)-1)
            torch.cuda.synchronize()
            seconds=time.perf_counter()-started
            data["timing"].append({"position":i,"token_id":tid,"elapsed_seconds":seconds})
            print("QIN_SIXTH_PROGRESS "+json.dumps({"step":i+1,"of":len(prefix),"seconds":seconds}),flush=True)
        with torch.inference_mode():
            top=torch.topk(logits,20)
            top_ids=top.indices.cpu().tolist()
            logprobs=torch.log_softmax(logits.double(),dim=0)
            data["native_top20"]=[{"rank":r+1,"id":int(k),"text":runtime.tokenizer.decode([int(k)]),
                                    "logit":float(logits[k].item()),
                                    "logprob":float(logprobs[k].item())} for r,k in enumerate(top_ids)]
            data["native_argmax"]=int(top_ids[0])
            data["reproduced_previous_winner"]=data["native_argmax"]==ids[5]
            data["reference_top5"]=[{"label":v["token"],"logprob":v["logprob"]} for v in reference[:5]]
            data["native_logit"]={str(k):float(logits[k].item()) for k in targets}
            data["native_logprob"]={str(k):float(logprobs[k].item()) for k in targets}
            norm=runtime.decoder.delta.vector("output_norm.weight",MODEL_WIDTH,device="cuda")
            normalized=qwen35_rmsnorm(hidden,norm).cpu().numpy().astype(np.float64)
            oracle={str(k):float(runtime.decoder.reader.rows("output.weight",k,1)[0].astype(np.float64)@normalized)
                    for k in targets}
            data["output_projection_fp64_oracle"]=oracle
            data["output_projection_error"]={str(k):data["native_logit"][str(k)]-oracle[str(k)] for k in targets}
            data["sixth_candidate_margin"]={
                "qin_fused_logits":data["native_logit"]["154876"]-data["native_logit"][str(ids[5])],
                "independent_fp64_output_projection":oracle["154876"]-oracle[str(ids[5])],
                "ollama_reference_logprobs":reference[0]["logprob"]-reference[1]["logprob"]}
            data["weight_memory_stats"]=runtime.decoder.weight_memory.stats()
            print("QIN_SIXTH_COMPARISON "+json.dumps({
                "winner":data["native_argmax"],"expected":ids[5],
                "margins":data["sixth_candidate_margin"],"top5":data["native_top20"][:5],
                "gpu_resident":data["weight_memory_stats"]["gpu_resident_bytes"],
                "host_resident":data["weight_memory_stats"]["host_resident_bytes"]},ensure_ascii=True),flush=True)
    finally:runtime.close()
    data["finished_utc"]=datetime.now(timezone.utc).isoformat()
    dest.write_text(json.dumps(data,ensure_ascii=True,indent=2)+"\n",encoding="utf-8")
    print("QIN_SIXTH_RECEIPT "+str(dest),flush=True)
    if not data["reproduced_previous_winner"]:raise RuntimeError("Native winner differs from previous; do not adjust math")
if __name__=="__main__":main()
