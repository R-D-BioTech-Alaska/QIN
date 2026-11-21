"""Diagnose QIN fused quantized projection against GPU torch and FP64 oracle.

Uses only a synthetic test GGUF; never reads or modifies staged model.
"""
from __future__ import annotations
import json, runpy, sys, tempfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from qin.weight_memory import WeightMemory

def main():
    fixture=runpy.run_path(str(ROOT/"tests"/"test_weight_memory.py"))
    torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    report={"schema":"qin.cuda_projection_diagnosis.v1",
            "time_utc":datetime.now(timezone.utc).isoformat(),
            "device":torch.cuda.get_device_name(),"pytorch":torch.__version__,
            "tf32":bool(torch.backends.cuda.matmul.allow_tf32),"fixture_seed":19,"cases":[]}
    with tempfile.TemporaryDirectory(prefix="qin_cuda_projection_",dir=str(ROOT/"runtime")) as temp:
        reader=fixture["_checkpoint"](Path(temp)/"synthetic.gguf")
        with (WeightMemory(reader,device="cuda",host_budget_bytes=1<<20,
                           gpu_budget_bytes=1<<20,workspace_bytes=32<<10,
                           reserve_free_bytes=0) as fused,
              WeightMemory(reader,device="cuda",host_budget_bytes=1<<20,
                           gpu_budget_bytes=1<<20,workspace_bytes=32<<10,
                           reserve_free_bytes=0,kernel_backend="torch") as portable):
            report["kernel_backend"]=fused.stats()["kernel_backend"]
            for name in ("q4","q6","f32","f16"):
                info=reader.tensor_info(name)
                x=torch.linspace(-0.5,0.5,info["input_width"],device="cuda")
                rows=reader.rows(name,0,info["output_width"])
                gpu_expected=(torch.from_numpy(rows).to("cuda")@x).cpu().numpy()
                fused_out=fused.projection(name,x,block_rows=3).cpu().numpy()
                portable_out=portable.projection(name,x,block_rows=3).cpu().numpy()
                oracle=rows.astype(np.float64)@x.cpu().numpy().astype(np.float64)
                tolerance=2e-6+2e-6*np.abs(gpu_expected)
                diff=np.abs(fused_out.astype(np.float64)-gpu_expected.astype(np.float64))
                portable_diff=np.abs(portable_out.astype(np.float64)-gpu_expected.astype(np.float64))
                case={"tensor":name,"codec":info["ggml_type"],"width":info["input_width"],
                      "rows":info["output_width"],
                      "max_fused_vs_gpu":float(diff.max()),
                      "max_portable_vs_gpu":float(portable_diff.max()),
                      "max_fused_vs_fp64":float(np.abs(fused_out-oracle).max()),
                      "max_portable_vs_fp64":float(np.abs(portable_out-oracle).max()),
                      "max_gpu_vs_fp64":float(np.abs(gpu_expected-oracle).max()),
                      "strict_failed_rows":np.flatnonzero(diff>tolerance).tolist(),
                      "discrepancies":[
                        {"row":int(i),"fp64":float(oracle[i]),
                         "gpu_expected":float(gpu_expected[i]),"fused":float(fused_out[i]),
                         "portable":float(portable_out[i]),"fused_diff":float(diff[i]),
                         "portable_diff":float(portable_diff[i]),"tolerance":float(tolerance[i]),
                         "fused_fp64_diff":float(abs(float(fused_out[i])-float(oracle[i]))),
                         "gpu_fp64_diff":float(abs(float(gpu_expected[i])-float(oracle[i])))}
                         for i in range(info["output_width"])
                         if diff[i]>tolerance[i] or portable_diff[i]>tolerance[i]]}
                report["cases"].append(case)
                print("QIN_CASE "+json.dumps(case),flush=True)
    destination=ROOT/"benchmarks"/"results"/"qin_cuda_projection_diagnosis_20261121.json"
    if destination.exists(): raise RuntimeError("Refusing to overwrite existing receipt")
    destination.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("QIN_RECEIPT "+str(destination),flush=True)

if __name__=="__main__": main()
