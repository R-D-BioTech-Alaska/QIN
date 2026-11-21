"""QIN MPO bond-rank vs memory/time benchmark, CPU and CUDA, direct execution.

All operators are synthetic; timing is for one matvec, not text tokens.
"""
from __future__ import annotations
import argparse,statistics,time,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from qin.subbit import SubBitOperator

def sync(dev):
    if dev.type=="cuda":torch.cuda.synchronize(dev)

def benchmark(op,x,device):
    _=op.matvec(x)
    sync(device)
    times=[]
    for _ in range(5):
        sync(device)
        t=time.perf_counter()
        y=op.matvec(x)
        sync(device)
        times.append((time.perf_counter()-t)*1000)
    return y,round(statistics.median(times),4),[round(v,4) for v in times]

def make_cores(bits,rank):
    torch.manual_seed(500+bits*100+rank)
    ranks=[1]+[rank]*(bits-1)+[1]
    result=[]
    for i in range(bits):
        left,right=ranks[i],ranks[i+1]
        c=.025*torch.randn(left,2,2,right,dtype=torch.float32)
        for j in range(min(left,right)):
            c[j,0,0,j]+=0.9
            c[j,1,1,j]+=0.9
        result.append(c)
    return result

def run():
    torch.set_num_threads(4)
    data=[]
    for bits in (8,12,16,20):
        size=1<<bits
        vector=torch.sin(torch.arange(size,dtype=torch.float32)*.001)
        for rank in (1,2,4,8):
            cores=make_cores(bits,rank)
            cpu=SubBitOperator(cores)
            y_cpu,ms_cpu,raw_cpu=benchmark(cpu,vector,torch.device("cpu"))
            item={"bits":bits,"rank":rank,"virtual_coefficients":str(cpu.virtual_coefficients),
                  "stored_scalars":cpu.stored_scalars,
                  "cpu_median_ms":ms_cpu,"cpu_samples_ms":raw_cpu}
            if torch.cuda.is_available():
                device=torch.device("cuda")
                gpu_cores=[c.to(device) for c in cores]
                gpu=SubBitOperator(gpu_cores)
                xv=vector.to(device)
                torch.cuda.reset_peak_memory_stats()
                y_gpu,ms_gpu,raw_gpu=benchmark(gpu,xv,device)
                err=float((y_gpu.cpu()-y_cpu).abs().max().item())
                scale=max(1.e-6,float(y_cpu.abs().max().item()))
                if err/scale>5.e-4:raise AssertionError("CPU CUDA rank parity exceeded numerical gate")
                item.update(gpu_median_ms=ms_gpu,gpu_samples_ms=raw_gpu,
                            gpu_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                            cpu_cuda_max_abs_error=err)
            data.append(item)
            print("RANK "+json.dumps({k:v for k,v in item.items() if not k.endswith("samples_ms")}),flush=True)
    return {"schema":"qin.mpo_rank_scaling.v1","all_synthetic":True,
            "ranks":[1,2,4,8],"bits":[8,12,16,20],
            "cuda_device":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "results":data,"no_dense_trillion_matrix":True,
            "not_language_generation_benchmark":True}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    a=p.parse_args()
    output=run()
    destination=Path(a.out)
    if not destination.is_absolute():destination=Path(__file__).resolve().parents[1]/destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(output,indent=2),encoding="utf-8")
    print("EVIDENCE "+str(destination),flush=True)
