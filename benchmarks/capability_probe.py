"""QIN empirical capability probe: numerical parity, scaling, compression, learning and routing.

Read-only analysis of QSA/Brain algorithms expressed through QIN-native code.
Does not write model checkpoints or modify another repository.

Run: python benchmarks/capability_probe.py --output benchmarks/results/capability_probe.json
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from qin.subbit import SubBitOperator, compress_dense_mpo
from qin.tripair import TripairProgram, TripairRoutingHead
from qin.recursive_subbit import RecursiveSubBitField
from qin.structured_moe import TripairSubBitBank

def synchronize(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)

def timed(call,device,repeats=6):
    measurements=[]
    for _ in range(repeats):
        synchronize(device)
        start=time.perf_counter()
        value=call()
        synchronize(device)
        measurements.append((time.perf_counter()-start)*1000)
    return value,round(statistics.median(measurements),4),[round(v,4) for v in measurements]

def factors_for(bits,device):
    return [torch.tensor(
            [[1.0-0.002*i,0.0125+0.0001*i],[0.0075,1.0-i*0.00025]],
            dtype=torch.float32,device=device)
            for i in range(bits)]

def independent_kron_apply(factors,x):
    bits=len(factors)
    r=x.reshape(*([2]*bits))
    for axis,factor in enumerate(factors):
        moved=r.movedim(axis,0)
        r=(factor@moved.reshape(2,-1)).reshape(moved.shape).movedim(0,axis)
    return r.reshape(-1)

def scaling_probe():
    info=[]
    available=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])
    for label in available:
        device=torch.device(label)
        for bits in (8,12,16,20):
            size=1<<bits
            factors=factors_for(bits,device)
            op=SubBitOperator.from_kron(factors)
            x=torch.sin(torch.arange(size,dtype=torch.float32,device=device)*0.00077)
            if device.type=="cuda":torch.cuda.reset_peak_memory_stats()
            op.matvec(x) # warmup, not included in timing
            y,ms,raw=timed(lambda:op.matvec(x),device,repeats=6 if label=="cuda" else 4)
            z,reference_ms,_=timed(lambda:independent_kron_apply(factors,x),device,repeats=4)
            max_error=float((y-z).abs().max().item())
            changed=float((y-x).abs().max().item())
            if changed<=0 or max_error>0.00025:
                raise AssertionError("structured/ref mismatch at "+label+" "+str(bits)+" error "+str(max_error))
            info.append({
                "device":label,"bits":bits,"axis_length":size,
                "logical_coefficients":str(op.virtual_coefficients),
                "stored_coefficients":op.stored_scalars,
                "raw_core_bytes":op.raw_core_bytes,
                "input_bytes":x.numel()*x.element_size(),
                "structured_median_ms":ms,
                "reference_factorized_median_ms":reference_ms,
                "all_structured_ms":raw,
                "max_parity_error":max_error,
                "max_transform_change":changed,
                "gpu_peak_tensor_allocated_bytes":int(torch.cuda.max_memory_allocated()) if label=="cuda" else None,
                "dense_matrix_constructed":False,
            })
            print("SCALE "+json.dumps({k:info[-1][k] for k in ("device","bits","structured_median_ms","reference_factorized_median_ms","max_parity_error")}),flush=True)
    return info

def compression_probe():
    torch.manual_seed(115)
    factors=[torch.tensor([[1.0+0.02*i,0.06],[-0.03,0.91+0.01*i]],dtype=torch.float64) for i in range(5)]
    op=SubBitOperator.from_kron(factors)
    exact=op.dense(max_bits=5)
    unstructured=torch.randn(32,32,dtype=torch.float64)/math.sqrt(32)
    measurements=[]
    for name,teacher in (("structured_kron_teacher",exact),("unstructured_dense_teacher",unstructured)):
        for rank in (1,2,4,8,16):
            t=time.perf_counter()
            candidate,receipt=compress_dense_mpo(teacher,max_rank=rank,tolerance=1e-8,allow_lossy=True,max_bits=5)
            measurements.append({
                "source":name,"rank_cap":rank,
                "source_coefficients":1024,"source_bytes":int(teacher.numel()*teacher.element_size()),
                "encoded_core_scalars":int(candidate.stored_scalars),
                "encoded_core_bytes":int(candidate.raw_core_bytes),
                "relative_l2_error":round(float(receipt["relative_l2_error"]),10),
                "max_abs_error":round(float(receipt["max_absolute_error"]),10),
                "compression_ratio":round(teacher.numel()/candidate.stored_scalars,4),
                "seconds":round(time.perf_counter()-t,4),
                "exact_within_1e-8":bool(receipt["max_absolute_error"]<=1e-8),
            })
            print("COMPRESS "+json.dumps({k:measurements[-1][k] for k in ("source","rank_cap","relative_l2_error","compression_ratio")}),flush=True)
    return measurements

def supervised_learning_probe(steps=220):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(162)
    bits=5
    n=1<<bits
    xtr=torch.randn(256,n,device=device,dtype=torch.float32)
    xte=torch.randn(128,n,device=device,dtype=torch.float32)
    structured=SubBitOperator.from_kron(
        [torch.tensor([[1.+i*.02,.08],[-.05,.94+.01*i]],device=device,dtype=torch.float32) for i in range(bits)])
    random_matrix=torch.randn(n,n,device=device,dtype=torch.float32)/math.sqrt(n)
    records=[]
    for kind in ("structured_teacher","random_dense_teacher"):
        with torch.no_grad():
            target_train=structured.matvec(xtr) if kind=="structured_teacher" else xtr@random_matrix.T
            target_test=structured.matvec(xte) if kind=="structured_teacher" else xte@random_matrix.T
        params=[torch.nn.Parameter(
            (torch.eye(2,dtype=torch.float32,device=device)+.025*torch.randn(2,2,device=device)
            ).reshape(1,2,2,1)) for _ in range(bits)]
        operator=SubBitOperator(params,provenance="gradient-trained-MPO")
        optimizer=torch.optim.Adam(params,lr=.055)
        with torch.no_grad():
            initial=float(torch.linalg.vector_norm(operator.matvec(xte)-target_test)/
                          torch.linalg.vector_norm(target_test).clamp(min=1.e-9))
        start=time.perf_counter()
        losses=[]
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            pred=operator.matvec(xtr)
            loss=(pred-target_train).square().mean()
            if not bool(torch.isfinite(loss)): raise AssertionError("nonfinite train loss")
            loss.backward()
            optimizer.step()
            if step in (0,steps//2,steps-1):
                losses.append(round(float(loss.item()),7))
        with torch.no_grad():
            after=float(torch.linalg.vector_norm(operator.matvec(xte)-target_test)/
                        torch.linalg.vector_norm(target_test).clamp(min=1.e-9))
            trainrel=float(torch.linalg.vector_norm(operator.matvec(xtr)-target_train)/
                           torch.linalg.vector_norm(target_train).clamp(min=1.e-9))
        records.append({
            "task":kind,"steps":steps,"device":str(device),"holdout_vectors":len(xte),
            "training_vectors":len(xtr),"core_trainable_scalars":sum(p.numel() for p in params),
            "dense_teacher_scalars":n*n,
            "initial_holdout_relative_l2":round(initial,7),
            "final_holdout_relative_l2":round(after,7),
            "final_train_relative_l2":round(trainrel,7),
            "train_mse_checkpoints":losses,
            "elapsed_seconds":round(time.perf_counter()-start,4),
        })
        print("TRAIN "+json.dumps(records[-1]),flush=True)
    return records

def tripair_probe(train=440,test=240):
    rng=random.Random(173)
    cases=[]
    for _ in range(train+test):
        signs=[rng.choice((-1,1)) for _ in range(2)]
        phi=(signs[0]*rng.uniform(.45,2.3),
             signs[1]*rng.uniform(.45,2.3),
             rng.uniform(-math.pi,math.pi))
        theta=tuple(rng.uniform(.4,2.2) for _ in range(3))
        label=1. if math.sin(phi[0])*math.sin(phi[1])>0 else -1.
        cases.append((theta,phi,label))
    ytr=torch.tensor([c[2] for c in cases[:train]],dtype=torch.float64)
    yte=torch.tensor([c[2] for c in cases[train:]],dtype=torch.float64)
    output=[]
    for mode in ("full_phase","phase_ablation","classical_separable","raw_angles_linear","raw_angles_pair_product"):
        program=TripairProgram(mode=mode) if not mode.startswith("raw_") else None
        feats=[]
        t0=time.perf_counter()
        for theta,phi,_ in cases:
            if program:
                features=tuple(program.evaluate(theta,phi).observables)
            elif mode=="raw_angles_linear":
                features=theta+phi
            else:
                features=theta+phi+(math.sin(phi[0])*math.sin(phi[1]),)
            feats.append((1.,)+tuple(float(v) for v in features))
        matrix=torch.tensor(feats,dtype=torch.float64)
        xtr,xte=matrix[:train],matrix[train:]
        ridge=1.e-4*torch.eye(xtr.shape[1],dtype=xtr.dtype)
        ridge[0,0]=0.
        weights=torch.linalg.solve(xtr.T@xtr+ridge,xtr.T@ytr)
        pred_train=torch.where(xtr@weights>=0,1.,-1.)
        pred_test=torch.where(xte@weights>=0,1.,-1.)
        record={"mode":mode,"features":int(matrix.shape[1])-1,
                "train_accuracy":round(float((pred_train==ytr).double().mean().item()),4),
                "heldout_accuracy":round(float((pred_test==yte).double().mean().item()),4),
                "elapsed_seconds":round(time.perf_counter()-t0,4),
                "label_source":"synthetic classical phase-sign XOR",
                "is_language_task":False}
        output.append(record)
        print("TRIPAIR "+json.dumps(record),flush=True)
    return output

def address_probe():
    field=RecursiveSubBitField([((1.,.03),(.02,1.02)),
                                 ((1.,.02),(.015,.995))])
    samples={}
    for exponent in (20,256,4096,16384):
        addr=1<<exponent
        t=time.perf_counter()
        val=field.coefficient(addr,addr)
        expected=field.factors[exponent%2][1][1]
        if abs(val-expected)>1e-14:raise AssertionError("recursive huge-address mismatch")
        samples[str(exponent)]={"coefficient":val,"elapsed_ms":round((time.perf_counter()-t)*1000,4)}
    print("RECURSIVE "+json.dumps(samples),flush=True)
    return {"all_nonnegative_addresses":True,"finite_stored_factor_scalars":8,
            "coefficient_probes":samples,"arbitrary_independent_weights_preserved":False}

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",default=None)
    cli.add_argument("--steps",type=int,default=220)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(103)
    report={
        "schema":"qin.capability_probe.v1",
        "date_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "project":"QIN",
        "hardware":{"torch":torch.__version__,"cuda_available":torch.cuda.is_available(),
            "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_bytes":int(torch.cuda.get_device_properties(0).total_memory) if torch.cuda.is_available() else None,
            "logical_cpu_threads":torch.get_num_threads()},
        "experimental_conditions":{"random_seeds":[103,115,162,173],"learning_steps":args.steps,
            "teacher_weights_proprietary_or_pretrained":False,
            "independent_dense_trillion_matrix_constructed":False,
            "measured_trained_language_capability":False}
    }
    print("ENV "+json.dumps(report["hardware"]),flush=True)
    start=time.perf_counter()
    report["scaling"]=scaling_probe()
    report["compression"]=compression_probe()
    report["learning"]=supervised_learning_probe(steps=args.steps)
    report["tripair"]=tripair_probe()
    report["recursive_addressing"]=address_probe()
    report["elapsed_seconds"]=round(time.perf_counter()-start,3)
    print("RESULT "+json.dumps({"elapsed_s":report["elapsed_seconds"],
          "scaling_cases":len(report["scaling"]),"compression_cases":len(report["compression"]),
          "learning_cases":len(report["learning"]),"tripair_modes":len(report["tripair"])}),flush=True)
    if args.output:
        dest=Path(args.output)
        if not dest.is_absolute():dest=ROOT/dest
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("EVIDENCE_PATH "+str(dest),flush=True)
    else:
        print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    main()
