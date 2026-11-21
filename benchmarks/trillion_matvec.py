"""Matched structured 2**(2*n) virtual-coefficient operator execution.

Run: python benchmarks/trillion_matvec.py --bits 20 --threads 4

No dense matrix is constructed. Reference applies the original Kronecker
factors in a separate axis-by-axis implementation; it is not a conventional
dense 2**n x 2**n GEMM. This is not a language-model benchmark.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def measure(bits=20,threads=4):
    import torch
    from qin.subbit import SubBitOperator

    if not 1<=bits<=20:raise ValueError("benchmark bits must be in [1,20]")
    if not 1<=threads<=64:raise ValueError("threads must be in [1,64]")
    torch.set_num_threads(threads)
    factors=[
        torch.tensor([[1.0,0.0125],[0.0075,1.0-i*.00025]],dtype=torch.float32)
        for i in range(bits)
    ]
    operator=SubBitOperator.from_kron(factors)
    x=torch.sin(torch.arange(1<<bits,dtype=torch.float32)*.00077)
    start=time.perf_counter()
    actual=operator.matvec(x)
    structured_seconds=time.perf_counter()-start

    reference=x.reshape(*([2]*bits))
    start=time.perf_counter()
    for axis,factor in enumerate(factors):
        moved=reference.movedim(axis,0)
        reference=(factor@moved.reshape(2,-1)).reshape(moved.shape).movedim(0,axis)
    reference=reference.reshape(-1)
    reference_seconds=time.perf_counter()-start

    max_error=float((actual-reference).abs().max().item())
    max_change=float((actual-x).abs().max().item())
    assert max_change>0.0,"nontrivial transform check failed"
    assert max_error<=1e-5,"independent factor-contraction parity failed"
    return {
        "status":"PASS_STRUCTURED_MATVEC_MATCHED_INDEPENDENT_AXIS_REFERENCE",
        "bits_per_axis":bits,
        "logical_coefficients":str(operator.virtual_coefficients),
        "stored_core_scalars":operator.stored_scalars,
        "raw_core_bytes":operator.raw_core_bytes,
        "activation_length":x.numel(),
        "input_bytes":x.numel()*x.element_size(),
        "dense_matrix_bytes_if_materialized":str(operator.virtual_coefficients*x.element_size()),
        "structured_seconds":round(structured_seconds,6),
        "independent_factor_reference_seconds":round(reference_seconds,6),
        "max_absolute_parity_error":max_error,
        "max_abs_change_from_input":max_change,
        "dense_matrix_materialized":False,
        "pretrained_model":False,
        "claimed_language_quality_speedup":False,
        "hardware":str(x.device),
    }

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--bits",type=int,default=20)
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    print(json.dumps(measure(args.bits,args.threads),indent=2))
