"""Fail-closed SubBit compression planner for pretrained model tensors.

Never admit a lossy approximation solely because its storage ratio is large.
A trained model must also pass task-specific activation and model-level gates.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from .subbit import SubBitOperator,SubBitError,compress_dense_mpo

@dataclass(frozen=True)
class CompressionDecision:
    selected:str
    operator:SubBitOperator|None
    evidence:dict

    @property
    def accepted(self):
        return self.selected=="subbit_mpo"

def admit_subbit_tensor(
    weight,*,max_relative_l2_error=0.05,min_scalar_reduction=1.1,
    candidate_ranks=(1,2,4,8,16),max_bits=6,
)->CompressionDecision:
    """Plan bounded MPO representation; keep dense weight unless all gates pass.

    Error is the complete dense-weight relative Frobenius difference.
    This is a *local tensor gate*, not end-to-end pretrained model parity.
    """
    import torch
    if not isfinite(max_relative_l2_error) or not 0<=max_relative_l2_error<=1:
        raise SubBitError("invalid relative-error threshold")
    if not isfinite(min_scalar_reduction) or min_scalar_reduction<=1:
        raise SubBitError("min_scalar_reduction must exceed 1")
    ranks=tuple(int(r) for r in candidate_ranks)
    if not ranks or any(r<=0 or r>4096 for r in ranks) or tuple(sorted(set(ranks)))!=ranks:
        raise SubBitError("candidate_ranks must be unique increasing positive integers")
    source=torch.as_tensor(weight)
    if source.ndim!=2 or source.shape[0]!=source.shape[1]:
        raise SubBitError("only square matrices are supported for current MPO gate")
    trials=[]
    for rank in ranks:
        op,report=compress_dense_mpo(
            source,max_rank=rank,tolerance=0,allow_lossy=True,max_bits=max_bits)
        ratio=float(source.numel()/op.stored_scalars)
        error=float(report["relative_l2_error"])
        accepted=bool(isfinite(error) and
                      error<=max_relative_l2_error and
                      ratio>=min_scalar_reduction)
        trials.append({
            "rank_cap":rank,
            "stored_core_scalars":op.stored_scalars,
            "storage_scalar_ratio":ratio,
            "relative_l2_error":error,
            "within_error_limit":error<=max_relative_l2_error,
            "within_storage_gate":ratio>=min_scalar_reduction,
            "accepted":accepted,
        })
        if accepted:
            return CompressionDecision("subbit_mpo",op,{
                "status":"ACCEPTED_LOCAL_TENSOR_GATE_NOT_MODEL_PARITY",
                "trials":trials,
                "source_scalars":int(source.numel()),
                "task_level_quality_verified":False,
            })
    return CompressionDecision("dense",None,{
        "status":"REJECTED_NO_CERTIFIED_SAVINGS_AT_TARGET_ERROR",
        "trials":trials,
        "source_scalars":int(source.numel()),
        "task_level_quality_verified":False,
    })
