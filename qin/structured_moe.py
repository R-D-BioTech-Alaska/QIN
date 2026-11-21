"""Opt-in tensorized QIN experts and Tripair-controlled virtual-weight banks.

These are structured trained/generative operators. Do not silently replace
pretrained Qwen4 weights with random factors and claim numerical equivalence.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from collections import OrderedDict
import math
from .subbit import SubBitOperator,SubBitError

@dataclass
class StructuredExpert:
    gate:SubBitOperator
    up:SubBitOperator
    down:SubBitOperator
    hidden:int
    intermediate:int

    def __post_init__(self):
        width=1<<self.gate.bits
        if self.gate.bits!=self.up.bits or self.gate.bits!=self.down.bits:
            raise SubBitError("gate/up/down must share logical axis width")
        if not 1<=self.hidden<=width or not 1<=self.intermediate<=width:
            raise SubBitError("invalid hidden/intermediate dimensions")

    def __call__(self,x):
        import torch.nn.functional as F
        if x.shape[-1]!=self.hidden:
            raise SubBitError("structured expert hidden width mismatch")
        width=1<<self.gate.bits
        padded=F.pad(x,(0,width-self.hidden))
        gate=self.gate.matvec(padded)[...,:self.intermediate]
        up=self.up.matvec(padded)[...,:self.intermediate]
        activated=F.pad(F.silu(gate)*up,(0,width-self.intermediate))
        return self.down.matvec(activated)[...,:self.hidden]

    @property
    def virtual_coefficients(self):
        return sum(op.virtual_coefficients for op in (self.gate,self.up,self.down))

def routed_structured_moe(hidden,ids,scores,get_expert,layer):
    import torch
    if hidden.ndim!=2 or ids.shape!=scores.shape or ids.shape[0]!=hidden.shape[0]:
        raise SubBitError("MoE routing shape mismatch")
    if not bool(torch.isfinite(hidden).all()) or not bool(torch.isfinite(scores).all()):
        raise SubBitError("nonfinite MoE inputs")
    result=torch.zeros_like(hidden)
    for expert_index in torch.unique(ids).tolist():
        matched=(ids==expert_index).nonzero(as_tuple=False)
        rows,slots=matched[:,0],matched[:,1]
        values=get_expert(layer,int(expert_index))(hidden.index_select(0,rows))
        result.index_add_(0,rows,values*scores[rows,slots].unsqueeze(1))
    return result

class TripairSubBitBank:
    """Tripair-controlled choice among individually huge tensorized operators.

    Default head gain zero preserves baseline expert decisions.
    """
    def __init__(self,operators,routing_head,tripair_program=None):
        from .tripair import TripairProgram
        self.operators=tuple(operators)
        if not self.operators or len(self.operators)!=len(routing_head.matrix):
            raise SubBitError("operator bank and routing-head lengths differ")
        if len({(x.input_width,x.output_width) for x in self.operators})!=1:
            raise SubBitError("bank operators must have matching shape")
        self.head=routing_head
        self.tripair=tripair_program or TripairProgram()

    @property
    def virtual_coefficients(self):
        return sum(op.virtual_coefficients for op in self.operators)

    def coefficient(self,bank,row,column):
        return self.operators[bank].coefficient(row,column)

    def routing(self,theta,phase,base_logits,top_k=1):
        state=self.tripair.evaluate(theta,phase)
        logits=self.head.logits(base_logits,state)
        if not 1<=top_k<=len(logits):
            raise SubBitError("invalid top_k")
        selected=sorted(range(len(logits)),key=lambda k:(-logits[k],k))[:top_k]
        maximum=max(logits[k] for k in selected)
        scores=[math.exp(logits[k]-maximum) for k in selected]
        total=sum(scores)
        return tuple((k,s/total) for k,s in zip(selected,scores))

    def matvec(self,x,theta,phase,base_logits,top_k=1):
        result=None
        for bank,probability in self.routing(theta,phase,base_logits,top_k):
            value=self.operators[bank].matvec(x)*probability
            result=value if result is None else result+value
        return result
