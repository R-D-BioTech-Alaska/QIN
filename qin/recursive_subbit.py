"""QIN recursive SubBit: unbounded virtual address domain from finite rules.

Every nonnegative (row,column) pair defines one reproducible coefficient.
There is no finite enumerated weight matrix; exact zero-padding consistency
means all finite MPO windows agree on their shared addresses.
These are *procedural* weights, not arbitrarily independent stored scalars.
"""
from __future__ import annotations
import math
from .subbit import SubBitOperator,SubBitError
from .tripair import TripairProgram

class RecursiveSubBitField:
    def __init__(self,periodic_factors,*,name="recursive-subbit"):
        factors=[]
        for source in periodic_factors:
            if len(source)!=2 or any(len(row)!=2 for row in source):
                raise SubBitError("periodic factor must be 2x2")
            matrix=tuple(tuple(float(v) for v in row) for row in source)
            if not all(math.isfinite(x) for row in matrix for x in row):
                raise SubBitError("nonfinite periodic factor")
            if matrix[0][0]!=1.0:
                raise SubBitError("zero-padding coefficient must equal one")
            factors.append(matrix)
        if not 1<=len(factors)<=1024:
            raise SubBitError("periodic factor count must be 1..1024")
        self.factors=tuple(factors)
        self.name=name

    def coefficient(self,row,column):
        if type(row)!=int or type(column)!=int or row<0 or column<0:
            raise SubBitError("nonnegative integer address required")
        value=1.
        for depth in range(max(row.bit_length(),column.bit_length())):
            core=self.factors[depth%len(self.factors)]
            value*=core[(row>>depth)&1][(column>>depth)&1]
            if not math.isfinite(value):
                raise SubBitError("unbounded address coefficient overflow")
        return value

    def as_finite_mpo(self,bits):
        if not 1<=bits<=128:raise SubBitError("finite MPO width must be 1..128")
        return SubBitOperator.from_kron(
            [self.factors[depth%len(self.factors)] for depth in range(bits-1,-1,-1)],
            provenance="recursive-subbit-exact-finite-window")

    def report(self):
        return {"scheme":"QIN-RECURSIVE-SUBBIT-1",
                "logical_address_domain":"all_nonnegative_integers",
                "finite_procedural_scalars":4*len(self.factors),
                "unbounded_address_queries":True,
                "arbitrary_independent_weights_preserved":False,
                "language_quality_verified":False}

class TripairRecursiveBank:
    """Tripair controls which unbounded procedural family is active."""
    def __init__(self,fields,head,program=None):
        self.fields=tuple(fields)
        if not self.fields or len(self.fields)!=len(head.matrix):
            raise SubBitError("Tripair recursive bank and router differ")
        self.head=head
        self.program=program or TripairProgram()

    def coefficient(self,row,column,theta,phase,original_logits):
        features=self.program.evaluate(theta,phase)
        logits=self.head.logits(original_logits,features)
        selected=max(range(len(logits)),key=lambda i:(logits[i],-i))
        return {"bank":selected,"coefficient":self.fields[selected].coefficient(row,column),
                "tripair_observables":features.observables}
