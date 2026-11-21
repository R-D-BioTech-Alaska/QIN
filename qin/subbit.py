"""QIN SubBit: bounded matrix-product operators for virtual weight tensors.

A compact MPO defines 2**(2*n) *structured logical coefficients*.
This does not losslessly encode arbitrary independent pretrained weights.
"""
from __future__ import annotations
import math

class SubBitError(ValueError):
    pass

def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("pip install -e '.[native]' to enable SubBit") from exc
    return torch

class SubBitOperator:
    """MPO cores [left_rank, output_bit, input_bit, right_rank]."""
    def __init__(self, cores, *, provenance="trained-structured", max_rank=4096):
        torch=_torch()
        if not 1 <= len(cores) <= 128:
            raise SubBitError("core count must be 1..128")
        self.cores=[]
        left=1
        dtype=None
        device=None
        for i,item in enumerate(cores):
            core=item if isinstance(item,torch.Tensor) else torch.tensor(item,dtype=torch.float64)
            if core.ndim!=4 or tuple(core.shape[1:3])!=(2,2):
                raise SubBitError("MPO core must be rank4 with two binary modes")
            if core.shape[0]!=left or not 1<=core.shape[3]<=max_rank or core.numel()>8*1024*1024:
                raise SubBitError("invalid bounded MPO rank at "+str(i))
            if core.dtype not in (torch.float32,torch.float64) or not bool(torch.isfinite(core).all()):
                raise SubBitError("only finite float32/64 MPO cores")
            if dtype is not None and (core.dtype!=dtype or core.device!=device):
                raise SubBitError("all cores must share dtype/device")
            dtype,device,left=core.dtype,core.device,core.shape[3]
            self.cores.append(core.contiguous())
        if left!=1:raise SubBitError("terminal MPO rank must be one")
        self.cores=tuple(self.cores)
        self.provenance=provenance
        self.bits=len(self.cores)

    @classmethod
    def from_kron(cls,factors,*,provenance="generated-exact-kron"):
        torch=_torch()
        cores=[]
        for factor in factors:
            f=factor if isinstance(factor,torch.Tensor) else torch.tensor(factor,dtype=torch.float64)
            if tuple(f.shape)!=(2,2):raise SubBitError("Kronecker factor must be 2x2")
            cores.append(f.reshape(1,2,2,1))
        return cls(cores,provenance=provenance)

    @property
    def virtual_coefficients(self):
        return 1 << (2*self.bits)

    @property
    def input_width(self):
        return 1 << self.bits

    @property
    def output_width(self):
        return 1 << self.bits

    @property
    def stored_scalars(self):
        return sum(c.numel() for c in self.cores)

    @property
    def raw_core_bytes(self):
        return sum(c.numel()*c.element_size() for c in self.cores)

    def report(self):
        return {"scheme":"QIN-SUBBIT-MPO","provenance":self.provenance,
                "bits_per_axis":self.bits,
                "logical_shape":[str(1<<self.bits)]*2,
                "virtual_coefficients":str(self.virtual_coefficients),
                "stored_scalars":self.stored_scalars,
                "raw_core_bytes":self.raw_core_bytes,
                "raw_effective_bits_per_virtual_coefficient":8*self.raw_core_bytes/self.virtual_coefficients,
                "independent_dense_weights_preserved":False,
                "language_quality_verified":False}

    def coefficient(self,row,column):
        bound=1<<self.bits
        if not isinstance(row,int) or not isinstance(column,int) or not 0<=row<bound or not 0<=column<bound:
            raise IndexError("coefficient address outside logical axes")
        state=self.cores[0].new_ones((1,))
        for k,core in enumerate(self.cores):
            shift=self.bits-k-1
            state=state @ core[:,(row>>shift)&1,(column>>shift)&1,:]
        return state[0]

    def matvec(self,x,*,max_vector_bytes=512*1024*1024):
        """Contract the MPO against a dense input vector, never build the matrix."""
        torch=_torch()
        if not isinstance(x,torch.Tensor):
            x=torch.as_tensor(x,dtype=self.cores[0].dtype,device=self.cores[0].device)
        if x.ndim not in (1,2) or x.shape[-1]!=(1<<self.bits):
            raise SubBitError("activation last dimension != 2**bits")
        if x.dtype!=self.cores[0].dtype or x.device!=self.cores[0].device:
            raise SubBitError("activation dtype/device differ")
        batch=1 if x.ndim==1 else x.shape[0]
        if batch<1 or x.numel()*x.element_size()>max_vector_bytes:
            raise SubBitError("activation memory budget exceeded")
        # Exact rank-one MPO specialization: apply each local 2x2 factor
        # directly. Avoids generic tensor bonds and improves CPU/CUDA latency.
        # All validation above applies unchanged; gradients flow to core values.
        if all(c.shape[0] == 1 and c.shape[3] == 1 for c in self.cores):
            if x.ndim == 1:
                state = x.reshape(*((2,) * self.bits))
                for axis, core in enumerate(self.cores):
                    moved = state.movedim(axis, 0)
                    factor = core[0, :, :, 0]
                    state = (factor @ moved.reshape(2, -1)).reshape(moved.shape).movedim(0, axis)
                return state.reshape(-1)
            state = x.reshape(batch, *((2,) * self.bits))
            for axis, core in enumerate(self.cores):
                factor = core[0, :, :, 0]
                moved = state.movedim(axis + 1, -1)
                state = (moved @ factor.T).movedim(-1, axis + 1)
            return state.reshape(batch, 1 << self.bits)

        # General MPO ranks retain the original exact contraction path.
        state=x.reshape(batch,1,*((2,)*self.bits))
        for k,core in enumerate(self.cores):
            stage=torch.tensordot(state,core,dims=([1,k+2],[0,2]))
            # stage: [batch, processed outputs, remaining inputs, new outbit, new bond]
            permutation=[0,self.bits+1,*range(1,k+1),self.bits,*range(k+1,self.bits)]
            state=stage.permute(permutation).contiguous()
        output=state.reshape(batch,1<<self.bits)
        return output[0] if x.ndim==1 else output

    def dense(self,*,max_bits=9):
        """Bounded vectorized MPO reconstruction for numerical fidelity tests.

        This is never used at trillion-coefficient scale. The explicit
        reference expansion has a hard memory cap even when callers set
        an overly permissive max_bits.
        """
        if self.bits>min(max_bits,10):
            raise SubBitError("dense expansion prohibited")
        # Contract one bond at a time, keeping binary (out,in) modes
        # interleaved. Convert them to [all outputs, all inputs] at end.
        state=self.cores[0].new_ones((1,1))
        for core in self.cores:
            next_elems=state.shape[0]*4*core.shape[3]
            if next_elems>16_777_216:
                raise SubBitError("dense reference staging memory cap exceeded")
            state=state.matmul(core.reshape(core.shape[0],-1))
            state=state.reshape(-1,core.shape[3])
        interleaved=state[:,0].reshape(*((2,2)*self.bits))
        outputs=list(range(0,2*self.bits,2))
        inputs=list(range(1,2*self.bits,2))
        return interleaved.permute(*(outputs+inputs)).reshape(1<<self.bits,1<<self.bits)

def compress_dense_mpo(weight,*,max_rank=16,tolerance=1e-6,allow_lossy=False,max_bits=8):
    """Reference TT-SVD with full-element reconstruction check on bounded input."""
    torch=_torch()
    x=torch.as_tensor(weight)
    if x.ndim!=2 or x.shape[0]!=x.shape[1] or x.shape[0]<=0:
        raise SubBitError("input must be square")
    n=x.shape[0]
    if n&(n-1) or not 1<=n.bit_length()-1<=max_bits:
        raise SubBitError("power-of-two input exceeds verification cap")
    if x.dtype not in (torch.float32,torch.float64) or not bool(torch.isfinite(x).all()):
        raise SubBitError("unsupported or nonfinite input")
    if not 1<=max_rank<=4096 or not math.isfinite(tolerance) or tolerance<0:
        raise SubBitError("invalid admission limits")
    bits=n.bit_length()-1
    sites=x.reshape(*((2,)*(2*bits))).permute(*(p for i in range(bits) for p in (i,bits+i))).contiguous()
    remainder=sites
    rank=1
    cores=[]
    for _ in range(bits-1):
        u,s,vh=torch.linalg.svd(remainder.reshape(rank*4,-1),full_matrices=False)
        next_rank=min(max_rank,max(1,int((s>0).sum().item())))
        cores.append(u[:,:next_rank].reshape(rank,2,2,next_rank).contiguous())
        remainder=s[:next_rank,None]*vh[:next_rank]
        rank=next_rank
    cores.append(remainder.reshape(rank,2,2,1).contiguous())
    op=SubBitOperator(cores,provenance="TT-SVD-full-dense-verified")
    actual=op.dense(max_bits=max_bits)
    error=float((actual-x).abs().max().item())
    rel=float(torch.linalg.vector_norm(actual-x)/torch.linalg.vector_norm(x).clamp(min=torch.finfo(x.dtype).eps))
    if error>tolerance and not allow_lossy:
        raise SubBitError("MPO rank cap failed reconstruction gate")
    result=op.report()
    result.update(max_absolute_error=error,relative_l2_error=rel,
                  full_tensor_verified=True,source_matrix_coefficients=int(x.numel()),
                  stored_core_smaller_than_dense=op.raw_core_bytes<x.numel()*x.element_size(),
                  quality_gate=("within-tolerance" if error<=tolerance else "lossy-holdout-required"))
    return op,result
