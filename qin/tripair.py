"""QIN coherent Tripair controller, independently implemented from QSA semantics.

Eight amplitudes and fourteen Pauli observables act as routing *controls*
for much larger structured operator banks. Default routing gain is zero.
"""
from __future__ import annotations
import cmath
import math
from dataclasses import dataclass

OBSERVABLE_WORDS=("XII","YII","ZII","IXI","IYI","IZI","IIX","IIY","IIZ","XXI","ZZI","IXX","IZZ","XXX")

class TripairError(ValueError):pass

def _angles(values,n):
    try:values=tuple(float(v) for v in values)
    except (ValueError,TypeError) as exc:raise TripairError("angles must be numeric") from exc
    if len(values)!=n or not all(math.isfinite(v) for v in values):
        raise TripairError("expected finite angles of length "+str(n))
    return values

def _single(state,q,a,b,c,d):
    mask=1<<q
    for index in range(8):
        if index&mask:continue
        partner=index|mask
        x,y=state[index],state[partner]
        state[index]=a*x+b*y
        state[partner]=c*x+d*y

def _ry(state,q,angle):
    a,b=math.cos(angle/2),math.sin(angle/2)
    _single(state,q,a,-b,b,a)

def _rz(state,q,angle):
    _single(state,q,cmath.exp(-0.5j*angle),0j,0j,cmath.exp(0.5j*angle))

def _cnot(state,control,target):
    c=1<<control
    t=1<<target
    for i in range(8):
        if i&c and not i&t:
            j=i|t
            state[i],state[j]=state[j],state[i]

def _expectation(state,word):
    total=0j
    for source in range(8):
        target=source
        phase=1+0j
        for q,op in enumerate(word):
            bit=bool(source&(1<<q))
            if op=="X":target^=1<<q
            elif op=="Y":
                target^=1<<q
                phase*=(-1j if bit else 1j)
            elif op=="Z":phase*=(-1 if bit else 1)
        total+=state[target].conjugate()*phase*state[source]
    if abs(total.imag)>1e-10 or not math.isfinite(total.real):
        raise TripairError("invalid observable")
    return float(total.real)

@dataclass(frozen=True)
class TripairState:
    amplitudes:tuple
    observables:tuple
    mode:str
    @property
    def normalization_error(self):
        return abs(sum(abs(x)**2 for x in self.amplitudes)-1)

class TripairProgram:
    def __init__(self,mode="full_phase",trainable_angles=()):
        if mode not in ("full_phase","phase_ablation","classical_separable"):
            raise TripairError("invalid mode")
        if len(trainable_angles)%6 or len(trainable_angles)>6144:
            raise TripairError("trainable count must be multiple of six within cap")
        self.mode=mode
        self.angles=_angles(trainable_angles,len(trainable_angles))
    def evaluate(self,theta,phase):
        theta,phase=_angles(theta,3),_angles(phase,3)
        state=[0j]*8
        state[0]=1+0j
        for q in range(3):
            _ry(state,q,theta[q])
            (_ry if self.mode=="phase_ablation" else _rz)(state,q,phase[q])
        if self.mode!="classical_separable":
            _cnot(state,0,1);_cnot(state,1,2);_cnot(state,2,0)
        for layer in range(len(self.angles)//6):
            for q in range(3):
                k=layer*6+q*2
                _ry(state,q,self.angles[k])
                (_ry if self.mode=="phase_ablation" else _rz)(state,q,self.angles[k+1])
            if self.mode!="classical_separable":
                _cnot(state,0,1);_cnot(state,1,2)
        result=TripairState(tuple(state),tuple(_expectation(state,w) for w in OBSERVABLE_WORDS),self.mode)
        if result.normalization_error>1e-11:
            raise TripairError("Tripair lost normalization")
        return result

class TripairRoutingHead:
    def __init__(self,matrix,gain=0.0):
        self.matrix=tuple(_angles(row,14) for row in matrix)
        if not self.matrix:raise TripairError("missing expert routing head")
        self.gain=float(gain)
        if not math.isfinite(self.gain):raise TripairError("nonfinite routing gain")
    def logits(self,original,state):
        original=_angles(original,len(self.matrix))
        if self.gain==0:return original
        return tuple(v+self.gain*sum(a*b for a,b in zip(row,state.observables)) for v,row in zip(original,self.matrix))
