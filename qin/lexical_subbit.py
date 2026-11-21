"""Original QIN implementation of Brain's 6-trit per byte parity transport.

This is a reversible ternary lexical codebook, not lossy weight compression.
"""
from __future__ import annotations
import hashlib,math
from dataclasses import dataclass
from .tripair import TripairProgram

class LexicalSubBitError(ValueError):pass

def _digits(n):
    d=[0]*5
    for i in range(4,-1,-1):d[i]=n%3;n//=3
    return tuple(d)

def byte_to_trits(value):
    if type(value)!=int or not 0<=value<=255:raise LexicalSubBitError("invalid byte")
    if value<243:code=_digits(value);category=0
    else:code=_digits(((value-243)*29+143)%243);category=1
    parity=(category-sum(code))%3
    return tuple(v-1 for v in (*code,parity))

def trits_to_byte(trits):
    trits=tuple(trits)
    if len(trits)!=6 or any(type(x)!=int or x not in (-1,0,1) for x in trits):
        raise LexicalSubBitError("expected six signed trits")
    d=tuple(v+1 for v in trits)
    val=0
    for v in d[:5]:val=val*3+v
    category=sum(d)%3
    if category==0:byte=val
    elif category==1:
        index=((val-143)*176)%243
        if index>=13:raise LexicalSubBitError("unassigned escape code")
        byte=243+index
    else:raise LexicalSubBitError("unassigned parity class")
    if not 0<=byte<256 or byte_to_trits(byte)!=trits:
        raise LexicalSubBitError("noncanonical trit codeword")
    return byte

@dataclass(frozen=True)
class LexicalCell:
    index:int
    lane_bytes:tuple
    lane_trits:tuple
    valid_lanes:int

@dataclass(frozen=True)
class LexicalFrame:
    cells:tuple
    length:int
    sha256:str
    def decode(self):
        out=bytearray()
        for cell in self.cells:
            if cell.valid_lanes not in (1,2,3):raise LexicalSubBitError("invalid cell")
            for lane in range(cell.valid_lanes):
                if trits_to_byte(cell.lane_trits[lane])!=cell.lane_bytes[lane]:
                    raise LexicalSubBitError("byte/trit mismatch")
                out.append(cell.lane_bytes[lane])
        if len(out)!=self.length or hashlib.sha256(out).hexdigest()!=self.sha256:
            raise LexicalSubBitError("frame integrity failed")
        return bytes(out)

def encode_bytes(raw):
    raw=bytes(raw)
    cells=[]
    for offset in range(0,len(raw),3):
        chunk=raw[offset:offset+3]
        values=tuple(chunk)+(0,)*(3-len(chunk))
        trits=tuple(byte_to_trits(value) if lane<len(chunk) else (0,)*6
                    for lane,value in enumerate(values))
        cells.append(LexicalCell(offset//3,values,trits,len(chunk)))
    return LexicalFrame(tuple(cells),len(raw),hashlib.sha256(raw).hexdigest())

def tripair_slices(cell,mode="full_phase"):
    program=TripairProgram(mode=mode)
    states=[]
    for depth in range(6):
        theta,phase=[],[]
        for lane in range(3):
            if lane>=cell.valid_lanes:
                theta.append(0.);phase.append(0.)
            else:
                t=cell.lane_trits[lane][depth]
                theta.append(2*math.asin(math.sqrt((1-t)/2)))
                angle=math.tau*((cell.lane_bytes[lane]+.5)/256+lane/3+depth/6)
                phase.append((angle+math.pi)%math.tau-math.pi)
        states.append(program.evaluate(theta,phase))
    return tuple(states)
