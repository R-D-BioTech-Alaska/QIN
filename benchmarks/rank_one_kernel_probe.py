"""Compare rank-one specialized QIN contraction variants; no source modification."""
import sys,torch,time,statistics,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.subbit import SubBitOperator
torch.set_num_threads(4)

def sync(dev):
    if dev.type=="cuda":torch.cuda.synchronize()
def test_time(f,dev,n=10):
    f()
    sync(dev)
    data=[]
    for _ in range(n):
        sync(dev)
        t=time.perf_counter()
        v=f()
        sync(dev)
        data.append((time.perf_counter()-t)*1000)
    return v,round(statistics.median(data),4)

def kernel_axis(x,op):
    bits=op.bits
    if x.ndim==1:
        s=x.reshape(*([2]*bits))
        for axis,core in enumerate(op.cores):
            m=core[0,:,:,0]
            v=s.movedim(axis,0)
            s=(m@v.reshape(2,-1)).reshape(v.shape).movedim(0,axis)
        return s.reshape(-1)
    elif x.ndim==2:
        n=x.shape[0]
        s=x.reshape(n,*([2]*bits))
        for axis,core in enumerate(op.cores):
            m=core[0,:,:,0]
            v=s.movedim(axis+1,-1)
            s=(v@m.T).movedim(-1,axis+1)
        return s.reshape(n,1<<bits)
    raise RuntimeError("unsupported")

def kernel_last(x,op):
    bits=op.bits
    was_1d=x.ndim==1
    n=1 if was_1d else x.shape[0]
    s=x.reshape(n,*([2]*bits))
    for axis,core in enumerate(op.cores):
        m=core[0,:,:,0]
        v=s.movedim(axis+1,-1)
        s=(v@m.T).movedim(-1,axis+1)
    return s.reshape(-1) if was_1d else s.reshape(n,1<<bits)

results=[]
for d in (["cpu","cuda"] if torch.cuda.is_available() else ["cpu"]):
    dev=torch.device(d)
    for bits,batch in ((12,1),(20,1),(7,64)):
        size=1<<bits
        fs=[torch.tensor([[1.0,.01],[.02,1.0-.0002*k]],dtype=torch.float32,device=dev) for k in range(bits)]
        op=SubBitOperator.from_kron(fs)
        x=torch.sin(torch.arange(size*batch,dtype=torch.float32,device=dev)*.001).reshape(batch,size)
        if batch==1:x=x.flatten()
        baseline,bm=test_time(lambda:op.matvec(x),dev,6)
        for name,fn in (("axis",kernel_axis),("last",kernel_last)):
            y,ms=test_time(lambda:fn(x,op),dev,6)
            e=float((y-baseline).abs().max().item())
            assert e<5e-5,(d,bits,batch,name,e)
            row={"device":d,"bits":bits,"batch":batch,"implementation":name,"candidate_ms":ms,"baseline_ms":bm,"speedup":round(bm/ms,4),"max_abs_error":e}
            results.append(row)
            print("RESULT "+json.dumps(row),flush=True)

# Verify backward on the candidate (not only forward).
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
bits=4
cores=[torch.nn.Parameter(torch.tensor([[[[1.0],[0.13]],[[0.17],[.94]]]],dtype=torch.float64,device=device).reshape(1,2,2,1).clone()) for _ in range(bits)]
op=SubBitOperator(cores)
v=torch.arange(16,dtype=torch.float64,device=device)/16
a=op.matvec(v).square().sum()
a.backward()
old_grads=[p.grad.detach().clone() for p in cores]
for p in cores:p.grad=None
b=kernel_axis(v,op).square().sum()
b.backward()
diff=max(float((p.grad-g).abs().max()) for p,g in zip(cores,old_grads))
print("GRADIENT "+json.dumps({"max_abs_difference":diff,"old_loss":float(a.item()),"new_loss":float(b.item())}),flush=True)
assert diff<1e-10
