"""Exact block batching parity with synthetic sparse projections, CPU only.

All production normalization, convolution, recurrence, RoPE, GQA and SwiGLU
functions execute at their original layer dimensions. No checkpoint is read.
"""
from types import SimpleNamespace

import pytest

torch=pytest.importorskip("torch")

from qin.gguf_native import GGUFWeightError
from qin.qwen35_ffn import Qwen35NativeFFN,MAX_BATCH_TOKENS,MODEL_WIDTH
from qin.qwen35_delta import Qwen35NativeDeltaBlock,Qwen35DeltaState
from qin.qwen35_attention import Qwen35NativeAttentionBlock,Qwen35AttentionCache
from qin.qwen35_topology import Qwen35Topology


@pytest.fixture(scope="module",autouse=True)
def bounded_cpu_threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class SparseProvider:
    """Deterministic two-coefficient rows without dense learned matrices."""
    layouts={
        "ffn_gate.weight":(5120,96),"ffn_up.weight":(5120,96),
        "ffn_down.weight":(96,5120),"attn_qkv.weight":(5120,10240),
        "attn_gate.weight":(5120,6144),"ssm_alpha.weight":(5120,48),
        "ssm_beta.weight":(5120,48),"ssm_out.weight":(6144,5120),
        "attn_q.weight":(5120,12288),"attn_k.weight":(5120,1024),
        "attn_v.weight":(5120,1024),"attn_output.weight":(6144,5120),
    }

    def __init__(self,layer):
        self.single_calls=[]
        self.batch_calls=[]
        self.fail_suffix=None
        self.parameters={}
        root=f"blk.{layer}."
        for suffix,size in (("attn_norm.weight",5120),("post_attention_norm.weight",5120),
                            ("ssm_a",48),("ssm_dt.bias",48),("ssm_norm.weight",128),
                            ("attn_q_norm.weight",256),("attn_k_norm.weight",256)):
            if suffix=="ssm_a":
                value=-torch.linspace(.02,.12,size)
            elif suffix=="ssm_dt.bias":
                value=torch.linspace(-.2,.2,size)
            else:
                value=torch.linspace(.9,1.1,size)
            self.parameters[root+suffix]=value
        self.parameters[root+"ssm_conv1d.weight"]=torch.tensor([-.2,.1,.3,.6]).repeat(10240,1)

    def tensor(self,name,*,device=None):
        return self.parameters[name].to(device=device)

    def _compute(self,name,x):
        suffix=name.split(".",2)[2]
        if self.fail_suffix==suffix:
            raise GGUFWeightError("controlled late projection failure")
        width,count=self.layouts[suffix]
        if x.shape!=(width,):
            raise GGUFWeightError("synthetic projection input mismatch")
        offset=list(self.layouts).index(suffix)+1
        index=torch.arange(count,device=x.device)
        scale=((index%7)+1).float()/64
        return x.index_select(0,(index+offset)%width)*scale-x.index_select(0,(index*13+offset)%width)/64

    def projection(self,name,x,*,device=None):
        self.single_calls.append(name)
        return self._compute(name,x)


class BatchProvider(SparseProvider):
    def projection_batch(self,name,inputs,*,device=None):
        assert inputs.is_contiguous()
        assert 1<=inputs.shape[0]<=16
        self.batch_calls.append((name,inputs.shape[0]))
        return torch.stack([self._compute(name,row) for row in inputs])


def model_for(layer,batched=True):
    provider=(BatchProvider if batched else SparseProvider)(layer)
    model=object.__new__(Qwen35NativeFFN)
    model.weight_memory=provider
    tensors={name:SimpleNamespace(dims=tuple(value.shape),ggml_type=0)
             for name,value in provider.parameters.items()}
    tensors[f"blk.{layer}.ssm_conv1d.weight"].dims=(4,10240)
    model.gguf=SimpleNamespace(tensors=tensors)
    return model,provider


def delta_for(batched=True):
    base,provider=model_for(0,batched)
    block=object.__new__(Qwen35NativeDeltaBlock)
    block.base=base
    block.reader=base.gguf
    block.topology=Qwen35Topology()
    return block,provider


def attention_for(batched=True):
    model,provider=model_for(3,batched)
    block=object.__new__(Qwen35NativeAttentionBlock)
    block.model=model
    block.gguf=model.gguf
    block.topology=Qwen35Topology()
    return block,provider


def hidden(count):
    # Deliberately noncontiguous rows test preservation of the scalar path.
    values=torch.arange(count*MODEL_WIDTH*2,dtype=torch.float32).reshape(count,MODEL_WIDTH*2)
    return torch.sin(values/257)[:,::2]/4


def carried_delta_state():
    state=Qwen35DeltaState.zero()
    state.conv.copy_(torch.sin(torch.arange(state.conv.numel()).reshape(state.conv.shape).float()/151)/100)
    state.memory.copy_(torch.cos(torch.arange(state.memory.numel()).reshape(state.memory.shape).float()/263)/1000)
    return state


def sequential(block,rows,state,layer):
    outputs=[]
    for row in rows:
        value,state=block.forward_step(row,state,layer,device="cpu")
        outputs.append(value)
    return torch.stack(outputs),state


@pytest.mark.parametrize("batched",[False,True])
@pytest.mark.parametrize("count",[1,MAX_BATCH_TOKENS])
@pytest.mark.parametrize("residual",[False,True])
def test_ffn_matches_original_rows_exactly_and_uses_provider_batch(batched,count,residual):
    model,provider=model_for(0,batched)
    rows=hidden(count)
    expected=torch.stack([model.forward(row,add_residual=residual) for row in rows])
    provider.single_calls.clear()
    actual=model.forward_batch(rows,add_residual=residual)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    if batched:
        assert len(provider.batch_calls)==3
        assert all(size==count for _,size in provider.batch_calls)
        assert provider.single_calls==[]
    else:
        assert len(provider.single_calls)==3*count


@pytest.mark.parametrize("batched",[False,True])
@pytest.mark.parametrize("count",[1,3])
def test_delta_matches_original_output_and_carried_state_exactly(batched,count):
    block,provider=delta_for(batched)
    state=carried_delta_state()
    conv,memory=state.conv.clone(),state.memory.clone()
    rows=hidden(count)
    expected,next_expected=sequential(block,rows,state,0)
    provider.single_calls.clear()
    actual,next_actual=block.forward_batch(rows,state,0,device="cpu")
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    torch.testing.assert_close(next_actual.conv,next_expected.conv,rtol=0,atol=0)
    torch.testing.assert_close(next_actual.memory,next_expected.memory,rtol=0,atol=0)
    torch.testing.assert_close(state.conv,conv,rtol=0,atol=0)
    torch.testing.assert_close(state.memory,memory,rtol=0,atol=0)
    if batched:
        assert len(provider.batch_calls)==8 and provider.single_calls==[]
    else:
        assert len(provider.single_calls)==8*count


@pytest.mark.parametrize("batched",[False,True])
@pytest.mark.parametrize("count",[1,4])
def test_attention_matches_original_causal_prefix_outputs_and_cache_exactly(batched,count):
    block,provider=attention_for(batched)
    _,initial=sequential(block,hidden(2),Qwen35AttentionCache.empty(),3)
    keys,values=initial.keys.clone(),initial.values.clone()
    rows=hidden(count).flip(0)
    expected,next_expected=sequential(block,rows,initial,3)
    provider.single_calls.clear()
    actual,next_actual=block.forward_batch(rows,initial,3,device="cpu")
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    torch.testing.assert_close(next_actual.keys,next_expected.keys,rtol=0,atol=0)
    torch.testing.assert_close(next_actual.values,next_expected.values,rtol=0,atol=0)
    torch.testing.assert_close(initial.keys,keys,rtol=0,atol=0)
    torch.testing.assert_close(initial.values,values,rtol=0,atol=0)
    assert next_actual.length==2+count
    if batched:
        assert len(provider.batch_calls)==7 and provider.single_calls==[]
    else:
        assert len(provider.single_calls)==7*count


@pytest.mark.parametrize("kind",["ffn","delta","attention"])
def test_hidden_batch_bounds_and_finiteness_reject_before_projection(kind):
    if kind=="ffn":
        block,provider=model_for(0)
        call=lambda rows:block.forward_batch(rows)
    elif kind=="delta":
        block,provider=delta_for()
        state=Qwen35DeltaState.zero()
        call=lambda rows:block.forward_batch(rows,state)
    else:
        block,provider=attention_for()
        cache=Qwen35AttentionCache.empty()
        call=lambda rows:block.forward_batch(rows,cache)
    invalid=[torch.zeros(0,5120),torch.zeros(17,5120),torch.zeros(5120),
             torch.zeros(2,5119),torch.full((2,5120),float("nan"))]
    for rows in invalid:
        with pytest.raises(GGUFWeightError):
            call(rows)
    assert provider.single_calls==[] and provider.batch_calls==[]


def test_attention_capacity_checks_whole_batch_before_any_cache_update(monkeypatch):
    import qin.qwen35_attention as attention
    monkeypatch.setattr(attention,"MAX_NATIVE_CONTEXT",8)
    block,provider=attention_for()
    cache=Qwen35AttentionCache(torch.zeros(7,4,256),torch.ones(7,4,256))
    with pytest.raises(GGUFWeightError,match="cap exceeded"):
        block.forward_batch(hidden(2),cache)
    assert provider.batch_calls==[] and cache.length==7
    expected,next_expected=block.forward_step(hidden(1)[0],cache)
    actual,next_actual=block.forward_batch(hidden(1),cache)
    torch.testing.assert_close(actual[0],expected,rtol=0,atol=0)
    torch.testing.assert_close(next_actual.keys,next_expected.keys,rtol=0,atol=0)
    assert next_actual.length==8


def test_invalid_causal_states_reject_before_any_projection():
    block,provider=delta_for()
    state=Qwen35DeltaState.zero()
    state.memory[0,0,0]=float("nan")
    with pytest.raises(GGUFWeightError,match="nonfinite"):
        block.forward_batch(hidden(2),state)
    assert provider.batch_calls==[]
    block,provider=attention_for()
    cache=Qwen35AttentionCache(torch.full((1,4,256),float("nan")),torch.zeros(1,4,256))
    with pytest.raises(GGUFWeightError,match="nonfinite"):
        block.forward_batch(hidden(2),cache)
    assert provider.batch_calls==[]


@pytest.mark.parametrize("kind",["delta","attention"])
def test_late_projection_failure_does_not_mutate_input_sequence_state(kind):
    if kind=="delta":
        block,provider=delta_for()
        initial=carried_delta_state()
        before=(initial.conv.clone(),initial.memory.clone())
        provider.fail_suffix="ssm_out.weight"
    else:
        block,provider=attention_for()
        _,initial=sequential(block,hidden(2),Qwen35AttentionCache.empty(),3)
        before=(initial.keys.clone(),initial.values.clone())
        provider.fail_suffix="attn_output.weight"
    with pytest.raises(GGUFWeightError,match="controlled late"):
        block.forward_batch(hidden(3),initial)
    after=(initial.conv,initial.memory) if kind=="delta" else (initial.keys,initial.values)
    for saved,current in zip(before,after):
        torch.testing.assert_close(current,saved,rtol=0,atol=0)


def test_projection_without_memory_provider_keeps_original_row_fallback():
    model,provider=model_for(0)
    model.weight_memory=None
    called=[]
    def projection(name,row,*,device="cpu",block_rows=256):
        called.append((name,block_rows))
        return provider._compute(name,row)
    model.projection=projection
    rows=hidden(3)
    actual=model.projection_batch("blk.0.ffn_gate.weight",rows,block_rows=11)
    expected=torch.stack([provider._compute("blk.0.ffn_gate.weight",row) for row in rows])
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert called==[("blk.0.ffn_gate.weight",11)]*3
