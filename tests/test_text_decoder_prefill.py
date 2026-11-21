"""Causal chunk scheduling, state publication, and bounded admission checks."""
from dataclasses import dataclass
from types import SimpleNamespace
import pytest
torch=pytest.importorskip("torch")
from qin.gguf_native import GGUFWeightError
from qin.qwen35_text_decoder import (Qwen35NativeTextDecoder,
    Qwen35NativeTextState,QINPrefillCancelled,LANGUAGE_BLOCKS)
from qin.qwen35_topology import Qwen35Topology


@dataclass(frozen=True)
class LayerState:
    history: tuple=()
    @property
    def length(self):
        return len(self.history)


class CausalLayer:
    def forward_step(self,x,state,layer,*,device):
        # Depend on the full preceding token sequence at this layer. The
        # state is immutable so cancellation must not leak partial updates.
        prior=sum(state.history[-3:])
        output=(x+prior+(layer+1)/128)/2
        return output,LayerState(state.history+(float(x[0]),))

    def forward_batch(self,rows,state,layer,*,device):
        outputs=[]
        for row in rows:
            output,state=self.forward_step(row,state,layer,device=device)
            outputs.append(output)
        return torch.stack(outputs),state


def decoder():
    result=object.__new__(Qwen35NativeTextDecoder)
    result.device="cpu"
    result.vocab_size=128
    result.checkpoint_key=("synthetic",123,456)
    result.topology=Qwen35Topology()
    result.delta=result.attention=CausalLayer()
    result.weight_memory=None
    result.embed_token=lambda token: torch.tensor([token/16,token/32],dtype=torch.float32)
    result.logits=lambda x: torch.cat((x,-x))
    result.new_state=lambda: Qwen35NativeTextState(
        [LayerState() for _ in range(LANGUAGE_BLOCKS)],checkpoint_key=result.checkpoint_key)
    return result


@pytest.mark.parametrize("tokens",[[1],[3,7],[5,2,4,9,6,2,7,1],[1]*16])
def test_chunk_equals_serial_after_nonempty_prefix(tokens):
    engine=decoder()
    _,initial,_=engine.forward_token(11)
    _,initial,_=engine.forward_token(13,initial)
    serial=initial
    for token in tokens:
        expected,serial,expected_logits=engine.forward_token(token,serial)
    actual,chunk,actual_logits=engine.forward_tokens(tokens,initial)
    assert torch.equal(actual,expected)
    assert torch.equal(actual_logits,expected_logits)
    assert chunk==serial
    assert initial.position==2
    assert all(layer.length==2 for layer in initial.layers)


def test_chunk_refreshes_headroom_and_only_computes_last_logits():
    engine=decoder()
    calls=[]
    engine.weight_memory=SimpleNamespace(assert_source=lambda:calls.append("source"),
                                        begin_token=lambda:calls.append("headroom"))
    engine.logits=lambda x:calls.append("logits") or x
    _,state,logits=engine.forward_tokens([1,2,3])
    assert state.position==3 and logits is not None
    assert calls.count("headroom")==LANGUAGE_BLOCKS
    assert calls.count("source")==2
    assert calls.count("logits")==1
    _,_,logits=engine.forward_tokens([1],state,include_logits=False)
    assert logits is None and calls.count("logits")==1


def test_cancel_discards_partial_chunk_and_leaves_input_state_unchanged():
    engine=decoder()
    initial=engine.new_state()
    visited=[]
    def callback(layer,x,kind):
        visited.append(layer)
    with pytest.raises(QINPrefillCancelled):
        engine.forward_tokens([1,2,3],initial,cancel=lambda:len(visited)==3,on_block=callback)
    assert visited==[0,1,2]
    assert initial.position==0
    assert all(layer.history==() for layer in initial.layers)
    _,resumed,_=engine.forward_tokens([1,2,3],initial)
    assert resumed.position==3


@pytest.mark.parametrize("tokens",[[],[1]*17,[True],[-1],[128],[1.0],iter([1])])
def test_bad_chunk_rejected_before_state_creation(tokens):
    engine=decoder()
    engine.new_state=lambda:(_ for _ in ()).throw(AssertionError("state allocated"))
    with pytest.raises(GGUFWeightError):
        engine.forward_tokens(tokens)


def test_wrong_state_context_and_cancellation_contract_rejected():
    engine=decoder()
    state=engine.new_state()
    state.checkpoint_key=("other",123,456)
    with pytest.raises(GGUFWeightError,match="different checkpoint"):
        engine.forward_tokens([1],state)
    state=engine.new_state()
    state.position=2047
    with pytest.raises(GGUFWeightError,match="bounded context"):
        engine.forward_tokens([1,2],state)
    with pytest.raises(GGUFWeightError,match="callable"):
        engine.forward_tokens([1],cancel=True)
