"""State lifetime and byte streaming checks independent of real model weights."""
import threading
import pytest
torch=pytest.importorskip("torch")
from qin.runtime import QINRuntime


class Memory:
    def __init__(self):
        self.calls=0
    def stats(self):
        return {"projection_calls":self.calls,"host_resident_bytes":100}


class Decoder:
    def __init__(self):
        self.weight_memory=Memory()
        self.inputs=[]
    def forward_token(self,token,state,include_logits=True):
        self.inputs.append(token)
        self.weight_memory.calls+=1
        output=torch.full((248047,),-10.) if include_logits else None
        if output is not None:
            output[{65:1,1:2,2:3,3:248046}.get(token,248046)]=10.
        return None,(state or 0)+1,output
    def close(self):
        pass


class Tokenizer:
    def encode(self,text,**kwargs):
        return [{"G":1,"H":2,"I":3}.get(c,ord(c)) for c in text]
    def decode_bytes(self,ids):
        return b"".join({1:b"b\xe2",2:b"\x82",3:b"\xac"}[i] for i in ids)


def runtime():
    value=QINRuntime.__new__(QINRuntime)
    value.decoder=Decoder()
    value.tokenizer=Tokenizer()
    value.model="test"
    value.device="cpu"
    value.max_context=128
    value._lock=threading.Lock()
    value._closed=False
    value._last_generation=None
    value.initialization_seconds=0
    value.stop_ids={248044,248046}
    value.reset_sequence()
    return value


def test_native_state_carry_and_utf8_token_boundaries():
    engine=runtime()
    events=list(engine.stream("A",max_new_tokens=8))
    assert "".join(x["text"] for x in events if x["type"]=="token")=="b\u20ac"
    assert events[-1]["text"]=="b\u20ac"
    assert events[-1]["finish_reason"]=="stop"
    assert engine.decoder.inputs==[65,1,2,3]
    assert engine._processed_ids==[65,1,2,3]
    assert not engine._lock.locked()


def test_matching_prefix_reuses_state_and_unrelated_prompt_resets():
    engine=runtime()
    engine.generate("A",max_new_tokens=8)
    next_result=engine.generate("AGHIJ",max_new_tokens=2)
    assert next_result["metrics"]["reused_prefix_tokens"]==4
    assert engine.decoder.inputs==[65,1,2,3,74]
    fresh=engine.generate("Z",max_new_tokens=2)
    assert fresh["metrics"]["reused_prefix_tokens"]==0
    assert engine._processed_ids==[90]
    assert engine.decoder.weight_memory.calls==6


def test_closed_stream_releases_lock_and_discards_partial_sequence():
    engine=runtime()
    events=engine.stream("A",max_new_tokens=8)
    next(events)
    assert engine._lock.locked()
    events.close()
    assert not engine._lock.locked()
    assert engine._state is None


def test_context_and_generation_bounds():
    engine=runtime()
    with pytest.raises(ValueError):
        list(engine.stream("A"*128,max_new_tokens=1))
    with pytest.raises(ValueError):
        list(engine.stream("A",temperature=float("nan")))
    with pytest.raises(ValueError):
        list(engine.stream("A",max_new_tokens=0))
    assert engine.decoder.inputs==[]


def test_closing_after_done_retains_completed_sequence_prefix():
    engine=runtime()
    events=engine.stream("A",max_new_tokens=8)
    for event in events:
        if event["type"]=="done":
            break
    events.close()
    assert engine._processed_ids==[65,1,2,3]
    assert not engine._lock.locked()


def test_cancel_before_prefill_does_not_touch_weights():
    engine=runtime()
    event=threading.Event()
    event.set()
    done=list(engine.stream("A",cancel=event))[-1]
    assert done["finish_reason"]=="cancelled"
    assert done["usage"]["completion_tokens"]==0
    assert engine.decoder.inputs==[]


def test_cancelled_prefill_prefix_without_logits_is_recomputed():
    engine=runtime()
    engine._state=1
    engine._processed_ids=[65]
    engine._logits=None
    result=engine.generate("A",max_new_tokens=8)
    assert result["text"]=="b\u20ac"
    assert result["metrics"]["reused_prefix_tokens"]==0


def test_counter_failure_does_not_leave_generation_locked():
    engine=runtime()
    def fail():
        raise RuntimeError("counter failed")
    engine.decoder.weight_memory.stats=fail
    with pytest.raises(RuntimeError,match="counter failed"):
        list(engine.stream("A"))
    assert not engine._lock.locked()
