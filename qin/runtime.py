"""Resident QIN inference session over a bounded SSD/RAM/VRAM weight store.

The selected checkpoint's existing decoder is reused. This module owns its
weight lifetime, tokenizer, recurrent/KV state, and token-generation loop.
It never delegates model execution to another inference server.
"""
from __future__ import annotations

import codecs
import math
import threading
import time

from .qwen35_checkpoint import MODEL_ID


class QINRuntime:
    def __init__(self,checkpoint=None,*,device="cuda",host_budget_gib=24,
                 gpu_budget_gib=6,pinned_host_budget_gib=0,workspace_mib=256,
                 max_context=2048,prefill_chunk_size=1,
                 host_transfer_mode="blocking",kernel_variant="legacy"):
        import torch
        from .gguf_tokenizer import Qwen35GGUFTokenizer
        from .qwen35_text_decoder import Qwen35NativeTextDecoder
        if type(host_transfer_mode) is not str or host_transfer_mode not in (
                "blocking","staged_blocking","staged_async","pipelined_async"):
            raise ValueError("host transfer mode must be blocking, staged_blocking, staged_async or pipelined_async")
        if type(kernel_variant) is not str or kernel_variant not in ("legacy","streamlined"):
            raise ValueError("kernel variant must be legacy or streamlined")
        if device not in ("cpu","cuda"):
            raise ValueError("device must be cpu or cuda")
        if type(max_context)!=int or not 1<=max_context<=2048:
            raise ValueError("context limit must be between 1 and 2048")
        if type(prefill_chunk_size)!=int or not 1<=prefill_chunk_size<=16:
            raise ValueError("prefill chunk size must be between 1 and 16")
        for value,label in ((host_budget_gib,"host"),(gpu_budget_gib,"GPU"),
                            (pinned_host_budget_gib,"pinned host")):
            if isinstance(value,bool) or not math.isfinite(value) or value<0:
                raise ValueError(label+" memory budget must be finite and nonnegative")
        if pinned_host_budget_gib>host_budget_gib:
            raise ValueError("pinned host memory budget must not exceed host memory budget")
        if not 16<=workspace_mib<=1024:
            raise ValueError("decode workspace must be 16..1024 MiB")
        torch.set_num_threads(4)
        if device=="cuda":
            torch.backends.cuda.matmul.allow_tf32=False
        started=time.perf_counter()
        self.decoder=Qwen35NativeTextDecoder(checkpoint,device=device,
            memory_config={"host_budget_bytes":int(host_budget_gib*(1<<30)),
                           "pinned_host_budget_bytes":int(pinned_host_budget_gib*(1<<30)),
                           "gpu_budget_bytes":int(gpu_budget_gib*(1<<30)),
                           "workspace_bytes":int(workspace_mib*(1<<20)),
                           "host_transfer_mode":host_transfer_mode,
                           "kernel_variant":kernel_variant})
        try:
            self.tokenizer=Qwen35GGUFTokenizer(self.decoder.checkpoint)
        except BaseException:
            self.decoder.close()
            raise
        self.model=MODEL_ID
        self.device=device
        self.max_context=max_context
        self.prefill_chunk_size=prefill_chunk_size
        self._lock=threading.Lock()
        self._state=None
        self._logits=None
        self._processed_ids=[]
        self._closed=False
        self._last_generation=None
        self.initialization_seconds=time.perf_counter()-started
        self.stop_ids=set(self.tokenizer.stop_token_ids)

    def status(self):
        return {"model":self.model,"engine":"qin_native",
                "device":self.device,"ready":not self._closed,
                "busy":self._lock.locked(),"context_limit":self.max_context,
                "prefill_chunk_size":getattr(self,"prefill_chunk_size",1),
                "cached_sequence_tokens":len(self._processed_ids),
                "initialization_seconds":self.initialization_seconds,
                "weight_memory":self.decoder.weight_memory.stats(),
                "last_generation":self._last_generation}

    def reset_sequence(self):
        self._state=None
        self._logits=None
        self._processed_ids=[]

    def _prompt_ids(self,prompt,messages):
        if (prompt is None)==(messages is None):
            raise ValueError("supply either prompt or messages")
        if messages is not None:
            text=self.tokenizer.chat_prompt(messages)
            return self.tokenizer.encode(text,parse_special=True)
        if not isinstance(prompt,str) or not prompt or len(prompt)>32768:
            raise ValueError("prompt must contain 1..32768 characters")
        return self.tokenizer.encode(prompt)

    def stream(self,prompt=None,*,messages=None,max_new_tokens=64,
               temperature=0.0,cancel=None):
        """Yield UTF-8-safe token events followed by measured completion data.

        A matching processed prefix reuses its recurrent/KV state. Unrelated
        requests start a new sequence while retaining the shared weight cache.
        """
        import torch
        from .qwen35_text_decoder import QINPrefillCancelled
        if self._closed:
            raise RuntimeError("QIN runtime is closed")
        if type(max_new_tokens)!=int or not 1<=max_new_tokens<=256:
            raise ValueError("max_new_tokens must be between 1 and 256")
        if isinstance(temperature,bool) or not isinstance(temperature,(int,float)) or not math.isfinite(temperature) or not 0<=temperature<=2:
            raise ValueError("temperature must be between 0 and 2")
        ids=self._prompt_ids(prompt,messages)
        if not ids or len(ids)+max_new_tokens>self.max_context:
            raise ValueError("prompt and requested output exceed the context limit")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("QIN is already serving a generation")
        cancelled=lambda: cancel is not None and cancel.is_set()
        started=time.perf_counter()
        generated=[]
        fragments=[]
        first_token_seconds=None
        token_seconds=[]
        finish_reason="length"
        utf8=codecs.getincrementaldecoder("utf-8")("replace")
        try:
            before=self.decoder.weight_memory.stats()
            matched=(self._state is not None and
                     len(self._processed_ids)<=len(ids) and
                     ids[:len(self._processed_ids)]==self._processed_ids and
                     (len(self._processed_ids)<len(ids) or self._logits is not None))
            if not matched:
                self.reset_sequence()
            reused=len(self._processed_ids)
            with torch.inference_mode():
                forward_tokens=getattr(self.decoder,"forward_tokens",None)
                chunk_size=getattr(self,"prefill_chunk_size",1) if callable(forward_tokens) else 1
                try:
                    for index in range(reused,len(ids),chunk_size):
                        if cancelled():
                            raise QINPrefillCancelled("prefill cancelled")
                        end=min(index+chunk_size,len(ids))
                        chunk=ids[index:end]
                        if len(chunk)==1:
                            _,state,logits=self.decoder.forward_token(
                                chunk[0],self._state,include_logits=end==len(ids))
                        else:
                            _,state,logits=forward_tokens(chunk,self._state,
                                include_logits=end==len(ids),cancel=cancelled)
                        if cancelled():
                            raise QINPrefillCancelled("prefill cancelled")
                        # A failed or interrupted chunk never becomes a reusable
                        # prefix. The decoder does not mutate the incoming state.
                        self._state,self._logits=state,logits
                        self._processed_ids.extend(chunk)
                    if cancelled():
                        raise QINPrefillCancelled("prefill cancelled")
                except QINPrefillCancelled:
                    self.reset_sequence()
                    finish_reason="cancelled"
                prefill_seconds=time.perf_counter()-started
                if finish_reason!="cancelled":
                    for step in range(max_new_tokens):
                        if cancelled():
                            finish_reason="cancelled"
                            break
                        step_started=time.perf_counter()
                        if self._logits is None or not bool(torch.isfinite(self._logits).all()):
                            raise RuntimeError("native decoder did not produce finite logits")
                        if temperature==0:
                            token=int(self._logits.argmax().item())
                        else:
                            probabilities=torch.softmax(self._logits/temperature,dim=-1)
                            token=int(torch.multinomial(probabilities,1).item())
                        generated.append(token)
                        if first_token_seconds is None:
                            first_token_seconds=time.perf_counter()-started
                        if token in self.stop_ids:
                            finish_reason="stop"
                            break
                        text=utf8.decode(self.tokenizer.decode_bytes([token]),final=False)
                        fragments.append(text)
                        yield {"type":"token","text":text,"token_id":token}
                        if step+1<max_new_tokens and not cancelled():
                            _,self._state,self._logits=self.decoder.forward_token(
                                token,self._state,include_logits=True)
                            self._processed_ids.append(token)
                            token_seconds.append(time.perf_counter()-step_started)
                tail=utf8.decode(b"",final=True)
                if tail:
                    fragments.append(tail)
                    yield {"type":"token","text":tail,"token_id":None}
            elapsed=time.perf_counter()-started
            after=self.decoder.weight_memory.stats()
            delta={k:after[k]-v for k,v in before.items()
                   if isinstance(v,(int,float)) and not isinstance(v,bool)
                   and isinstance(after.get(k),(int,float))}
            metrics={"elapsed_seconds":elapsed,"prefill_seconds":prefill_seconds,
                     "time_to_first_token_seconds":first_token_seconds,
                     "decode_step_seconds":token_seconds,
                     "decode_tokens_per_second":len(token_seconds)/sum(token_seconds)
                         if token_seconds and sum(token_seconds)>0 else None,
                     "reused_prefix_tokens":reused,
                     "weight_memory":after,"memory_counter_delta":delta,
                     "native_qin":True,"ollama_inference_used":False}
            result={"type":"done","model":self.model,"text":"".join(fragments),
                    "token_ids":generated,
                    "usage":{"prompt_tokens":len(ids),"completion_tokens":len(generated),
                             "total_tokens":len(ids)+len(generated)},
                    "finish_reason":finish_reason,"metrics":metrics}
            self._last_generation=result
        except BaseException:
            self.reset_sequence()
            raise
        finally:
            self._lock.release()
        yield result

    def generate(self,prompt=None,**kwargs):
        result=None
        for event in self.stream(prompt,**kwargs):
            if event["type"]=="done":
                result=event
        return result

    def close(self):
        if self._lock.locked():
            raise RuntimeError("wait for current generation before closing QIN")
        if not self._closed:
            self.reset_sequence()
            self.decoder.close()
            self._closed=True
