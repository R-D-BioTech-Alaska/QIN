"""Qualify bounded prompt reuse against the existing serial memory engine.

No independent engine is invoked. The installed source remains read-only.
All cases use one resident runtime and reset sequence state before timing.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import threading
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from compare_memory_runtime_20261121 import capacity,identity,no_listener
from qin.runtime import QINRuntime
from qin.device_memory import NvmlDeviceMemory,cuda_device_uuid
from qin.learned_projection import attach_learned_projection
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS

ENGLISH="The capital of Alaska is"
CHAT=[{"role":"user","content":"What is 17 multiplied by 19? Answer with the integer only."}]


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_hashes(state):
    result=[]
    for layer in state.layers:
        fields=("conv","memory") if hasattr(layer,"memory") else ("keys","values")
        result.append({name:digest(getattr(layer,name)) for name in fields})
    return {"position":state.position,"completed_layers":state.completed_layers,"layers":result}


def run_case(runtime,label,chunk,kwargs,monitor,deadline):
    import torch
    import psutil
    no_listener()
    if time.perf_counter()>=deadline:
        raise TimeoutError("deadline before "+label)
    input_ids=runtime._prompt_ids(kwargs.get("prompt"),kwargs.get("messages"))
    runtime.reset_sequence()
    runtime.prefill_chunk_size=chunk
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before=runtime.decoder.weight_memory.stats()
    samples={"global_used_max_bytes":0,"process_rss_max_bytes":0,"errors":[]}
    stop,cancel=threading.Event(),threading.Event()
    process=psutil.Process()
    def sample():
        while not stop.is_set():
            try:
                samples["global_used_max_bytes"]=max(samples["global_used_max_bytes"],monitor.read()["used_bytes"])
                samples["process_rss_max_bytes"]=max(samples["process_rss_max_bytes"],process.memory_info().rss)
            except Exception as exc:
                samples["errors"].append(str(exc))
                break
            stop.wait(.25)
    watcher=threading.Thread(target=sample,daemon=True)
    timer=threading.Timer(max(.01,deadline-time.perf_counter()),cancel.set)
    watcher.start();timer.start()
    print("CASE_START "+label,flush=True)
    start=time.perf_counter()
    try:
        result=runtime.generate(**kwargs,temperature=0,cancel=cancel)
        torch.cuda.synchronize()
    finally:
        elapsed=time.perf_counter()-start
        timer.cancel();stop.set();watcher.join(timeout=2)
    if result["finish_reason"]=="cancelled":
        raise TimeoutError("case cancelled at deadline: "+label)
    expected_processed=input_ids+result["token_ids"][:-1]
    if (runtime._processed_ids!=expected_processed or runtime._state.position!=len(expected_processed)
            or result["usage"]!={"prompt_tokens":len(input_ids),"completion_tokens":len(result["token_ids"]),
                                "total_tokens":len(input_ids)+len(result["token_ids"])}
            or not 1<=len(result["token_ids"])<=kwargs["max_new_tokens"]
            or result["finish_reason"] not in ("stop","length")):
        raise RuntimeError("prompt/state/token accounting mismatch: "+label)
    if kwargs.get("prompt")==ENGLISH and (len(result["token_ids"])!=8 or result["finish_reason"]!="length"):
        raise RuntimeError("English case did not complete eight requested tokens")
    if "messages" in kwargs and result["finish_reason"]!="stop":
        raise RuntimeError("chat case did not reach its stop token")
    after=runtime.decoder.weight_memory.stats()
    record={"label":label,"prefill_chunk_size":chunk,"request":kwargs,"input_token_ids":input_ids,"result":result,
        "synchronized_wall_seconds":elapsed,"memory_before":before,"memory_after":after,
        "host_to_device_bytes_delta":after["host_to_device_bytes"]-before["host_to_device_bytes"],
        "source_fetch_bytes_delta":after["source_fetch_bytes"]-before["source_fetch_bytes"],
        "final_logits_sha256":digest(runtime._logits),"final_state":state_hashes(runtime._state),
        "processed_token_ids":list(runtime._processed_ids),"observed_memory":samples,
        "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes":torch.cuda.max_memory_reserved()}
    print("CASE_COMPLETE "+json.dumps({"label":label,"seconds":elapsed,
        "prefill_seconds":result["metrics"]["prefill_seconds"],"ids":result["token_ids"]}),flush=True)
    return record


def exact_pair(left,right):
    return (left["result"]["token_ids"]==right["result"]["token_ids"] and
            left["result"]["text"]==right["result"]["text"] and
            left["result"]["finish_reason"]==right["result"]["finish_reason"] and
            left["final_logits_sha256"]==right["final_logits_sha256"] and
            left["final_state"]==right["final_state"] and
            left["processed_token_ids"]==right["processed_token_ids"])


def main():
    import torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--max-seconds",type=int,default=600)
    args=parser.parse_args()
    if Path(args.output).name!=args.output or not args.output.endswith(".json") or not 180<=args.max_seconds<=900:
        raise ValueError("new JSON basename and 180..900 seconds required")
    output=ROOT/"benchmarks/results"/args.output
    if output.exists():
        raise FileExistsError("preserve previous receipt")
    checkpoint=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
    original_path=ROOT/"benchmarks/results/qin_matched_memory_runtime_20261121_r1.json"
    if hashlib.sha256(original_path.read_bytes()).hexdigest()!="94394edecb897d299ce1184f084c250d1fe4e735c2135845e147cb46d03015d7":
        raise RuntimeError("original memory comparison receipt changed")
    original=json.loads(original_path.read_text())
    original_english=next(c for c in original["cases"] if c["label"]=="candidate_english_warm")
    artifact=ROOT/"runtime/structured/qin_learned_projection_distillation_20261121_r1.json"
    start=time.perf_counter();deadline=start+args.max_seconds
    runtime=None;failure=None
    receipt={"schema":"qin.prompt_batch_qualification.v1","started_utc":datetime.now(timezone.utc).isoformat(),
        "benchmark_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"qin").glob("*.py")},
        "source_identity_before":identity(checkpoint),"declared_checkpoint_sha256":EXPECTED_BLOB_DIGESTS[0],
        "full_checkpoint_sha256_recomputed":False,"ollama_called":False,"source_counter_is_physical_disk_io":False,
        "cold_means_empty_qin_caches":True,"os_file_cache_flushed":False,"cases":[],"qualified":False}
    try:
        with NvmlDeviceMemory(cuda_device_uuid(torch.cuda.current_device())) as monitor:
            receipt["initial_global_memory"]=capacity(monitor,int(7.5*(1<<30)))
            runtime=QINRuntime(checkpoint,device="cuda",host_budget_gib=24,gpu_budget_gib=6,
                pinned_host_budget_gib=12,workspace_mib=256,max_context=512,prefill_chunk_size=1)
            receipt["initialization_seconds"]=runtime.initialization_seconds
            plans=[("serial_cold_one",1,{"prompt":" \u0627\u0644\u0645\u0637","max_new_tokens":1}),
                ("serial_english",1,{"prompt":ENGLISH,"max_new_tokens":8}),
                ("batch_english",8,{"prompt":ENGLISH,"max_new_tokens":8}),
                ("serial_chat",1,{"messages":CHAT,"max_new_tokens":8}),
                ("batch_chat",8,{"messages":CHAT,"max_new_tokens":8})]
            for label,chunk,request in plans:
                receipt["cases"].append(run_case(runtime,label,chunk,request,monitor,deadline))
                if label.startswith("batch_"):
                    baseline=next(c for c in receipt["cases"] if c["label"]==label.replace("batch_","serial_"))
                    if not exact_pair(baseline,receipt["cases"][-1]):
                        raise RuntimeError("exact IDs, final logits, or full causal state mismatch: "+label)
            no_listener()
            if time.perf_counter()>=deadline:
                raise TimeoutError("deadline before cancellation probe")
            runtime.reset_sequence();runtime.prefill_chunk_size=8
            cancel=threading.Event()
            original_forward=runtime.decoder.forward_tokens
            cancel_before=runtime.decoder.weight_memory.stats()
            cancellation_layers=[]
            def after_layer(layer,hidden,kind):
                cancellation_layers.append(layer)
                cancel.set()
            def interrupted_forward(tokens,state=None,**kwargs):
                return original_forward(tokens,state,on_block=after_layer,**kwargs)
            runtime.decoder.forward_tokens=interrupted_forward
            cancel_start=time.perf_counter()
            try:
                cancelled=runtime.generate(messages=CHAT,max_new_tokens=8,cancel=cancel)
                torch.cuda.synchronize()
            finally:
                runtime.decoder.forward_tokens=original_forward
            cancel_after=runtime.decoder.weight_memory.stats()
            receipt["prefill_cancel"]={"elapsed_seconds":time.perf_counter()-cancel_start,
                "completed_layers":cancellation_layers,
                "projection_batches_delta":cancel_after["projection_batches"]-cancel_before["projection_batches"],
                "result":cancelled,"state_discarded":runtime._state is None and runtime._logits is None and runtime._processed_ids==[]}
            if (not receipt["prefill_cancel"]["state_discarded"] or cancelled["finish_reason"]!="cancelled"
                    or cancelled["token_ids"] or cancellation_layers!=[0]
                    or receipt["prefill_cancel"]["projection_batches_delta"]<=0):
                raise RuntimeError("active prefill cancellation did not discard the incomplete chunk")
            attach_learned_projection(runtime.decoder,artifact,mode="shadow")
            receipt["cases"].append(run_case(runtime,"batch_shadow_english",8,
                {"prompt":ENGLISH,"max_new_tokens":8},monitor,deadline))
            cases={c["label"]:c for c in receipt["cases"]}
            english,chat=cases["batch_english"],cases["batch_chat"]
            shadow=cases["batch_shadow_english"]["memory_after"]["structured"]
            all_cases=receipt["cases"]
            gates={"english_pair_bit_exact":exact_pair(cases["serial_english"],english),
                "chat_pair_bit_exact":exact_pair(cases["serial_chat"],chat),
                "historical_english_ids_and_logits":english["result"]["token_ids"]==original_english["result"]["token_ids"] and english["final_logits_sha256"]==original_english["final_logits_sha256"],
                "chat_answer_correct":chat["result"]["text"]=="323",
                "shadow_pair_bit_exact":exact_pair(english,cases["batch_shadow_english"]),
                "shadow_all_native_tokens_audited":shadow["attempts"]==len(cases["batch_shadow_english"]["processed_token_ids"]) and shadow["replacements"]==0 and shadow["candidate_errors"]==0 and shadow["shadow_calls"]==shadow["attempts"] and shadow["fallbacks"]==0,
                "budgets_respected":all(c["memory_after"][t+"_resident_bytes"]<=c["memory_after"][t+"_budget_bytes"] for c in all_cases for t in ("host","gpu","pinned_host")),
                "workspace_respected":all(c["memory_after"]["peak_decode_workspace_estimate"]<=c["memory_after"]["workspace_budget_bytes"] for c in all_cases),
                "observations_valid":all(not c["observed_memory"]["errors"] for c in all_cases),
                "warm_source_only_embeddings":all(c["source_fetch_bytes_delta"]==len(c["processed_token_ids"])*runtime.decoder.reader.tensor_info("token_embd.weight")["row_bytes"] for c in all_cases[1:]),
                "no_prefix_shortcuts":all(c["result"]["metrics"]["reused_prefix_tokens"]==0 for c in all_cases),
                "batch_executed":all(c["memory_after"].get("projection_batches",0)>c["memory_before"].get("projection_batches",0) for c in (english,chat)),
                "chat_h2d_reduced":chat["host_to_device_bytes_delta"]<.5*cases["serial_chat"]["host_to_device_bytes_delta"],
                "chat_prefill_improved":chat["result"]["metrics"]["prefill_seconds"]<cases["serial_chat"]["result"]["metrics"]["prefill_seconds"],
                "prefill_cancel_state_discarded":receipt["prefill_cancel"]["state_discarded"]}
            receipt.update(gates=gates,qualified=all(gates.values()),
                chat_prefill_speedup=cases["serial_chat"]["result"]["metrics"]["prefill_seconds"]/chat["result"]["metrics"]["prefill_seconds"],
                chat_h2d_fraction=chat["host_to_device_bytes_delta"]/cases["serial_chat"]["host_to_device_bytes_delta"],
                arabic_reference_parity_established=False,learned_replacement_admitted=False)
    except Exception as exc:
        failure=exc
        receipt["failure"]={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc(limit=8)}
    finally:
        try:
            if runtime is not None:runtime.close()
            receipt["runtime_closed"]=True
        except Exception as exc:
            failure=failure or exc;receipt["cleanup_error"]=str(exc)
        try:
            receipt["source_identity_after"]=identity(checkpoint)
            receipt["source_identity_unchanged"]=receipt["source_identity_before"]==receipt["source_identity_after"]
        except OSError as exc:
            receipt["source_identity_after_error"]=str(exc)
            receipt["source_identity_unchanged"]=False
        receipt["elapsed_seconds"]=time.perf_counter()-start
        receipt["qualified"] &= failure is None and receipt["source_identity_unchanged"] and receipt["elapsed_seconds"]<=args.max_seconds
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open("x",encoding="utf-8") as handle:
            json.dump(receipt,handle,indent=2,allow_nan=False)
        print("RESULT "+str(output),flush=True)
    if failure:raise failure
    return 0 if receipt["qualified"] else 1


if __name__=="__main__":
    raise SystemExit(main())
