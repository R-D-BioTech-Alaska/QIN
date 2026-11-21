"""Exercise the owner's running QIN HTTP application with real inference."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def request(path,payload=None,port=8261):
    data=None if payload is None else json.dumps(payload).encode("utf-8")
    req=urllib.request.Request(f"http://127.0.0.1:{port}"+path,data=data,
        headers={"Content-Type":"application/json"},method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req,timeout=1200) as response:
        return response.status,response.headers.get_content_type(),response.read(8*1024*1024)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    parser.add_argument("--port",type=int,default=8261)
    args=parser.parse_args()
    if not args.output.endswith(".json") or Path(args.output).name!=args.output or "\\" in args.output:
        parser.error("output must be a new JSON basename")
    target=Path(__file__).parent/"results"/args.output
    if target.exists():
        raise FileExistsError(target)
    prompt="What is 17 multiplied by 19? Answer with the integer only."
    receipt={"schema":"qin.live_memory_server_verification.v1","port":args.port,
             "prompt":prompt,"passed":False}
    started=time.perf_counter()
    try:
        from qin.qwen35_checkpoint import MODEL_ID
        code,mime,body=request("/health",port=args.port)
        receipt["health"]=json.loads(body)
        code,mime,body=request("/",port=args.port)
        receipt["ui_served"]=code==200 and mime=="text/html" and b"Message QIN" in body
        code,mime,body=request("/api/status",port=args.port)
        status=json.loads(body)
        receipt["status_before"]=status
        if status.get("model")!=MODEL_ID or status.get("engine")!="qin_native":
            raise RuntimeError("the listener is not the selected native QIN model")
        # Reference inference is safe here only before this QIN service has
        # admitted GPU weight tensors. Unload reference before native work.
        memory=status["weight_memory"]
        if memory["gpu_resident_bytes"]==0:
            from qin.gguf_tokenizer import Qwen35GGUFTokenizer
            from qin.qwen38_reference import _request_json
            tokenizer=Qwen35GGUFTokenizer()
            rendered=tokenizer.chat_prompt([{"role":"user","content":prompt}])
            reference=_request_json("/api/generate",{
                "model":MODEL_ID,"prompt":rendered,"raw":True,"stream":False,
                "think":False,"keep_alive":0,
                "options":{"num_predict":8,"temperature":0,"num_ctx":512,
                           "repeat_penalty":1.0,"repeat_last_n":0,"seed":20261121}},timeout=240)
            receipt["reference"]={k:reference.get(k) for k in (
                "model","response","done","done_reason","prompt_eval_count","eval_count")}
            receipt["rendered_prompt_tokens"]=len(tokenizer.encode(rendered,parse_special=True))
            print("LIVE_REFERENCE "+json.dumps(receipt["reference"]),flush=True)
        payload={"model":MODEL_ID,"messages":[{"role":"user","content":prompt}],
                 "stream":True,"temperature":0,"max_tokens":8}
        data=json.dumps(payload).encode("utf-8")
        req=urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=data,headers={"Content-Type":"application/json"})
        pieces=[]
        final=None
        done=False
        with urllib.request.urlopen(req,timeout=1200) as response:
            receipt["sse_content_type"]=response.headers.get_content_type()
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                value=line[6:].strip()
                if value==b"[DONE]":
                    done=True
                    break
                event=json.loads(value)
                if "error" in event:
                    raise RuntimeError(event["error"]["message"])
                choice=event["choices"][0]
                text=choice.get("delta",{}).get("content","")
                if text:
                    pieces.append(text)
                    print("LIVE_TOKEN "+json.dumps({"text":text,"elapsed_seconds":time.perf_counter()-started}),flush=True)
                if choice.get("finish_reason") is not None:
                    final=event
        output="".join(pieces)
        receipt["native_output"]=output
        receipt["sse_done"]=done
        receipt["final_event"]=final
        code,mime,body=request("/api/status",port=args.port)
        receipt["status_after"]=json.loads(body)
        reference=receipt.get("reference")
        receipt["reference_exact_text_match"]=(output==reference.get("response")) if reference else None
        receipt["arithmetic_answer_correct"]=output.strip()=="323"
        receipt["passed"]=bool(done and final and receipt["ui_served"] and
            receipt["arithmetic_answer_correct"] and receipt["reference_exact_text_match"] and
            not receipt["status_after"]["server"]["busy"])
    except Exception as exc:
        receipt["error"]={"type":type(exc).__name__,"message":str(exc)}
        raise
    finally:
        receipt["elapsed_seconds"]=time.perf_counter()-started
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("x",encoding="utf-8") as handle:
            json.dump(receipt,handle,indent=2,ensure_ascii=True)
            handle.write("\n")
        print("LIVE_RECEIPT "+json.dumps({"path":str(target),"passed":receipt["passed"],
              "elapsed_seconds":receipt["elapsed_seconds"]}),flush=True)
    return 0 if receipt["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
