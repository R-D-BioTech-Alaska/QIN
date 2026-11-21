"""QIN independent structured-weight research CLI."""
from __future__ import annotations
import argparse,json
from . import __version__

def main(argv=None):
    cli=argparse.ArgumentParser(prog="qin")
    sub=cli.add_subparsers(dest="command",required=True)
    sub.add_parser("status")
    demo=sub.add_parser("subbit-demo",help="Probe logical coefficients without dense allocation")
    demo.add_argument("--bits",type=int,default=20)
    demo.add_argument("--banks",type=int,default=2)
    demo.add_argument("--index",type=int,default=42)
    pre=sub.add_parser("model-preflight",help="Inspect your installed abliterated Qwen3-Coder checkpoint; read-only")
    pre.add_argument("--blob",default=None)
    pre.add_argument("--manifest",default=None)
    expert=sub.add_parser("abliterated-expert",help="Run one real Qwen3-Coder MoE expert with QIN-native decoding")
    expert.add_argument("--layer",type=int,default=0)
    expert.add_argument("--expert",type=int,default=0)
    expert.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    expert.add_argument("--blob",default=None)
    target=sub.add_parser("qwen38-model-info",help="Verify exact installed Qwen3.8 abliterated reference target")
    stage=sub.add_parser("qwen38-checkpoint",help="Verify staged exact Qwen3.8 GGUF blobs and optionally run native tensor probe")
    stage.add_argument("--directory",default=None)
    stage.add_argument("--verify-sha256",action="store_true")
    stage.add_argument("--probe-row",action="store_true")
    target=sub.add_parser("qwen38-reference",help="Evaluate exact Qwen3.8 baseline through local Ollama (NOT native QIN)")
    target.add_argument("--prompt",default="What is 17 multiplied by 19? Answer with the integer only.")
    target.add_argument("--max-tokens",type=int,default=24)
    native=sub.add_parser("qwen38-native-token",help="EXPERIMENT: run real staged Qwen3.8 token ID through native layer prefix / output head")
    native.add_argument("--token-id",type=int,default=151644)
    native.add_argument("--layers",type=int,default=4)
    native.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=cli.parse_args(argv)
    if args.command=="status":
        print(json.dumps({"version":__version__,"subbit_mpo":True,
          "tripair_coherent_control":True,"brain_lexical_six_trit":True,
          "qwen4_full_local_decoder":False,"trained_multi_trillion_model":False,
          "primary_local_model":"huihui_ai/Qwen3.8-abliterated:27b",
          "primary_architecture":"qwen35",
          "primary_full_native_decoder_ready":False,
          "legacy_moe_test_model":"huihui_ai/qwen3-coder-abliterated:30b-a3b-instruct-q4_K_M"},indent=2))
        return
    if args.command=="qwen38-model-info":
        from .qwen38_reference import identify
        from dataclasses import asdict
        identity,info=identify()
        print(json.dumps({"identity":asdict(identity),"details":info},indent=2))
        return
    if args.command=="qwen38-checkpoint":
        from .qwen35_checkpoint import STAGING_ROOT, inspect_staging
        directory=args.directory or STAGING_ROOT
        report=inspect_staging(directory,verify_sha256=args.verify_sha256)
        if args.probe_row and report["model_gguf_indices_ready"]:
            from .qwen35_native_probe import probe_staged_tensor
            report["native_weight_probe"]=probe_staged_tensor(
                directory,verify_sha256=False)
        print(json.dumps(report,indent=2))
        if args.probe_row and not report["model_gguf_indices_ready"]:
            cli.error("Qwen3.8 native probe requires exact copied and valid model blobs")
        return
    if args.command=="qwen38-native-token":
        from .qwen35_checkpoint import inspect_staging
        if not 1<=args.layers<=64:
            cli.error("native Qwen3.8 layer prefix must be 1..64")
        gate=inspect_staging(verify_sha256=False)
        if not gate.get("model_gguf_indices_ready"):
            cli.error("staged pretrained GGUF not complete or not indexed")
        from .qwen35_text_decoder import Qwen35NativeTextDecoder
        from .gguf_token_labels import token_id_labels
        from .qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
        import torch,time
        if args.device=="cuda" and not torch.cuda.is_available():
            cli.error("CUDA unavailable")
        engine=Qwen35NativeTextDecoder(device=args.device)
        start=time.perf_counter()
        checkpoints=[]
        def progress(i,x,kind):
            if i%4==3 or i==args.layers-1:
                checkpoints.append({"layer":i,"kind":kind,"hidden_l2":float(x.norm().item())})
                print("NATIVE_BLOCK "+json.dumps(checkpoints[-1]),flush=True)
        with torch.inference_mode():
            y,states,logits=engine.forward_token(args.token_id,
                max_layers=args.layers,on_block=progress,include_logits=True)
        if args.device=="cuda":torch.cuda.synchronize()
        labels=token_id_labels(
            STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0]),[args.token_id])
        result={"model":"huihui_ai/Qwen3.8-abliterated:27b",
                "qin_native_math_used":True,"ollama_inference_used":False,
                "token_id":args.token_id,
                "token_label":labels["tokens"][str(args.token_id)]["decoded_utf8"],
                "layers_computed":args.layers,"time_s":round(time.perf_counter()-start,4),
                "output_hidden_l2":float(y.norm().item()),
                "checkpoint_modified":False,
                "full_model_reference_parity_verified":False,
                "language_quality_verified":False}
        if logits is not None:
            values,ids=torch.topk(logits,5)
            result["argmax_id"]=int(ids[0])
            result["top5_token_ids"]=[int(i) for i in ids.tolist()]
            result["top5_logits"]=[float(v) for v in values.tolist()]
            result["top5_decoded"]=token_id_labels(
                STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0]),
                result["top5_token_ids"])["tokens"]
        print(json.dumps(result,indent=2,ensure_ascii=True))
        return
    if args.command=="qwen38-reference":
        from .qwen38_reference import identify,generate_reference
        identify()
        print(json.dumps(generate_reference(args.prompt,num_predict=args.max_tokens),indent=2))
        return
    if args.command=="model-preflight":
        from .model_catalog import preflight_model
        print(json.dumps(preflight_model(args.blob,args.manifest),indent=2))
        return
    if args.command=="abliterated-expert":
        from .model_catalog import preflight_model
        from .gguf_native import NativeGGUF
        import torch,time,hashlib
        preflight=preflight_model(args.blob)
        if not preflight.get("weight_index_ready"):
            cli.error("local abliterated model preflight failed: "+str(preflight.get("diagnostics")))
        if args.device=="cuda" and not torch.cuda.is_available():
            cli.error("CUDA not available")
        reader=NativeGGUF(preflight["path"])
        generator=torch.Generator().manual_seed(20261120)
        hidden=torch.randn(2048,generator=generator,dtype=torch.float32)/2048**.5
        start=time.perf_counter()
        with torch.no_grad():
            output=reader.forward_expert(hidden,args.layer,args.expert,device=args.device)
        if args.device=="cuda":torch.cuda.synchronize()
        elapsed_ms=round((time.perf_counter()-start)*1000,3)
        value=output.cpu().numpy().astype("<f4")
        print(json.dumps({
            "model":preflight["model"],"architecture":"qwen3moe",
            "layer":args.layer,"expert":args.expert,"device":args.device,
            "checkpoint_bytes_read_scope":"selected Q4_K/Q6_K expert tensors only",
            "output_elements":int(value.size),
            "output_l2_norm":float(torch.linalg.vector_norm(output).item()),
            "output_sha256":hashlib.sha256(value.tobytes()).hexdigest(),
            "end_to_end_one_expert_ms":elapsed_ms,
            "qwen3_full_language_generation":False,
            "checkpoint_modified":False,
        },indent=2))
        return
    if not 1<=args.bits<=64 or not 1<=args.banks<=128 or not 0<=args.index<(1<<args.bits):
        cli.error("outside safe demo bounds")
    import torch
    from .subbit import SubBitOperator
    from .tripair import TripairRoutingHead
    from .structured_moe import TripairSubBitBank
    operators=[]
    for i in range(args.banks):
        factor=torch.tensor([[1.,0.],[0.,1.+.01*i]],dtype=torch.float64)
        operators.append(SubBitOperator.from_kron([factor]*args.bits))
    head=TripairRoutingHead([[0.]*14 for _ in operators],gain=0)
    bank=TripairSubBitBank(operators,head)
    route=bank.routing((.2,.3,.4),(.5,.6,.7),tuple(-float(i) for i in range(args.banks)))
    print(json.dumps({"type":"exact_synthetic_structural_demo_not_pretrained_language",
      "logical_coefficients":str(bank.virtual_coefficients),
      "stored_core_scalars":sum(op.stored_scalars for op in operators),
      "raw_core_bytes":sum(op.raw_core_bytes for op in operators),
      "selected_bank":route[0][0],
      "sample_coefficient":float(bank.coefficient(route[0][0],args.index,args.index)),
      "qwen4_language_parity_verified":False},indent=2))

if __name__=="__main__":
    main()
