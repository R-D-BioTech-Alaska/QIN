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
    args=cli.parse_args(argv)
    if args.command=="status":
        print(json.dumps({"version":__version__,"subbit_mpo":True,
          "tripair_coherent_control":True,"brain_lexical_six_trit":True,
          "qwen4_full_local_decoder":False,"trained_multi_trillion_model":False},indent=2))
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
