"""CPU checks for exact rectangular contraction and legacy learned compatibility."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys,tempfile,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SELECTION=["tests/test_rectangular_subbit.py","tests/test_subbit.py",
           "tests/test_learned_projection.py","tests/test_runtime_prefill_batch.py",
           "tests/test_rank_one_optimized.py","tests/test_memory_budget_options.py",
           "tests/test_qin_server.py"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    if Path(args.output).name!=args.output or not args.output.endswith(".json"):
        raise ValueError("new JSON basename required")
    output=ROOT/"benchmarks/results"/args.output
    if output.exists():raise FileExistsError("preserve previous receipt")
    started=time.perf_counter();failure=None
    files=list((ROOT/"qin").glob("*.py"))+[ROOT/name for name in SELECTION]
    hashes=lambda:{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    receipt={"schema":"qin.rectangular_subbit_verification.v1","started_utc":datetime.now(timezone.utc).isoformat(),
        "passed":False,"model_generation_requested":False,"training_requested":False,
        "selection":SELECTION,"source_test_hashes_before":hashes()}
    artifact=ROOT/"runtime/structured/qin_learned_projection_distillation_20261121_r1.json"
    try:
        from qin.learned_projection import load_artifact,activation_qualified,model_qualified
        before=artifact.read_bytes()
        loaded=load_artifact(artifact)
        receipt["legacy_artifact"]={"sha256":hashlib.sha256(before).hexdigest(),
            "candidate_sha256":loaded["candidate_sha256"],"representation":loaded["candidate"].get("representation","square_mpo"),
            "activation_qualified":activation_qualified(loaded),"model_qualified":model_qualified(loaded)}
        temporary_root=ROOT/"runtime/verification"
        temporary_root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rectangular-",dir=temporary_root) as directory:
            xml=Path(directory)/"pytest.xml"
            run=subprocess.run([sys.executable,"-m","pytest","-q",*SELECTION,"--junitxml="+str(xml)],
                cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=90)
            cases=ET.parse(xml).getroot().findall(".//testcase")
            counts={"tests":len(cases),"failed":sum(c.find("failure") is not None for c in cases),
                "errors":sum(c.find("error") is not None for c in cases),"skipped":sum(c.find("skipped") is not None for c in cases)}
            receipt["pytest"]={"exit_code":run.returncode,"stdout":run.stdout,"stderr":run.stderr,"counts":counts}
            receipt["passed"]=run.returncode==0 and counts["tests"]>0 and not any(counts[k] for k in ("failed","errors","skipped"))
        receipt["legacy_artifact_unchanged"]=artifact.read_bytes()==before
        receipt["source_test_hashes_after"]=hashes()
        receipt["source_tests_unchanged"]=receipt["source_test_hashes_before"]==receipt["source_test_hashes_after"]
        receipt["passed"] &= receipt["legacy_artifact_unchanged"] and receipt["source_tests_unchanged"]
    except Exception as exc:
        failure=exc
        receipt["failure"]={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc(limit=8)}
        receipt["passed"]=False
    finally:
        receipt["elapsed_seconds"]=time.perf_counter()-started
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open("x",encoding="utf-8") as handle:json.dump(receipt,handle,indent=2,allow_nan=False)
        print("RESULT "+str(output),flush=True)
    if failure:raise failure
    return 0 if receipt["passed"] else 1


if __name__=="__main__":raise SystemExit(main())
