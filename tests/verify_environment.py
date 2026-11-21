import sys, json, subprocess, importlib.util
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
info={"root":str(root),"python":sys.version.split()[0],"torch":bool(importlib.util.find_spec("torch")),"pytest":bool(importlib.util.find_spec("pytest"))}
print("QIN_LOCAL_ENV "+json.dumps(info),flush=True)
compile_job=subprocess.run([sys.executable,"-m","compileall","-q",str(root/"qin"),str(root/"tests")],cwd=root,capture_output=True,text=True,timeout=30)
print("QIN_COMPILE "+json.dumps({"code":compile_job.returncode,"stderr":compile_job.stderr[-1000:]}),flush=True)
if compile_job.returncode:sys.exit(2)
if info["torch"] and info["pytest"]:
    run=subprocess.run([sys.executable,"-m","pytest","-q",str(root/"tests")],cwd=root,capture_output=True,text=True,timeout=100)
    print("QIN_TEST "+json.dumps({"code":run.returncode,"stdout":run.stdout[-4000:],"stderr":run.stderr[-1000:]}),flush=True)
    if run.returncode:sys.exit(3)
    demo=subprocess.run([sys.executable,"-m","qin","subbit-demo","--bits","20","--banks","2"],cwd=root,capture_output=True,text=True,timeout=30)
    print("QIN_DEMO "+json.dumps({"code":demo.returncode,"stdout":demo.stdout[-1600:],"stderr":demo.stderr[-500:]}),flush=True)
    if demo.returncode:sys.exit(4)
else:
    print("QIN_TEST_UNAVAILABLE optional torch/pytest missing in this Python; source compilation verified",flush=True)
