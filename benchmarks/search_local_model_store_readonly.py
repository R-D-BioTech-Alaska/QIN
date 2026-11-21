"""Read-only local model inventory in explicitly BrainBridge-approved model/project roots.

No file contents are read, no symlinks followed, no output outside N:/QIN.
Purpose: locate potential 70B/72B GGUF, safetensors shards, GGML, Torch weights
by names, sizes, and adjacent model manifests, without touching repositories.
"""
from pathlib import Path
import os,time,re,json,collections

roots=[
  ("N_DRIVE","N:\\"),
  ("BRAIN_DATA",r"B:\QELM-Training\Brain"),
  ("QELM",r"C:\QELM-Rebuild"),
]
# Do not enumerate game/world libraries, caches, package managers, and huge
# build trees unlikely to contain pretrained 70B checkpoints.
prune_re=re.compile(r"^(?:\$recycle\.bin|system volume information|\.git|\.svn|__pycache__|node_modules|\.venv|venv|dist|build|engine|unreal|ddc|deriveddatacache|cache-pip|\.cache-pip)$",re.I)
# These have very large non-model assets; skip unless entry itself explicitly model-shaped.
skip_top_N={"Diosa","D195","D195QA","DR137","DR138","Gaea 2","ScifiHallway","QFVS","QSA","Kismet","R381_AppContainer_Probe","LM135","LM143"}
extensions={".gguf",".ggml",".safetensors",".pt",".pth",".ckpt",".bin",".onnx",".tensors",".model"}
regex_name=re.compile(r"(70b|72b|65b|75b|llama|qwen|deepseek|falcon|mistral|mixtral|internlm|nemotron|yi-34b|dbrx|weights|safetensors|huggingface|checkpoint)",re.I)
large=[]
model_dirs=[]
totals={}
start_all=time.monotonic()
for alias,root_str in roots:
    root=Path(root_str)
    if not root.exists():
        totals[alias]={"error":"missing_root"};continue
    stack=[(root,0)]
    counts={"dirs":0,"files":0,"errors":0,"skipped":0}
    t0=time.monotonic()
    max_seconds=28 if alias=="N_DRIVE" else 20
    max_files=210000 if alias=="N_DRIVE" else 100000
    while stack:
        if time.monotonic()-t0>max_seconds or counts["files"]>=max_files:
            counts["truncated"]=True;break
        folder,depth=stack.pop()
        if depth>15:counts["skipped"]+=1;continue
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():counts["skipped"]+=1;continue
                        if entry.is_dir(follow_symlinks=False):
                            counts["dirs"]+=1
                            if prune_re.match(entry.name):
                                counts["skipped"]+=1;continue
                            if alias=="N_DRIVE" and depth==0 and entry.name in skip_top_N:
                                counts["skipped"]+=1;continue
                            if regex_name.search(entry.name) and re.search(r"70b|72b|65b|75b|model|huggingface|checkpoint",entry.name,re.I):
                                model_dirs.append({"alias":alias,"path":entry.path})
                            stack.append((Path(entry.path),depth+1))
                        elif entry.is_file(follow_symlinks=False):
                            counts["files"]+=1
                            suffix=Path(entry.name).suffix.lower()
                            if suffix in extensions or regex_name.search(entry.name):
                                size=entry.stat(follow_symlinks=False).st_size
                                if ((suffix in extensions and size>=300_000_000)
                                        or regex_name.search(entry.name)
                                        and (size>=30_000_000 or re.search(r"70b|72b|65b|75b",entry.name,re.I))):
                                    large.append({"alias":alias,"path":entry.path,"bytes":size,"suffix":suffix})
                    except OSError:counts["errors"]+=1
        except OSError:counts["errors"]+=1
    counts["seconds"]=round(time.monotonic()-t0,2)
    totals[alias]=counts
    print("SCAN "+json.dumps({"alias":alias,"stats":counts,
        "matches":len([v for v in large if v["alias"]==alias]),
        "model_dirs":len([v for v in model_dirs if v["alias"]==alias])}),flush=True)
large.sort(key=lambda x:x["bytes"],reverse=True)
print("MATCHES "+json.dumps(large[:150]),flush=True)
print("DIRECTORIES "+json.dumps(model_dirs[:90]),flush=True)
print("FINAL "+json.dumps({"totals":totals,"elapsed":round(time.monotonic()-start_all,2)}),flush=True)
