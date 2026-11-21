from pathlib import Path
import json
p=Path(r"B:\QELM-Training\Brain")
try:
    result={"approved_root_exists":p.exists(),"directory":p.is_dir(),"bytes_free":__import__("shutil").disk_usage(p).free,"sample_names":[x.name for i,x in zip(range(5),p.iterdir())]}
    print("CROSS_APPROVED_ROOT_CHECK "+json.dumps(result))
except Exception as e:print("CROSS_APPROVED_ROOT_FAILED "+repr(e))
