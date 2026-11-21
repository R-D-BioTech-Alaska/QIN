from pathlib import Path
import hashlib,json
root=Path(r"N:\QIN")
paths=["tests/test_subbit.py","README.md","docs/ARCHITECTURE.md","pyproject.toml","qin/__init__.py"]
print(json.dumps({p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths},sort_keys=True))
