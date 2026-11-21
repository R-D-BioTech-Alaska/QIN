from pathlib import Path
import hashlib,json
p=Path(r'N:\QIN\qin\subbit.py')
print(json.dumps({'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}))
