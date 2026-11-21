"""Read only selected Qwen3.8 vocabulary labels from staged GGUF."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from qin.gguf_token_labels import token_id_labels
ids=[0,1,2,151643,151644,151645,248043,248044,248045,248046,248047,248048,248319]
out=token_id_labels(STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0]),ids)
print("LABELS "+json.dumps(out,ensure_ascii=True)[:6000],flush=True)
