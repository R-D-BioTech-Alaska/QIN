"""Print resolved GGUF token IDs only; no tokenizer implementation yet."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from qin.gguf_tokenizer_index import inspect_token_ids
file=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
lookup=inspect_token_ids(file,[0,1,2,151643,151644,151645,248319])
print("TOKEN_INDEX "+json.dumps(lookup,ensure_ascii=True)[:5500],flush=True)
