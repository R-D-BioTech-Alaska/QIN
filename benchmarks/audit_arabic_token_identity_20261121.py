"""Resolve the Arabic sixth-token dispute against the installed GGUF vocabulary."""
import json, sys
from pathlib import Path
from datetime import datetime, timezone
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
from qin.gguf_tokenizer import Qwen35GGUFTokenizer
def main():
    base=R/"benchmarks"/"results"
    old=json.loads((base/"qwen38_memory_inference_verified_20261120.json").read_text("utf-8"))
    ref=json.loads((base/"nonspec_reference_20261121.json").read_text("utf-8"))
    assert ref["status"]=="complete"
    ids=next(c["result"]["token_ids"] for c in old["native_cases"] if c["label"]=="arabic_cold")
    rows=ref["references"]["arabic"]["response"]["logprobs"]
    t=Qwen35GGUFTokenizer()
    options=rows[5]["top_logprobs"][:5]
    wanted={x["token"].encode("utf-8") for x in options}
    wanted.add(t.token_bytes(ids[5]))
    matches={b:[] for b in wanted}
    for idx in range(t.vocab_size):
        raw=t.token_bytes(idx)
        if raw in matches:matches[raw].append(idx)
    positions=[{"position":i+1,"qin_token_id":ids[i],
                "qin_raw_hex":t.token_bytes(ids[i]).hex(),
                "ollama_label":rows[i]["token"],
                "same_utf8_bytes":t.token_bytes(ids[i])==rows[i]["token"].encode("utf-8")}
               for i in range(6)]
    alternatives=[{"rank":i+1,"api_label":x["token"],"api_logprob":x["logprob"],
                   "GGUF_ids_matching_label_bytes":matches[x["token"].encode("utf-8")]}
                  for i,x in enumerate(options)]
    result={"schema":"qin.arabic_reference_token_identity.v1",
            "utc":datetime.now(timezone.utc).isoformat(),"model":old["model"],
            "first_byte_divergence":next((x["position"] for x in positions if not x["same_utf8_bytes"]),None),
            "positions":positions,"sixth_alternatives":alternatives,
            "qin_sixth_id":ids[5],"qin_sixth_in_gguf_by_bytes":matches[t.token_bytes(ids[5])],
            "sixth_reference_top2_margin":options[0]["logprob"]-options[1]["logprob"],
            "limitation":"Reference API text alone does not establish its raw token ID; the GGUF byte lookup is a conditional mapping."}
    dest=base/"qin_arabic_token_identity_20261121.json"
    if dest.exists():raise FileExistsError(dest)
    dest.write_text(json.dumps(result,indent=2,ensure_ascii=True)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":main()
