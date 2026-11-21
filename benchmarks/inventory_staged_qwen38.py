"""Read-only inventory of exact staged Qwen3.8 text and CLIP GGUFs.

Architecture and tensor directory only. Never copies or emits raw weights.
"""
from pathlib import Path
import json,collections,re,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.qwen35_checkpoint import inspect_staging,STAGING_ROOT
from qin.gguf_native import NativeGGUF
from qin.gguf_index import inspect_gguf_header

def main():
    gate=inspect_staging(STAGING_ROOT,verify_sha256=False)
    print("STAGING_GATE "+json.dumps({"ready":gate["model_gguf_indices_ready"],"files":[{"name":f["name"],"bytes":f.get("bytes"),"architecture":f.get("architecture"),"tensors":f.get("tensor_records")} for f in gate["files"]]}),flush=True)
    if not gate["model_gguf_indices_ready"]:raise SystemExit("staged model gate not passed")
    output={"model":gate["model"],"staging":str(STAGING_ROOT),"file_summaries":[]}
    for file in gate["files"]:
        if not file["exists"]:continue
        p=STAGING_ROOT/file["name"]
        reader=NativeGGUF(p)
        header=inspect_gguf_header(p)
        specs=reader.tensors
        metadata=header.get("metadata",{})
        names=list(specs)
        block0=[{"name":n,"dims":list(specs[n].dims),"type":specs[n].ggml_type} for n in names if n.startswith("blk.0.")]
        block3=[{"name":n,"dims":list(specs[n].dims),"type":specs[n].ggml_type} for n in names if n.startswith("blk.3.")]
        block4=[{"name":n,"dims":list(specs[n].dims),"type":specs[n].ggml_type} for n in names if n.startswith("blk.4.")]
        block63=[{"name":n,"dims":list(specs[n].dims),"type":specs[n].ggml_type} for n in names if n.startswith("blk.63.")]
        block64=[{"name":n,"dims":list(specs[n].dims),"type":specs[n].ggml_type} for n in names if n.startswith("blk.64.")]
        misc=[{"name":n,"dims":list(specs[n].dims),"type":specs[n].ggml_type} for n in names if not re.match(r"blk\.\d+\.",n)]
        suffix_counts=collections.Counter(re.sub(r"^blk\.\d+\.", "", n) for n in names if re.match(r"blk\.\d+\.",n))
        type_counts=collections.Counter(str(spec.ggml_type) for spec in specs.values())
        f={
            "file":file["name"],"bytes":p.stat().st_size,"architecture":header.get("architecture"),
            "header_metadata":metadata,"tensor_count":len(specs),"tensor_types":dict(type_counts),
            "layer_0":block0,"layer_3":block3,"layer_4":block4,"layer_63":block63,"layer_64":block64,
            "misc_tensors":misc[:80],"suffix_counts":dict(sorted(suffix_counts.items()))
        }
        output["file_summaries"].append(f)
        print("INDEX "+json.dumps({"architecture":f["architecture"],"tensor_count":f["tensor_count"],"types":f["tensor_types"],"layer0":block0,"layer3":block3,"layer4":block4,"layer63":block63,"layer64":block64,"non_layer_names":misc[:35],"suffix_counts":f["suffix_counts"]})[:25000],flush=True)
    path=Path(__file__).resolve().parent/"results"/"qwen38_full_tensor_directory_20261120.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(output,indent=2),encoding="utf-8")
    print("RESULT_PATH "+str(path),flush=True)
if __name__=="__main__":
    main()
