"""Read-only GGUF/GGML model identification, parameter-count and completeness probe.

All paths are inside the approved N_DRIVE root.
Reads bounded metadata and tensor directory only, never bulk checkpoint arrays.
"""
from pathlib import Path
import collections,json,math,os,struct
files=[
 r"N:\Downloads\archive(1)\brainiac.gguf",
 r"N:\Downloads\archive(1)\BrainMini.gguf",
 r"N:\Downloads\archive(1)\Brainggml.bin",
 r"N:\Ollama\Models\blobs\sha256-9fddd9b57b678ca9f9f7b07b02c6f7107bc0f8b307e2383a68cf7a513e6ae0f5",
]
# GGML types defined by ggml type ID: (number of scalars in a block, block byte size).
TYPE_MAP={0:("F32",1,4),1:("F16",1,2),2:("Q4_0",32,18),3:("Q4_1",32,20),
 6:("Q5_0",32,22),7:("Q5_1",32,24),8:("Q8_0",32,34),9:("Q8_1",32,36),
 10:("Q2_K",256,84),11:("Q3_K",256,110),12:("Q4_K",256,144),13:("Q5_K",256,176),
 14:("Q6_K",256,210),15:("Q8_K",256,292),16:("IQ2_XXS",256,66),
 17:("IQ2_XS",256,74),18:("IQ3_XXS",256,98),19:("IQ1_S",256,50),
 20:("IQ4_NL",32,18),21:("IQ3_S",256,110),22:("IQ2_S",256,82),
 23:("IQ4_XS",256,136),24:("I8",1,1),25:("I16",1,2),26:("I32",1,4),
 27:("I64",1,8),28:("F64",1,8),30:("BF16",1,2)}
GGUF_SCALAR_TYPES={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def inspect(p):
    file=Path(p)
    out={"path":str(file),"exists":file.is_file()}
    if not out["exists"]:return out
    size=file.stat().st_size
    out["file_bytes"]=size
    with file.open("rb") as f:
        head=f.read(4)
        out["magic"]=repr(head)
        if head!=b"GGUF":
            out["status"]="not_GGUF"
            return out
        def read_fmt(fmt):
            n=struct.calcsize("<"+fmt)
            b=f.read(n)
            if len(b)!=n:raise ValueError("truncated metadata")
            return struct.unpack("<"+fmt,b)[0]
        def gguf_string(decode=False):
            n=read_fmt("Q")
            if n>100_000_000:raise ValueError("oversized GGUF metadata string")
            if decode:
                b=f.read(n)
                if len(b)!=n:raise ValueError("truncated GGUF string")
                return b.decode("utf-8","replace")
            f.seek(n,1)
        def skip_value(kind):
            if kind==8:return gguf_string()
            if kind==9:
                inner=read_fmt("I")
                num=read_fmt("Q")
                if num>100_000_000:raise ValueError("oversized array")
                if inner in GGUF_SCALAR_TYPES:
                    f.seek(num*GGUF_SCALAR_TYPES[inner],1)
                else:
                    for _ in range(num):skip_value(inner)
                return
            if kind in GGUF_SCALAR_TYPES:
                f.seek(GGUF_SCALAR_TYPES[kind],1)
                return
            raise ValueError("unsupported metadata type "+str(kind))
        version=read_fmt("I")
        count=read_fmt("Q")
        metadata_count=read_fmt("Q")
        if version not in (2,3) or count>100000 or metadata_count>10000:
            raise ValueError("GGUF header rejects version/count limits")
        out.update({"version":version,"tensor_count":count,"metadata_keys":metadata_count})
        alignment=32
        meta={}
        for _ in range(metadata_count):
            key=gguf_string(True)
            dtype=read_fmt("I")
            important=(key.startswith("general.") or key.endswith("block_count") or key.endswith("embedding_length") or key.endswith("head_count") or key.endswith("expert_count") or key.endswith("feed_forward_length"))
            if dtype==8 and important:
                meta[key]=gguf_string(True)
            elif dtype in (0,1,2,3,4,5,6,7,10,11,12) and important:
                fmt={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[dtype]
                meta[key]=read_fmt(fmt)
            else:skip_value(dtype)
            if key=="general.alignment" and isinstance(meta.get(key),int):
                alignment=meta[key]
        if not 1<=alignment<=4096 or alignment&(alignment-1):
            raise ValueError("invalid alignment")
        params=0
        types=collections.Counter()
        tensor_specs=[]
        preview=[]
        for idx in range(count):
            name=gguf_string(True)
            nd=read_fmt("I")
            if nd>8:raise ValueError("tensor dimensions exceeded cap")
            dims=[read_fmt("Q") for _ in range(nd)]
            if not dims or any(d<=0 or d>500_000_000 for d in dims):raise ValueError("bad tensor dimension")
            ggml_type=read_fmt("I")
            offset=read_fmt("Q")
            param_count=math.prod(dims)
            params+=param_count
            type_name,block_length,block_bytes=TYPE_MAP.get(ggml_type,("UNKNOWN_"+str(ggml_type),0,0))
            types[type_name]+=1
            if len(preview)<8:
                preview.append({"name":name,"shape":dims,"type":type_name})
            if block_length and param_count%block_length==0:
                tensor_bytes=param_count//block_length*block_bytes
                tensor_specs.append((offset,tensor_bytes))
            else:
                tensor_specs.append((offset,None))
        base_pos=f.tell()
        data_start=(base_pos+alignment-1)//alignment*alignment
        max_end=max((data_start+offset+(needed or 0) for offset,needed in tensor_specs),default=0)
        in_file=all(data_start+offset<=size for offset,_ in tensor_specs)
        exact=all(needed is not None and data_start+offset+needed<=size for offset,needed in tensor_specs)
        out.update({"status":"valid_GGUF_metadata","estimated_logical_parameter_count":params,
            "estimated_parameters_billions":round(params/1e9,4),
            "model_metadata":meta,
            "tensor_types":dict(types),
            "first_tensors":preview,
            "tensor_data_start":data_start,"file_bytes":size,
            "all_tensor_start_offsets_present":in_file,
            "all_known_tensor_spans_fit_file":exact,
            "last_required_byte_if_known":max_end,
            "complete_quant_type_block_map":all(needed is not None for _,needed in tensor_specs)})
    return out

for path in files:
    try:print("MODEL "+json.dumps(inspect(path)),flush=True)
    except Exception as e:print("ERROR "+json.dumps({"path":path,"error":type(e).__name__+": "+str(e)}),flush=True)
