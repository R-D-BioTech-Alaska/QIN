"""Exact-model identity and explicit reference/non-native inference boundary."""
import io,json,urllib.request
import pytest
from qin.qwen38_reference import (
 MODEL_ID, Qwen38ReferenceError, identify, generate_reference, _request_json
)
class FakeResponse:
    def __init__(self,payload):self.payload=json.dumps(payload).encode()
    def __enter__(self):return self
    def __exit__(self,*_):return False
    def read(self,n):return self.payload[:n]
def mk_opener(*,model=MODEL_ID,architecture="qwen35",width=5120,blocks=65,response="323"):
    def opener(req,timeout):
        endpoint=req.full_url.rsplit("/",1)[-1]
        if endpoint=="tags":
            return FakeResponse({"models":[{"name":model,"size":17741871954}]})
        if endpoint=="show":
            return FakeResponse({"details":{"parameter_size":"27.3B","quantization_level":"Q4_K_M","format":"gguf"},
              "model_info":{"general.architecture":architecture,"qwen35.embedding_length":width,
                             "qwen35.block_count":blocks},
              "modelfile":"FROM I:\\\\AI\\\\Q3_K-GGUF\\\\blobs\\\\sha256-first\nFROM I:\\\\AI\\\\Q3_K-GGUF\\\\blobs\\\\sha256-second"})
        if endpoint=="generate":
            body=json.loads(req.data)
            assert body["model"]==MODEL_ID
            assert body["options"]["num_predict"]==24
            return FakeResponse({"done":True,"response":response,"eval_count":4,"eval_duration":400000000})
        raise AssertionError(req.full_url)
    return opener

def test_correct_exact_abliterated_qwen38_found_and_not_marked_native():
    identity,metadata=identify(opener=mk_opener())
    assert identity.model_id==MODEL_ID
    assert identity.architecture=="qwen35"
    assert identity.embedding_width==5120
    assert identity.total_blocks==65
    assert identity.qin_native_decoder_ready is False
    assert len(metadata["gguf_blob_locations"])==2
    assert metadata["ollama_weight_file_bytes"]==17741871954

def test_wrong_older_abliterated_qwen3coder_not_accepted_as_qwen38():
    with pytest.raises(Qwen38ReferenceError,match="exact installed"):
        identify(opener=mk_opener(model="huihui_ai/qwen3-coder-abliterated:30b-a3b-instruct-q4_K_M"))

@pytest.mark.parametrize("kwargs",[
 {"architecture":"qwen3moe"},{"architecture":"qwen4exp"},
 {"width":2048},{"blocks":48}])
def test_wrong_architecture_fails_closed(kwargs):
    with pytest.raises(Qwen38ReferenceError):
        identify(opener=mk_opener(**kwargs))

def test_reference_generation_properly_discloses_ollama_backend():
    result=generate_reference("What is 17 x 19?",num_predict=24,opener=mk_opener())
    assert result["completion"]=="323"
    assert result["tokens_per_second"]==10
    assert result["qin_native_generation"] is False
    assert result["subbit_capacity_proven"] is False
    assert result["tripair_quality_proven"] is False
    assert result["weights_downloaded"] is False

def test_nonlocal_http_endpoints_cannot_be_used():
    with pytest.raises(Qwen38ReferenceError,match="fixed local"):
        _request_json("https://external.example.com/generate")
    with pytest.raises(Qwen38ReferenceError,match="fixed local"):
        _request_json("/api/pull")

def test_generation_limits_enforced_without_contacting_provider():
    with pytest.raises(Qwen38ReferenceError):
        generate_reference("",opener=mk_opener())
    with pytest.raises(Qwen38ReferenceError):
        generate_reference("x",num_predict=9999,opener=mk_opener())
