"""QIN 64-block decoder integration admission and staged tensor tests."""
import pytest
torch=pytest.importorskip("torch")
from qin.qwen35_text_decoder import Qwen35NativeTextDecoder,LANGUAGE_BLOCKS
from qin.qwen35_checkpoint import STAGING_ROOT,EXPECTED_BLOB_DIGESTS
from qin.gguf_native import GGUFWeightError

def test_64_main_blocks_are_present_in_topology():
    from qin.qwen35_topology import Qwen35Topology
    layout=Qwen35Topology()
    assert LANGUAGE_BLOCKS==64
    assert [layout.block_kind(i) for i in (0,1,2,3,4,7,63)]==[
        "gated_deltanet","gated_deltanet","gated_deltanet",
        "causal_attention","gated_deltanet","causal_attention","causal_attention"
    ]

def test_native_decoder_staged_embedding_and_rejection():
    file=STAGING_ROOT/("sha256-"+EXPECTED_BLOB_DIGESTS[0])
    if not file.is_file():
        pytest.skip("complete real Qwen3.8 checkpoint unavailable in CI")
    engine=Qwen35NativeTextDecoder(file)
    assert engine.vocab_size==248320
    embedding=engine.embed_token(151644)
    assert embedding.shape==(5120,)
    assert bool(torch.isfinite(embedding).all())
    with pytest.raises(GGUFWeightError):
        engine.embed_token(248320)
    with pytest.raises(GGUFWeightError):
        engine.forward_token(42,max_layers=0)
    assert len(engine.new_state().layers)==64
