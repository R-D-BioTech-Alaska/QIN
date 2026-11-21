"""Bounded, verified GPU cache of Qwen35 pretrained SwiGLU tensors."""
import pytest
torch=pytest.importorskip("torch")
from qin.qwen35_ffn_cache import CachedSwiGLU
from qin.gguf_native import GGUFWeightError

def test_cached_swiglu_matches_independent_dense_formula_small():
    torch.manual_seed(23)
    input_width,intermediate=12,20
    gate=torch.randn(intermediate,input_width,dtype=torch.float32)/3
    up=torch.randn(intermediate,input_width,dtype=torch.float32)/3
    down=torch.randn(input_width,intermediate,dtype=torch.float32)/3
    gamma=torch.rand(input_width,dtype=torch.float32)+.3
    cached=CachedSwiGLU(gate,up,down,gamma)
    x=torch.randn(input_width,dtype=torch.float32)
    normed=(x/torch.sqrt(x.square().mean()+1e-6))*gamma
    a=gate@normed
    b=up@normed
    expected=x+down@(a/(1+torch.exp(-a))*b)
    torch.testing.assert_close(cached.forward(x),expected,rtol=1e-5,atol=1e-5)
    assert cached.allocated_weight_bytes==sum(t.numel()*t.element_size() for t in (gate,up,down,gamma))

def test_cache_rejects_incompatible_shapes():
    with pytest.raises(GGUFWeightError):
        CachedSwiGLU(torch.zeros(5,4),torch.zeros(5,4),
                      torch.zeros(4,6),torch.ones(4))
    cache=CachedSwiGLU(torch.zeros(5,4),torch.zeros(5,4),
                       torch.zeros(4,5),torch.ones(4))
    with pytest.raises(GGUFWeightError):
        cache.forward(torch.zeros(5))
