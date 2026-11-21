import math
import pytest
torch=pytest.importorskip("torch")
from qin.qwen35_delta import gdn_l2_norm
from qin.qwen35_attention import partial_rope,gqa_attention_step,Qwen35AttentionCache


def test_gdn_epsilon_is_in_squared_norm_not_clamped_norm():
    value=torch.tensor([[.001,0.],[0.,0.]],dtype=torch.float64)
    actual=gdn_l2_norm(value,eps=1e-6)
    assert actual[0,0].item()==pytest.approx(1/math.sqrt(2),rel=1e-12)
    assert actual[0,1].item()==0
    assert torch.equal(actual[1],torch.zeros(2,dtype=torch.float64))


def test_nonzero_position_rope_uses_half_split_and_preserves_tail():
    x=torch.tensor([[1.,2.,3.,4.,9.,10.]])
    rotated=partial_rope(x,2,dimension=4,base=100.)
    expected=torch.tensor([[math.cos(2)-3*math.sin(2),
        2*math.cos(.2)-4*math.sin(.2),
        math.sin(2)+3*math.cos(2),
        2*math.sin(.2)+4*math.cos(.2),9.,10.]])
    torch.testing.assert_close(rotated,expected)


def test_cached_attention_matches_independent_causal_softmax_sequence():
    generator=torch.Generator().manual_seed(712)
    qs=torch.randn(3,4,2,generator=generator)
    ks=torch.randn(3,2,2,generator=generator)
    vs=torch.randn(3,2,2,generator=generator)
    gs=torch.randn(3,4,2,generator=generator)
    cache=Qwen35AttentionCache(torch.empty(0,2,2),torch.empty(0,2,2))
    for step in range(3):
        output,cache=gqa_attention_step(qs[step],ks[step],vs[step],gs[step],cache)
        expected=[]
        for head in range(4):
            group=head//2
            scores=[sum(float(ks[t,group,j])*float(qs[step,head,j])
                        for j in range(2))/math.sqrt(2) for t in range(step+1)]
            weights=[math.exp(s-max(scores)) for s in scores]
            denominator=sum(weights)
            expected.append([sum(weights[t]*float(vs[t,group,j])
                                 for t in range(step+1))/denominator/
                             (1+math.exp(-float(gs[step,head,j]))) for j in range(2)])
        torch.testing.assert_close(output,torch.tensor(expected),rtol=1e-5,atol=1e-6)
        assert cache.length==step+1
