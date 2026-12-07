"""
Tests for svipy.embed.rotaryPositionEmbedding (RoFormer, Su et al. 2021).

Convention: half-split pairing - element j is paired with element j + d/2
(GPT-NeoX layout), rotated by angle m * base^(-2j/d) at position m.
"""
import pytest
import torch

from svipy.embed import rotaryPositionEmbedding, sinusoidalFrequencies

D, MAXLEN = 8, 64


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture
def rope():
    return rotaryPositionEmbedding(D, MAXLEN)


def rot(rope, x, m):
    """rotate a single (D,) vector to position m"""
    return rope(x.view(1, 1, 1, -1), torch.tensor([m]))[0, 0, 0]


def test_shape_preserved(rope):
    x = torch.randn(2, 3, 10, D)
    assert rope(x, torch.arange(10)).shape == x.shape


def test_position_zero_is_identity(rope):
    x = torch.randn(2, 3, 5, D)
    assert torch.allclose(rope(x, torch.zeros(5, dtype=torch.long)), x)


def test_norm_preserving(rope):
    x = torch.randn(2, 3, 10, D)
    assert torch.allclose(rope(x, torch.arange(10)).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


@pytest.mark.parametrize("m, n, shift", [(3, 7, 13), (0, 5, 40), (9, 2, 20)])
def test_scores_depend_only_on_offset(rope, m, n, shift):
    q, k = torch.randn(D), torch.randn(D)
    assert torch.allclose(rot(rope, q, m) @ rot(rope, k, n),
                          rot(rope, q, m + shift) @ rot(rope, k, n + shift), atol=1e-5)


@pytest.mark.parametrize("m", [1, 5, 63])
def test_matches_complex_reference(rope, m):
    # half-split pairs as complex numbers (x_j + i x_{j+d/2}) * exp(i m theta_j)
    x = torch.randn(D)
    z = torch.complex(x[:D // 2], x[D // 2:]) * torch.exp(1j * m * sinusoidalFrequencies(D))
    assert torch.allclose(rot(rope, x, m), torch.cat([z.real, z.imag]), atol=1e-5)


def test_per_position_rotation_in_a_sequence(rope):
    # every token in a sequence is rotated by its own position
    x = torch.randn(1, 1, 6, D)
    out = rope(x, torch.arange(6))
    for m in range(6):
        assert torch.allclose(out[0, 0, m], rot(rope, x[0, 0, m], m), atol=1e-6)


def test_custom_base():
    a, b = rotaryPositionEmbedding(D, MAXLEN, base=100.), rotaryPositionEmbedding(D, MAXLEN)
    x = torch.randn(1, 1, 4, D)
    assert not torch.allclose(a(x, torch.arange(4)), b(x, torch.arange(4)))


def test_dtype_follows_input(rope):
    x = torch.randn(1, 1, 4, D, dtype=torch.float64)
    assert rope(x, torch.arange(4)).dtype == torch.float64


def test_buffers_not_in_state_dict(rope):
    assert len(rope.state_dict()) == 0
    assert len(list(rope.parameters())) == 0


def test_odd_dims_rejected():
    with pytest.raises(AssertionError):
        rotaryPositionEmbedding(7, MAXLEN)


# ------------------------ wiring: attention / block / denoiser ------------------------

from svipy.embed import (nullPositionEmbedding, nullTimeEmbedding, adaNormTimeEmbedding,
                         timeConditionedField)
from svipy.recurrent.attention import multiHeadAttentionTorchSDP
from svipy.llm.transformer import transformerBlock
from svipy.llm.diffusion import scalarConditionedDiffusionTransformer

E, H, L = 16, 4, 10          # embed dim, heads (dHead = 4), sequence length
DHEAD = E // H


def isPermutationEquivariant(module, x):
    p = torch.randperm(x.shape[1])
    return torch.allclose(module(x)[:, p], module(x[:, p]), atol=1e-5)


def test_attention_without_rope_unchanged():
    torch.manual_seed(1)
    plain = multiHeadAttentionTorchSDP(E, E, H, L, isCausal=False).eval()
    torch.manual_seed(1)
    withNone = multiHeadAttentionTorchSDP(E, E, H, L, isCausal=False, rope=None).eval()
    x = torch.randn(2, L, E)
    assert torch.equal(plain(x), withNone(x))


def test_attention_rope_matches_manual_rotation():
    rope = rotaryPositionEmbedding(DHEAD, L)
    mha = multiHeadAttentionTorchSDP(E, E, H, L, isCausal=False, rope=rope).eval()
    x = torch.randn(2, L, E)
    q, k, v = mha.Wqkv(x).view(2, L, 3, H, DHEAD).permute(2, 0, 3, 1, 4)
    pos = torch.arange(L)
    ctx = torch.nn.functional.scaled_dot_product_attention(rope(q, pos), rope(k, pos), v)
    expected = mha.ff(ctx.transpose(1, 2).reshape(2, L, E))
    assert torch.allclose(mha(x), expected, atol=1e-6)


def test_block_without_rope_is_permutation_equivariant():
    block = transformerBlock(E, L, H).eval()
    assert isPermutationEquivariant(block, torch.randn(2, L, E))


def test_block_with_rope_sees_token_order():
    block = transformerBlock(E, L, H, rope=rotaryPositionEmbedding(DHEAD, L)).eval()
    assert block.mha.rope is not None
    assert not isPermutationEquivariant(block, torch.randn(2, L, E))


def test_rope_dims_must_match_head_dims():
    with pytest.raises(AssertionError):
        multiHeadAttentionTorchSDP(E, E, H, L, isCausal=False, rope=rotaryPositionEmbedding(2 * DHEAD, L))


@pytest.mark.xfail(strict=True, reason="dHead check only runs when contextLen is given")
def test_rope_dims_checked_without_context_length():
    with pytest.raises(AssertionError):
        multiHeadAttentionTorchSDP(E, E, H, None, isCausal=False, rope=rotaryPositionEmbedding(2 * DHEAD, L))


def test_rope_too_short_for_context_rejected():
    with pytest.raises(AssertionError):
        multiHeadAttentionTorchSDP(E, E, H, L, isCausal=False, rope=rotaryPositionEmbedding(DHEAD, L - 1))


def test_rope_too_short_for_sequence_rejected_at_forward():
    mha = multiHeadAttentionTorchSDP(E, E, H, None, isCausal=False, rope=rotaryPositionEmbedding(DHEAD, 4))
    with pytest.raises(AssertionError):
        mha(torch.randn(1, 5, E))


@pytest.mark.parametrize("film", [False, True], ids=["null", "film"])
def test_denoiser_rope_only(film):
    rope = rotaryPositionEmbedding(DHEAD, L)
    net = scalarConditionedDiffusionTransformer(50, E, L, H, 2, filmConditioned=film,
                                                positionEmbed=nullPositionEmbedding(E), rope=rope).eval()
    assert all(block.mha.rope is rope for block in net.blocks)   # one shared instance
    assert not any("sin" in k or "cos" in k for k in net.state_dict())

    emb = adaNormTimeEmbedding(8, net.filmDims()) if film else nullTimeEmbedding()
    field = timeConditionedField(net, emb)
    x = torch.randint(0, 51, (2, L))
    out = field(x, torch.rand(2))
    assert out.shape == (2, L, 50)

    # without absolute positions, order information can only come from RoPE
    p = torch.randperm(L)
    t = torch.full((2,), 0.5)
    assert not torch.allclose(field(x, t)[:, p], field(x[:, p], t), atol=1e-5)


def test_denoiser_without_any_positions_is_order_blind():
    # control for the test above: no absolute embedding and no RoPE
    net = scalarConditionedDiffusionTransformer(50, E, L, H, 2,
                                                positionEmbed=nullPositionEmbedding(E)).eval()
    field = timeConditionedField(net, nullTimeEmbedding())
    x = torch.randint(0, 51, (2, L))
    t = torch.full((2,), 0.5)
    p = torch.randperm(L)
    assert torch.allclose(field(x, t)[:, p], field(x[:, p], t), atol=1e-5)
