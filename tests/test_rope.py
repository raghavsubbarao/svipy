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
