"""
Tests for the sinusoidal helpers in svipy.embed and the embeddings built on
them. The reference below is the formula the classes used before the shared
helpers were extracted, so these tests pin the refactor to the old behaviour
(and the old state_dict layout, so saved checkpoints still load).
"""
import math

import pytest
import torch

from svipy.embed import (
    sinusoidalFrequencies,
    sinusoidalFeatures,
    fourierTimeEmbedding,
    filmTimeEmbedding,
    sinusoidalPositionEmbedding,
    nullTimeEmbedding,
    nullPositionEmbedding,
)

D = 16


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def reference(x, nDims):
    nFreqs = nDims // 2
    freqs = torch.pow(10000.0, -2 * torch.arange(nFreqs) / nDims)
    angles = x.reshape(-1, 1) * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


# ------------------------ helpers ------------------------

def test_frequencies_shape_and_range():
    f = sinusoidalFrequencies(D)
    assert f.shape == (D // 2,)
    assert f[0].item() == 1.                      # i = 0 -> base^0
    assert (torch.diff(f) < 0).all()              # geometric, decreasing
    assert f[-1].item() == pytest.approx(10000. ** (-(D - 2) / D))


def test_frequencies_custom_base():
    f = sinusoidalFrequencies(4, base=100.)
    assert torch.allclose(f, torch.tensor([1., 0.1]))


def test_odd_dims_rejected():
    with pytest.raises(AssertionError):
        sinusoidalFrequencies(7)


@pytest.mark.parametrize("x", [torch.tensor(0.3), torch.rand(5), torch.arange(10)],
                         ids=["scalar", "float_vector", "long_vector"])
def test_features_match_reference(x):
    out = sinusoidalFeatures(x, sinusoidalFrequencies(D))
    assert out.shape == (x.numel(), D)
    assert torch.allclose(out, reference(x, D))


def test_features_unit_norm_per_frequency():
    # sin^2 + cos^2 = 1 for each frequency, so ||feature||^2 = nDims / 2
    out = sinusoidalFeatures(torch.rand(8) * 100, sinusoidalFrequencies(D))
    assert torch.allclose((out ** 2).sum(-1), torch.full((8,), D / 2.))


# ------------------------ classes match the old code ------------------------

def test_fourier_time_embedding_unchanged():
    t = torch.rand(7)
    assert torch.allclose(fourierTimeEmbedding(D)(t), reference(t, D))


def test_sinusoidal_position_embedding_unchanged():
    pos = torch.arange(12)
    out = sinusoidalPositionEmbedding(D)(pos)
    assert out.shape == (12, D)
    assert torch.allclose(out, reference(pos, D))


def test_sinusoidal_position_embedding_rejects_batched_positions():
    with pytest.raises(AssertionError):
        sinusoidalPositionEmbedding(D)(torch.arange(12).reshape(3, 4))


def test_film_time_embedding_unchanged():
    film = filmTimeEmbedding(D, [3, 5])
    t = torch.rand(4)
    h = reference(t, D)
    params = film.out(h)
    expected = params.split([6, 10], dim=-1)
    out = film(t)
    for (gamma, beta), chunk, d in zip(out, expected, [3, 5]):
        assert torch.allclose(gamma, chunk[..., :d])
        assert torch.allclose(beta, chunk[..., d:])


@pytest.mark.parametrize("make", [lambda: fourierTimeEmbedding(D),
                                  lambda: filmTimeEmbedding(D, [3]),
                                  lambda: sinusoidalPositionEmbedding(D)],
                         ids=["fourier", "film", "sinusoidal_position"])
def test_frequencies_buffer_key_unchanged(make):
    # checkpoints saved before the refactor store the buffer as 'frequencies'
    module = make()
    assert "frequencies" in module.state_dict()
    assert torch.allclose(module.state_dict()["frequencies"], sinusoidalFrequencies(D))


# ------------------------ null objects ------------------------

def test_null_time_embedding_ignores_time():
    emb = nullTimeEmbedding()
    layer = torch.nn.Linear(D, 3)
    x = torch.rand(4, D)
    tEmbed = emb(torch.rand(4))
    assert tEmbed.shape == (4, 1)
    for i in range(3):   # every layer index applies the layer to x alone
        assert torch.equal(emb.combine(x, tEmbed, layer, i), layer(x))


def test_null_position_embedding_adds_nothing():
    emb = nullPositionEmbedding(D)
    x = torch.rand(2, 12, D)
    out = x + emb(torch.arange(12))
    assert out.shape == x.shape and torch.equal(out, x)


# ------------------------ feature axis (_expandToMatch / combine) ------------------------

from svipy.embed import timeEmbedding, adaNormTimeEmbedding, identityTimeEmbedding


@pytest.mark.parametrize("L, E", [(12, 16), (16, 16)], ids=["L!=E", "L==E"])
def test_expand_channels_last(L, E):
    # (B, E) -> (B, L, E) with the SAME per-feature value at every position;
    # L == E is the case the old channels-first code got silently wrong
    t = torch.rand(3, E)
    out = timeEmbedding._expandToMatch(t, torch.empty(3, L, E), featureDim=-1)
    assert out.shape == (3, L, E)
    assert torch.equal(out, t[:, None, :].expand(3, L, E))


def test_expand_channels_first_unchanged():
    t = torch.rand(3, 4)
    out = timeEmbedding._expandToMatch(t, torch.empty(3, 4, 5, 6))
    assert out.shape == (3, 4, 5, 6)
    assert torch.equal(out, t[:, :, None, None].expand(3, 4, 5, 6))


def test_expand_flat_is_noop():
    t = torch.rand(3, 4)
    assert timeEmbedding._expandToMatch(t, torch.empty(3, 4)) is t


def test_expand_rejects_batch_axis():
    with pytest.raises(AssertionError):
        timeEmbedding._expandToMatch(torch.rand(3, 4), torch.empty(3, 5, 4), featureDim=0)


@pytest.mark.parametrize("L, E", [(12, 16), (16, 16)], ids=["L!=E", "L==E"])
def test_film_combine_channels_last_scales_features(L, E):
    emb = filmTimeEmbedding(D, [E])
    tEmbed = emb(torch.rand(3))
    gamma, beta = tEmbed[0]
    x = torch.rand(3, L, E)
    out = emb.combine(x, tEmbed, torch.nn.Identity(), 0, featureDim=-1)
    assert torch.allclose(out, gamma[:, None, :] * x + beta[:, None, :])


def test_concat_combine_channels_last():
    emb = identityTimeEmbedding()
    t = torch.rand(3)
    x = torch.rand(3, 5, 4)
    out = emb.combine(x, emb(t), torch.nn.Identity(), 0, featureDim=-1)
    assert out.shape == (3, 5, 5)
    assert torch.equal(out[..., -1], t[:, None].expand(3, 5))


# ------------------------ zero initialisation ------------------------

def test_zero_init_gives_zero_gamma_beta():
    emb = filmTimeEmbedding(D, [3, 5], hiddenDims=[8], zeroInit=True)
    for gamma, beta in emb(torch.rand(4)):
        assert (gamma == 0).all() and (beta == 0).all()


def test_zero_init_adagn_is_identity_modulation():
    emb = adaNormTimeEmbedding(D, [6], zeroInit=True)
    layer = torch.nn.Linear(4, 6)
    x = torch.rand(3, 4)
    assert torch.equal(emb.combine(x, emb(torch.rand(3)), layer, 0), layer(x))


def test_adanorm_zero_init_by_default():
    gamma, beta = adaNormTimeEmbedding(D, [6])(torch.rand(3))[0]
    assert (gamma == 0).all() and (beta == 0).all()


@pytest.mark.parametrize("make", [lambda: filmTimeEmbedding(D, [6]),
                                  lambda: adaNormTimeEmbedding(D, [6], zeroInit=False)],
                         ids=["film_default", "adanorm_opt_out"])
def test_random_init_is_not_zero(make):
    gamma, beta = make()(torch.rand(3))[0]
    assert gamma.abs().sum() > 0


# ------------------------ time scale ------------------------

@pytest.mark.parametrize("make", [lambda **k: fourierTimeEmbedding(D, **k),
                                  lambda **k: filmTimeEmbedding(D, [3], **k),
                                  lambda **k: adaNormTimeEmbedding(D, [3], zeroInit=False, **k)],
                         ids=["fourier", "film", "adanorm"])
def test_time_scale_multiplies_t(make):
    def flat(out):
        return out if torch.is_tensor(out) else torch.cat([x for pair in out for x in pair], dim=-1)
    plain, scaled = make(), make(timeScale=1000.)
    t = torch.rand(4)
    # copy the weights but not the frequencies, which hold the scale
    plain.load_state_dict({k: v for k, v in scaled.state_dict().items() if k != "frequencies"}, strict=False)
    assert torch.allclose(flat(scaled(t)), flat(plain(1000. * t)), atol=1e-3)
    assert not torch.allclose(flat(scaled(t)), flat(plain(t)), atol=1e-1)

    # a checkpoint carries its own scale
    plain.load_state_dict(scaled.state_dict())
    assert torch.equal(flat(plain(t)), flat(scaled(t)))
