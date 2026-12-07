"""
Tests for the diffusion transformer blocks and scalarConditionedDiffusionTransformer.

Key checks:
- diffTransformerBlock is exactly the LLM transformerBlock with a different
  call signature (same parameters, same output)
- a FiLM (adaLN) model with a zero-initialised embedding computes exactly
  what the unconditioned model computes, and stops doing so once trained
- the FiLM path works for L != E and L == E (channels-last broadcasting)
"""
import pytest
import torch

from svipy.embed import (timeConditionedField, nullTimeEmbedding, filmTimeEmbedding,
                         adaNormTimeEmbedding)
from svipy.llm.transformer import transformerBlock
from svipy.llm.diffusion import (diffTransformerBlock, filmTransformerBlock,
                                 scalarConditionedDiffusionTransformer)

V, B, E, H, NLAYERS = 50, 3, 16, 4, 3


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def makeNet(L, film):
    return scalarConditionedDiffusionTransformer(V, E, L, H, NLAYERS, filmConditioned=film).eval()


def makeFilmField(L, zeroInit=True):
    net = makeNet(L, film=True)
    return timeConditionedField(net, adaNormTimeEmbedding(8, net.filmDims(), zeroInit=zeroInit))


# ------------------------ blocks ------------------------

def test_diff_block_matches_llm_block():
    llm = transformerBlock(E, 10, H).eval()
    diff = diffTransformerBlock(E, 10, H).eval()
    assert llm.state_dict().keys() == diff.state_dict().keys()
    diff.load_state_dict(llm.state_dict())
    x = torch.rand(B, 10, E)
    assert torch.allclose(diff(x), llm(x))


def test_film_block_norms_have_no_affine():
    block = filmTransformerBlock(E, 10, H)
    assert block.norm1.weight is None and block.norm2.weight is None


def test_slots_per_block():
    assert diffTransformerBlock.nFilmLayers == 0
    assert filmTransformerBlock.nFilmLayers == 2


# ------------------------ network contract ------------------------

def test_film_dims():
    assert makeNet(10, film=True).filmDims() == [E] * (2 * NLAYERS)


def test_film_dims_rejected_without_film():
    with pytest.raises(AssertionError):
        makeNet(10, film=False).filmDims()


def test_supported_embeddings():
    film, null = makeNet(10, film=True), makeNet(10, film=False)
    dims = film.filmDims()
    assert film.supportsEmbedding(adaNormTimeEmbedding(8, dims))
    assert not film.supportsEmbedding(filmTimeEmbedding(8, dims))   # gamma ~ 0 at init
    assert not film.supportsEmbedding(nullTimeEmbedding())
    assert null.supportsEmbedding(nullTimeEmbedding())
    assert not null.supportsEmbedding(adaNormTimeEmbedding(8, dims))


# ------------------------ FiLM forward ------------------------

@pytest.mark.parametrize("L", [12, E], ids=["L!=E", "L==E"])
def test_film_forward_shape(L):
    field = makeFilmField(L)
    out = field(torch.randint(0, V + 1, (B, L)), torch.rand(B))
    assert out.shape == (B, L, V)


@pytest.mark.parametrize("L", [12, E], ids=["L!=E", "L==E"])
def test_zero_init_film_equals_unconditioned(L):
    # zero-initialised adaLN: (1 + 0) * LN(x) + 0 == LN(x) with unit/zero
    # affine, i.e. exactly the default-initialised unconditioned block
    filmField = makeFilmField(L)
    null = makeNet(L, film=False)
    missing, unexpected = null.load_state_dict(filmField.network.state_dict(), strict=False)
    assert not unexpected
    assert all(".norm1." in k or ".norm2." in k for k in missing)   # only the per-block affines
    nullField = timeConditionedField(null, nullTimeEmbedding())

    x = torch.randint(0, V + 1, (B, L))
    t = torch.rand(B)
    assert torch.allclose(filmField(x, t), nullField(x, t), atol=1e-6)


def test_logits_depend_on_t_once_trained():
    field = makeFilmField(12)
    with torch.no_grad():
        torch.nn.init.normal_(field.timeEmbedding.out.weight, std=0.1)
    x = torch.randint(0, V + 1, (B, 12))
    a = field(x, torch.full((B,), 0.1))
    b = field(x, torch.full((B,), 0.9))
    assert not torch.allclose(a, b)


def test_zero_init_logits_independent_of_t():
    field = makeFilmField(12)
    x = torch.randint(0, V + 1, (B, 12))
    assert torch.allclose(field(x, torch.full((B,), 0.1)), field(x, torch.full((B,), 0.9)))


def test_film_gradients_reach_time_embedding():
    # zero init must not block learning: d(loss)/d(out.weight) is non-zero
    field = makeFilmField(12).train()
    out = field(torch.randint(0, V + 1, (B, 12)), torch.rand(B))
    out.square().mean().backward()
    assert field.timeEmbedding.out.weight.grad.abs().sum() > 0
