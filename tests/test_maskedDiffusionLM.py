"""
Tests for svipy.llm.diffusion.maskedDiffusionLM.computeLoss.

The key closed-form check: a denoiser that predicts the uniform distribution
costs ln(V) per masked token. The expected fraction of free tokens masked at
time t is 1 - alpha(t) and the ELBO weight is -alpha'(t) / (1 - alpha(t)), so
for the linear schedule the per-token ELBO is E_t[(1/t) * t * ln V] = ln V,
independent of t. This tests the weighting and the normalisation together.
"""
import math

import pytest
import torch

from svipy.embed import timeConditionedField, nullTimeEmbedding
from svipy.llm.diffusion import (
    maskedDiscretePath,
    linearNoiseSchedule,
    trigonometricNoiseSchedule,
    scalarConditionedDiffusionTransformer,
    maskedDiffusionLM,
)

V, B, L = 50, 16, 32  # vocab size, batch size, sequence length
NPROMPT = 8


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture(params=[linearNoiseSchedule, trigonometricNoiseSchedule],
                ids=lambda c: c.__name__)
def schedule(request):
    return request.param()


def makeModel(schedule, uniform=False):
    path = maskedDiscretePath(schedule, V)
    net = scalarConditionedDiffusionTransformer(V, 32, L, 4, 2)
    if uniform:
        with torch.no_grad():
            net.ffOut.weight.zero_()  # all logits zero => uniform predictions
    return maskedDiffusionLM(path, timeConditionedField(net, nullTimeEmbedding()))


@pytest.fixture
def tokens():
    return torch.randint(0, V, (B, L))


@pytest.fixture
def protect():
    p = torch.zeros(B, L, dtype=torch.bool)
    p[:, :NPROMPT] = True
    return p


def fixedTime(monkeypatch, value):
    """Make every 1-d torch.rand call (the t draw) return `value`."""
    original = torch.rand

    def fake(*args, **kwargs):
        r = original(*args, **kwargs)
        return torch.full_like(r, value) if r.dim() == 1 else r

    monkeypatch.setattr(torch, "rand", fake)


# ------------------------ batch formats ------------------------

@pytest.mark.parametrize("fmt", ["tensor", "tuple_none", "tuple_one", "tuple_protect"])
def test_accepts_all_batch_formats(schedule, tokens, protect, fmt):
    model = makeModel(schedule)
    data = {"tensor": tokens,
            "tuple_none": (tokens, None),
            "tuple_one": (tokens,),
            "tuple_protect": (tokens, protect)}[fmt]
    out = model.computeLoss(data)
    assert set(out) == {"totalLoss", "maskedCrossEntropy"}
    assert torch.isfinite(out["totalLoss"]) and torch.isfinite(out["maskedCrossEntropy"])
    assert out["totalLoss"].dim() == 0


def test_loss_is_differentiable(schedule, tokens, protect):
    model = makeModel(schedule)
    out = model.computeLoss((tokens, protect))
    out["totalLoss"].backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


# ------------------------ endpoint behaviour ------------------------

def test_zero_loss_at_t0(schedule, tokens, protect, monkeypatch):
    # nothing is masked at t=0, so nothing contributes to the loss
    fixedTime(monkeypatch, 0.)
    model = makeModel(schedule)
    out = model.computeLoss((tokens, protect))
    assert out["totalLoss"].item() == 0.
    assert out["maskedCrossEntropy"].item() == 0.


def test_fully_protected_rows_do_not_divide_by_zero(schedule, tokens):
    model = makeModel(schedule)
    allProtected = torch.ones(B, L, dtype=torch.bool)
    out = model.computeLoss((tokens, allProtected))
    assert out["totalLoss"].item() == 0.


# ------------------------ closed-form check ------------------------

def test_uniform_model_masked_cross_entropy_is_ln_v(schedule, tokens):
    model = makeModel(schedule, uniform=True)
    out = model.computeLoss(tokens)
    assert out["maskedCrossEntropy"].item() == pytest.approx(math.log(V), rel=1e-5)


@pytest.mark.parametrize("withProtect", [False, True], ids=["no_protect", "protect"])
def test_uniform_model_elbo_is_ln_v(tokens, protect, withProtect):
    # Monte Carlo over t; linear schedule only, where the weight is exactly 1/t
    model = makeModel(linearNoiseSchedule(), uniform=True)
    data = (tokens, protect) if withProtect else tokens
    with torch.no_grad():
        vals = torch.stack([model.computeLoss(data)["totalLoss"] for _ in range(400)])
    assert vals.mean().item() == pytest.approx(math.log(V), rel=0.05)


@pytest.mark.parametrize("tValue", [0.2, 0.5, 0.9])
def test_uniform_model_elbo_is_ln_v_at_fixed_t(tValue, monkeypatch):
    # with t fixed the expectation over masks alone must give ln V per token
    fixedTime(monkeypatch, tValue)
    model = makeModel(linearNoiseSchedule(), uniform=True)
    tokens = torch.randint(0, V, (512, L))
    with torch.no_grad():
        val = model.computeLoss(tokens)["totalLoss"].item()
    assert val == pytest.approx(math.log(V), rel=0.03)
