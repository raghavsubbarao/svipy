"""
Tests for svipy.llm.diffusion.maskedDiscretePath and the discrete noise schedules.

Convention under test: t=0 is clean data, t=1 is fully masked, alpha(t) is the
probability that a token survives (is NOT masked) at time t.
"""
import pytest
import torch

from svipy.llm.diffusion import (
    maskedDiscretePath,
    linearNoiseSchedule,
    trigonometricNoiseSchedule,
    scalarConditionedDiffusionTransformer,
)

V, B, L = 50, 64, 32  # vocab size, batch size, sequence length


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture(params=[linearNoiseSchedule, trigonometricNoiseSchedule],
                ids=lambda c: c.__name__)
def schedule(request):
    return request.param()


@pytest.fixture
def path(schedule):
    return maskedDiscretePath(schedule, V)


@pytest.fixture
def batch():
    return torch.randint(0, V, (B, L)), torch.rand(B, L)


# ----------------------------- forward -----------------------------

def test_t0_masks_nothing(path, batch):
    x0, u = batch
    xt, m = path(u, x0, torch.zeros(B))
    assert m.sum() == 0
    assert torch.equal(xt, x0)


def test_t1_masks_everything(path, batch):
    x0, u = batch
    xt, m = path(u, x0, torch.ones(B))
    assert m.all()
    assert (xt == path.maskIndex).all()


def test_output_types_and_shapes(path, batch):
    x0, u = batch
    xt, m = path(u, x0, torch.rand(B))
    assert xt.dtype == torch.long and xt.shape == x0.shape
    assert m.dtype == torch.bool and m.shape == x0.shape


def test_input_not_mutated(path, batch):
    x0, u = batch
    x0Copy = x0.clone()
    path(u, x0, torch.rand(B))
    assert torch.equal(x0, x0Copy)


def test_unmasked_equal_data_and_masked_equal_mask_index(path, batch):
    x0, u = batch
    xt, m = path(u, x0, torch.rand(B))
    assert torch.equal(xt[~m], x0[~m])
    assert (xt[m] == path.maskIndex).all()


def test_mask_index_outside_vocabulary(path):
    assert path.maskIndex == V
    assert path.nTokens == V + 1


@pytest.mark.parametrize("tValue", [0.1, 0.3, 0.7, 0.9])
def test_masked_fraction_matches_schedule(path, schedule, tValue):
    n = 4096
    x0 = torch.randint(0, V, (n, L))
    _, m = path(torch.rand(n, L), x0, torch.full((n,), tValue))
    expected = 1. - schedule.alpha(torch.tensor(tValue)).item()
    assert m.float().mean().item() == pytest.approx(expected, abs=0.01)


def test_protected_positions_never_masked(path, batch):
    x0, u = batch
    protect = torch.zeros(B, L, dtype=torch.bool)
    protect[:, :8] = True
    xt, m = path(u, x0, torch.ones(B), protect=protect)
    assert not m[protect].any()
    assert torch.equal(xt[protect], x0[protect])
    assert m[~protect].all()  # everything else is masked at t=1


def test_masks_are_nested_in_time(path, batch):
    # same uniforms => each token has a fixed masking time, so the set of
    # masked positions can only grow with t
    x0, u = batch
    _, mS = path(u, x0, torch.full((B,), 0.2))
    _, mT = path(u, x0, torch.full((B,), 0.7))
    assert not (mS & ~mT).any()


# --------------------------- elbo weight ---------------------------

def test_elbo_weight_finite_at_endpoints(path):
    w = path.elboWeight(torch.tensor([0., 1e-6, 0.5, 1.]))
    assert torch.isfinite(w).all()
    assert (w > 0).all()


def test_elbo_weight_linear_is_one_over_t():
    path = maskedDiscretePath(linearNoiseSchedule(), V)
    t = torch.tensor([0.1, 0.5, 0.9, 1.0])
    assert torch.allclose(path.elboWeight(t), 1. / t)


# ------------------------ reveal probability -----------------------

def test_reveal_probability(path, schedule):
    s = torch.tensor([0., 0.5])
    t = torch.tensor([1., 1.])
    r = path.revealProbability(s, t)
    assert r[0].item() == pytest.approx(1.)  # last step reveals everything
    assert r[1].item() == pytest.approx(schedule.alpha(torch.tensor(0.5)).item())


def test_reveal_probability_in_unit_interval(path):
    t = torch.linspace(0.05, 1., 20)
    s = t * 0.5
    r = path.revealProbability(s, t)
    assert ((r >= 0) & (r <= 1)).all()


# ----------------------------- denoiser ----------------------------

def test_denoiser_output_shape(path, batch):
    x0, u = batch
    net = scalarConditionedDiffusionTransformer(V, 64, L, 4, 2, 0.1)
    xt, _ = path(u, x0, torch.rand(B))
    logits = net(xt, None, None)
    assert logits.shape == (B, L, V)  # never predicts the mask token


# ------------------------ schedule validity ------------------------

from svipy.svi.diffusion import (
    linearOTNoiseSchedule,
    reversedNoiseSchedule,
    linearVarPreservingNoiseSchedule,
    trigonometricVarPreservingNoiseSchedule,
)


@pytest.mark.parametrize("schedule", [
    linearNoiseSchedule(),
    trigonometricNoiseSchedule(),
    trigonometricVarPreservingNoiseSchedule(),   # cos(pi t / 2): 1 -> 0
    reversedNoiseSchedule(linearOTNoiseSchedule(sigmaMin=0.)),  # 1 - t
], ids=lambda s: type(s).__name__ + (f"({type(s.schedule).__name__})" if hasattr(s, "schedule") else ""))
def test_valid_masking_schedules_accepted(schedule):
    path = maskedDiscretePath(schedule, V)
    assert path.checkNoiseSchedule()


@pytest.mark.parametrize("schedule", [
    linearOTNoiseSchedule(),               # alpha(0) = 0: runs backwards
    linearVarPreservingNoiseSchedule(),    # alpha(1) ~ 0.0066: never fully masked
], ids=lambda s: type(s).__name__)
def test_invalid_masking_schedules_rejected(schedule):
    with pytest.raises(AssertionError):
        maskedDiscretePath(schedule, V)


def test_non_monotone_schedule_rejected():
    class bumpSchedule(linearNoiseSchedule):
        # starts at 1, ends at 0, but rises in the middle
        def alpha(self, t):
            return (1. - t) + 0.3 * torch.sin(torch.pi * t) ** 2 * torch.sin(4 * torch.pi * t)

    with pytest.raises(AssertionError):
        maskedDiscretePath(bumpSchedule(), V)
