"""
Tests for svipy.llm.diffusion.maskedDiffusionLMSampler.

Convention: sampling runs from t (more masked) down to s (less masked). With
s=0 the last step has reveal probability 1, so no [M] tokens may survive.
"""
import pytest
import torch

from svipy.embed import timeConditionedField, nullTimeEmbedding
from svipy.llm.diffusion import (
    maskedDiscretePath,
    linearNoiseSchedule,
    trigonometricNoiseSchedule,
    scalarConditionedDiffusionTransformer,
    maskedDiffusionLMSampler,
)

V, B, L = 50, 16, 32  # vocab size, batch size, sequence length
NPROMPT = 8


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture(params=[linearNoiseSchedule, trigonometricNoiseSchedule],
                ids=lambda c: c.__name__)
def path(request):
    return maskedDiscretePath(request.param(), V)


@pytest.fixture
def field():
    net = scalarConditionedDiffusionTransformer(V, 32, L, 4, 2, dropout=0.1)
    return timeConditionedField(net, nullTimeEmbedding())


@pytest.fixture
def sampler(path, field):
    return maskedDiffusionLMSampler(path, field)


@pytest.fixture
def start(path):
    """All-mask state with a clean prompt in the first NPROMPT positions."""
    x = torch.full((B, L), path.maskIndex)
    x[:, :NPROMPT] = torch.randint(0, V, (B, NPROMPT))
    return x


# ------------------------ end state ------------------------

@pytest.mark.parametrize("nSteps", [1, 3, 16, 100])
def test_no_masks_remain(sampler, path, start, nSteps):
    out = sampler.interpolate(start, 0., 1., nSteps)
    assert not (out == path.maskIndex).any()


def test_output_dtype_and_range(sampler, start):
    out = sampler.interpolate(start, 0., 1., 8)
    assert out.dtype == torch.long and out.shape == start.shape
    assert ((out >= 0) & (out < V)).all()


def test_prompt_preserved(sampler, start):
    out = sampler.interpolate(start, 0., 1., 8)
    assert torch.equal(out[:, :NPROMPT], start[:, :NPROMPT])


def test_input_not_mutated(sampler, start):
    startCopy = start.clone()
    sampler.interpolate(start, 0., 1., 8)
    assert torch.equal(start, startCopy)


def test_forward_matches_interpolate_contract(sampler, path, start):
    out = sampler(start, 0., 1., 4)
    assert not (out == path.maskIndex).any()


# ------------------------ reverse dynamics ------------------------

def test_revealed_tokens_never_change(sampler, path, start):
    # sample part way, then finish: anything revealed at s=0.5 must survive
    mid = sampler.interpolate(start, 0.5, 1., 4)
    revealed = mid != path.maskIndex
    out = sampler.interpolate(mid, 0., 0.5, 4)
    assert torch.equal(out[revealed], mid[revealed])


@pytest.mark.parametrize("s", [0.2, 0.6, 0.9])
def test_one_step_reveal_fraction_matches_path(sampler, path, s):
    n = 2000
    x = torch.full((n, L), path.maskIndex)
    out = sampler.interpolate(x, s, 1., 1)
    frac = (out != path.maskIndex).float().mean().item()
    expected = path.revealProbability(torch.tensor(s), torch.tensor(1.)).item()
    assert frac == pytest.approx(expected, abs=0.01)


def test_samples_come_from_model_distribution(path):
    # a denoiser whose logits put all mass on one token must only emit that token
    target = 7
    net = scalarConditionedDiffusionTransformer(V, 32, L, 4, 2)
    net.ffOut = torch.nn.Linear(32, V, bias=True)
    with torch.no_grad():
        net.ffOut.weight.zero_()
        net.ffOut.bias.fill_(-1e4)
        net.ffOut.bias[target] = 0.
    sampler = maskedDiffusionLMSampler(path, timeConditionedField(net, nullTimeEmbedding()))
    out = sampler.interpolate(torch.full((B, L), path.maskIndex), 0., 1., 5)
    assert (out == target).all()


# ------------------------ argument checks ------------------------

@pytest.mark.parametrize("s, t", [(0.5, 0.5), (0.7, 0.2)])
def test_bad_time_interval_raises(sampler, start, s, t):
    with pytest.raises(AssertionError):
        sampler.interpolate(start, s, t, 4)


# ------------------------ module state ------------------------

@pytest.mark.parametrize("initiallyTraining", [True, False], ids=["train", "eval"])
def test_train_mode_restored(sampler, field, start, initiallyTraining):
    field.train(initiallyTraining)
    sampler.interpolate(start, 0., 1., 4)
    assert field.training == initiallyTraining
    assert all(m.training == initiallyTraining for m in field.modules())


def test_field_in_eval_mode_while_sampling(sampler, field, start):
    seen = []
    handle = field.register_forward_pre_hook(lambda mod, args: seen.append(mod.training))
    field.train()
    sampler.interpolate(start, 0., 1., 4)
    handle.remove()
    assert seen and not any(seen)


def test_no_autograd_graph(sampler, field, start):
    calls = []
    handle = field.register_forward_hook(lambda mod, args, out: calls.append(out.requires_grad))
    sampler.interpolate(start, 0., 1., 4)
    handle.remove()
    assert calls and not any(calls)


# ------------------------ confidence-ordered unmasking ------------------------

@pytest.fixture
def confSampler(path, field):
    return maskedDiffusionLMSampler(path, field, unmasking='confidence')


def test_unknown_unmasking_rejected(path, field):
    with pytest.raises(AssertionError):
        maskedDiffusionLMSampler(path, field, unmasking='greedy')


@pytest.mark.parametrize("nSteps", [1, 3, 16, 100])
def test_confidence_no_masks_remain(confSampler, path, start, nSteps):
    out = confSampler.interpolate(start, 0., 1., nSteps)
    assert not (out == path.maskIndex).any()
    assert ((out >= 0) & (out < V)).all()


def test_confidence_prompt_preserved(confSampler, start):
    out = confSampler.interpolate(start, 0., 1., 8)
    assert torch.equal(out[:, :NPROMPT], start[:, :NPROMPT])


def test_confidence_revealed_tokens_never_change(confSampler, path, start):
    mid = confSampler.interpolate(start, 0.5, 1., 4)
    revealed = mid != path.maskIndex
    out = confSampler.interpolate(mid, 0., 0.5, 4)
    assert torch.equal(out[revealed], mid[revealed])


@pytest.mark.parametrize("s", [0.2, 0.6, 0.9])
def test_confidence_reveal_count_matches_path(confSampler, path, s):
    # same expected number of reveals per step as the random sampler
    x = torch.full((2000, L), path.maskIndex)
    out = confSampler.interpolate(x, s, 1., 1)
    frac = (out != path.maskIndex).float().mean().item()
    expected = path.revealProbability(torch.tensor(s), torch.tensor(1.)).item()
    assert frac == pytest.approx(expected, abs=0.01)


def test_confidence_mask_picks_most_confident():
    masked = torch.tensor([[True, True, False, True, True]])
    confidence = torch.tensor([[0.1, 0.9, 1.0, 0.5, 0.3]])
    # revealProb 0.5 of 4 masked -> exactly 2 (no fractional part to round)
    mask = maskedDiffusionLMSampler._confidenceRevealMask(masked, confidence, torch.tensor(0.5))
    assert mask.tolist() == [[False, True, False, True, False]]   # never the unmasked position 2


def test_confidence_mask_reveals_all_at_final_step():
    masked = torch.rand(8, 20) < 0.5
    mask = maskedDiffusionLMSampler._confidenceRevealMask(masked, torch.rand(8, 20), torch.tensor(1.))
    assert torch.equal(mask, masked)


def test_confidence_mask_stochastic_rounding_is_unbiased():
    masked = torch.ones(20000, 3, dtype=torch.bool)
    mask = maskedDiffusionLMSampler._confidenceRevealMask(masked, torch.rand(20000, 3), torch.tensor(0.5))
    assert mask.sum(-1).float().mean().item() == pytest.approx(1.5, abs=0.02)   # 3 * 0.5


def test_random_unmasking_is_default(sampler):
    assert sampler.unmasking == 'random'
