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


# ------------------------ count rule and ranking (static helpers) ------------------------

def test_top_scores_mask_picks_highest_masked():
    masked = torch.tensor([[True, True, False, True, True]])
    scores = torch.tensor([[0.1, 0.9, 1.0, 0.5, 0.3]])
    mask = maskedDiffusionLMSampler._topScoresMask(masked, scores, torch.tensor([2.]))
    assert mask.tolist() == [[False, True, False, True, False]]   # never the unmasked position 2


def test_top_scores_mask_per_row_counts():
    masked = torch.ones(3, 6, dtype=torch.bool)
    mask = maskedDiffusionLMSampler._topScoresMask(masked, torch.rand(3, 6), torch.tensor([0., 2., 6.]))
    assert mask.sum(-1).tolist() == [0, 2, 6]


def test_reveal_counts_all_at_final_step():
    masked = torch.rand(8, 20) < 0.5
    counts = maskedDiffusionLMSampler._revealCounts(masked, torch.tensor(1.))
    assert torch.equal(counts, masked.sum(-1).float())


def test_reveal_counts_zero_prob():
    masked = torch.ones(4, 10, dtype=torch.bool)
    assert (maskedDiffusionLMSampler._revealCounts(masked, torch.tensor(0.)) == 0).all()


def test_reveal_counts_stochastic_rounding_is_unbiased():
    masked = torch.ones(20000, 3, dtype=torch.bool)
    counts = maskedDiffusionLMSampler._revealCounts(masked, torch.tensor(0.5))
    assert set(counts.unique().tolist()) <= {1., 2.}                     # floor or ceil of 1.5
    assert counts.mean().item() == pytest.approx(1.5, abs=0.02)


# ------------------------ every unmasking mode ------------------------

MODES = maskedDiffusionLMSampler.UNMASKING


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("nSteps", [1, 16, 300])
def test_all_modes_finish_and_keep_prompt(path, field, start, mode, nSteps):
    out = maskedDiffusionLMSampler(path, field, unmasking=mode).interpolate(start, 0., 1., nSteps)
    assert not (out == path.maskIndex).any()
    assert torch.equal(out[:, :NPROMPT], start[:, :NPROMPT])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("s", [0.2, 0.6])
def test_all_modes_reveal_fraction_matches_path(path, field, mode, s):
    x = torch.full((2000, L), path.maskIndex)
    out = maskedDiffusionLMSampler(path, field, unmasking=mode).interpolate(x, s, 1., 1)
    frac = (out != path.maskIndex).float().mean().item()
    expected = path.revealProbability(torch.tensor(s), torch.tensor(1.)).item()
    assert frac == pytest.approx(expected, abs=0.01)


def test_count_spread_exact_vs_fixed(path, field):
    # exact: Binomial count per row; random/confidence: floor/ceil of the mean
    x = torch.full((2000, L), path.maskIndex)
    counts = {}
    for mode in MODES:
        out = maskedDiffusionLMSampler(path, field, unmasking=mode).interpolate(x, 0.5, 1., 1)
        counts[mode] = (out != path.maskIndex).sum(-1).float()
    assert counts['exact'].std() > 2.                       # Binomial(32, 0.5) has std ~2.8
    assert counts['random'].max() - counts['random'].min() <= 1
    assert counts['confidence'].max() - counts['confidence'].min() <= 1


# ------------------------ skipping steps that reveal nothing ------------------------

def countForwardCalls(field):
    calls = []
    handle = field.register_forward_hook(lambda mod, args, out: calls.append(1))
    return calls, handle


@pytest.mark.parametrize("mode", MODES)
def test_step_revealing_nothing_skips_network(path, field, start, mode):
    sampler = maskedDiffusionLMSampler(path, field, unmasking=mode)
    calls, handle = countForwardCalls(field)
    with torch.no_grad():
        out = sampler._step(start, torch.tensor(0.), torch.tensor(0.5))
    handle.remove()
    assert torch.equal(out, start) and not calls


@pytest.mark.parametrize("mode", MODES)
def test_fully_revealed_input_skips_network(path, field, mode):
    sampler = maskedDiffusionLMSampler(path, field, unmasking=mode)
    x = torch.randint(0, V, (B, L))
    calls, handle = countForwardCalls(field)
    out = sampler.interpolate(x, 0., 1., 10)
    handle.remove()
    assert torch.equal(out, x) and not calls


@pytest.mark.parametrize("mode", MODES)
def test_many_steps_call_network_fewer_times_than_steps(path, field, mode):
    # 1000 steps for L=32 positions per row: most steps reveal nothing
    sampler = maskedDiffusionLMSampler(path, field, unmasking=mode)
    x = torch.full((1, L), path.maskIndex)
    calls, handle = countForwardCalls(field)
    out = sampler.interpolate(x, 0., 1., 1000)
    handle.remove()
    assert not (out == path.maskIndex).any()
    assert 0 < len(calls) <= L                     # at most one call per revealed position


def test_random_unmasking_is_default(sampler):
    assert sampler.unmasking == 'random'
