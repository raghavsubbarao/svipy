"""
Tests for svipy.llm.gpt (generativePretrainedTransformer, gptLargeLanguageModel)
and the shared baseTransformer sizes.
"""
import math

import pytest
import torch

from svipy.embed import nullPositionEmbedding, rotaryPositionEmbedding
from svipy.llm.gpt import generativePretrainedTransformer, gptLargeLanguageModel
from svipy.llm.diffusion import scalarConditionedDiffusionTransformer

V, E, L, H, NLAYERS, B = 30, 16, 12, 4, 2, 3


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def makeNet(**kw):
    return generativePretrainedTransformer(V, E, L, H, NLAYERS, **kw).eval()


@pytest.fixture
def model():
    return gptLargeLanguageModel(makeNet())


def shiftedBatch(n=B, length=L):
    seq = torch.randint(0, V, (n, length + 1))
    return seq[:, :-1], seq[:, 1:]


# ------------------------ baseTransformer sizes ------------------------

def test_gpt_vocab_sizes():
    net = makeNet()
    assert net.wordEmbed.num_embeddings == V and net.ffOut.out_features == V


def test_diffusion_vocab_sizes():
    # mask token is an input only: V + 1 rows in, V logits out
    net = scalarConditionedDiffusionTransformer(V, E, L, H, NLAYERS)
    assert net.wordEmbed.num_embeddings == V + 1 and net.ffOut.out_features == V


def test_gpt_blocks_are_causal():
    assert all(block.mha.is_causal for block in makeNet().blocks)


# ------------------------ network ------------------------

def test_logits_shape():
    assert makeNet()(torch.randint(0, V, (B, L))).shape == (B, L, V)


@pytest.mark.parametrize("kw", [{}, {"positionEmbed": nullPositionEmbedding(E),
                                     "rope": rotaryPositionEmbedding(E // H, L)}],
                         ids=["learnable", "rope"])
@pytest.mark.parametrize("j", [0, 5, L - 1])
def test_causality(kw, j):
    # changing token j must leave every logit before position j unchanged,
    # and (for j < L-1 with real context use) is allowed to change the rest
    net = makeNet(**kw)
    x = torch.randint(0, V, (B, L))
    y = x.clone()
    y[:, j] = (y[:, j] + 1) % V
    a, b = net(x), net(y)
    assert torch.allclose(a[:, :j], b[:, :j], atol=1e-6)
    assert not torch.allclose(a[:, j:], b[:, j:], atol=1e-6)


def test_shorter_sequences_accepted():
    assert makeNet()(torch.randint(0, V, (B, 5))).shape == (B, 5, V)


# ------------------------ loss ------------------------

def test_loss_keys_and_scalar(model):
    out = model.computeLoss(shiftedBatch())
    assert set(out) == {"totalLoss", "perplexLoss"}
    assert out["totalLoss"].dim() == 0
    assert out["perplexLoss"].item() == pytest.approx(math.exp(out["totalLoss"].item()), rel=1e-5)


def test_uniform_model_loss_is_ln_v(model):
    with torch.no_grad():
        model.gpt.ffOut.weight.zero_()
    out = model.computeLoss(shiftedBatch())
    assert out["totalLoss"].item() == pytest.approx(math.log(V), rel=1e-5)
    assert out["perplexLoss"].item() == pytest.approx(V, rel=1e-4)


def test_loss_is_differentiable(model):
    model.computeLoss(shiftedBatch())["totalLoss"].backward()
    assert model.gpt.ffOut.weight.grad.abs().sum() > 0


def test_loss_uses_supplied_target(model):
    # same inputs, different targets -> different loss
    X, Y = shiftedBatch()
    a = model.computeLoss((X, Y))["totalLoss"]
    b = model.computeLoss((X, (Y + 1) % V))["totalLoss"]
    assert not torch.isclose(a, b)


# ------------------------ generation ------------------------

def test_generate_shape_and_prompt_kept(model):
    prompt = torch.randint(0, V, (B, 4))
    out = model.generateText(prompt, 7, temperature=1.0)
    assert out.shape == (B, 11)
    assert torch.equal(out[:, :4], prompt)
    assert ((out >= 0) & (out < V)).all()


def test_greedy_is_deterministic_and_matches_argmax(model):
    prompt = torch.randint(0, V, (B, 4))
    a = model.generateText(prompt, 5, temperature=0.)
    b = model.generateText(prompt, 5, temperature=0.)
    assert torch.equal(a, b)
    expected = model.gpt(prompt)[:, -1].argmax(-1)
    assert torch.equal(a[:, 4], expected)


def test_sampling_follows_model_distribution(model):
    # put all mass on one token: sampling must only emit it
    with torch.no_grad():
        model.gpt.ffOut.weight.zero_()
        model.gpt.ffOut.bias = torch.nn.Parameter(torch.full((V,), -1e4))
        model.gpt.ffOut.bias[7] = 0.
    out = model.generateText(torch.randint(0, V, (B, 2)), 6, temperature=1.0)
    assert (out[:, 2:] == 7).all()


def test_generation_beyond_context_length(model):
    # prompt + new tokens exceed contextLen: older tokens must be cropped
    out = model.generateText(torch.randint(0, V, (B, L)), 5, temperature=1.0)
    assert out.shape == (B, L + 5)


@pytest.mark.parametrize("initiallyTraining", [True, False], ids=["train", "eval"])
def test_train_mode_restored(model, initiallyTraining):
    model.gpt.train(initiallyTraining)
    model.generateText(torch.randint(0, V, (B, 3)), 3, temperature=1.0)
    assert all(m.training == initiallyTraining for m in model.gpt.modules())


def test_generation_builds_no_graph(model):
    model.gpt.train()
    out = model.generateText(torch.randint(0, V, (B, 3)), 3, temperature=1.0)
    assert not out.requires_grad


# ------------------------ top_p / top_k generation ------------------------

def _fixedLogitsModel(model, probs):
    """make the GPT output the same next-token distribution everywhere"""
    with torch.no_grad():
        model.gpt.ffOut.weight.zero_()
        model.gpt.ffOut.bias = torch.nn.Parameter(torch.log(probs))
    return model


def _probs():
    p = torch.full((V,), 0.01)
    p[3], p[11], p[20] = 0.5, 0.2, 0.1     # after normalising: 0.467, 0.187, 0.093 (cum 0.748), tail 0.0093 each
    return p / p.sum()


def test_top_k_generation_only_emits_top_tokens(model):
    _fixedLogitsModel(model, _probs())
    out = model.generateText(torch.randint(0, V, (64, 2)), 10, temperature=1.0, top_k=2)
    assert set(out[:, 2:].unique().tolist()) <= {3, 11}


def test_top_p_generation_only_emits_nucleus(model):
    _fixedLogitsModel(model, _probs())
    out = model.generateText(torch.randint(0, V, (64, 2)), 10, temperature=1.0, top_p=0.7)
    assert set(out[:, 2:].unique().tolist()) <= {3, 11, 20}


def test_top_p_takes_precedence_over_top_k(model):
    _fixedLogitsModel(model, _probs())
    out = model.generateText(torch.randint(0, V, (64, 2)), 10, temperature=1.0, top_p=0.7, top_k=1)
    assert 11 in out[:, 2:] or 20 in out[:, 2:]   # top_k=1 alone would only emit 3


def test_no_filter_samples_tail_tokens(model):
    _fixedLogitsModel(model, _probs())
    out = model.generateText(torch.randint(0, V, (64, 2)), 10, temperature=1.0)
    assert not set(out[:, 2:].unique().tolist()) <= {3, 11, 20}


def test_greedy_ignores_filters(model):
    prompt = torch.randint(0, V, (B, 4))
    assert torch.equal(model.generateText(prompt, 5, temperature=0., top_p=0.9),
                       model.generateText(prompt, 5, temperature=0.))


def test_eos_not_implemented(model):
    with pytest.raises(NotImplementedError):
        model.generateText(torch.randint(0, V, (B, 2)), 3, temperature=1.0, eos_id=0)
