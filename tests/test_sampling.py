"""
Tests for svipy.llm.sampling (top-k / top-p logit filters).
"""
import pytest
import torch

from svipy.llm.sampling import topKFilter, topPFilter, filterLogits

NEG = float('-inf')


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def kept(logits):
    return torch.isfinite(logits)


# ------------------------ top-k ------------------------

def test_top_k_keeps_k_largest():
    logits = torch.tensor([[1., 5., 3., 4., 2.]])
    assert kept(topKFilter(logits, 2)).tolist() == [[False, True, False, True, False]]


def test_top_k_values_unchanged():
    logits = torch.randn(4, 10)
    out = topKFilter(logits, 3)
    assert torch.equal(out[kept(out)], logits[kept(out)])
    assert (kept(out).sum(-1) == 3).all()


def test_top_k_larger_than_vocab_keeps_all():
    logits = torch.randn(2, 5)
    assert torch.equal(topKFilter(logits, 50), logits)


def test_top_k_works_on_3d():
    logits = torch.randn(2, 7, 10)
    assert (kept(topKFilter(logits, 4)).sum(-1) == 4).all()


def test_top_k_rejects_zero():
    with pytest.raises(AssertionError):
        topKFilter(torch.randn(1, 5), 0)


# ------------------------ top-p ------------------------

def test_top_p_smallest_set_reaching_p():
    # probs 0.5, 0.3, 0.15, 0.05
    logits = torch.log(torch.tensor([[0.15, 0.5, 0.05, 0.3]]))
    assert kept(topPFilter(logits, 0.5)).tolist() == [[False, True, False, False]]
    assert kept(topPFilter(logits, 0.6)).tolist() == [[False, True, False, True]]
    assert kept(topPFilter(logits, 0.8)).tolist() == [[False, True, False, True]]
    assert kept(topPFilter(logits, 0.81)).tolist() == [[True, True, False, True]]


def test_top_p_one_keeps_all():
    logits = torch.randn(3, 8)
    assert torch.equal(topPFilter(logits, 1.0), logits)


def test_top_p_always_keeps_argmax():
    logits = torch.randn(5, 20)
    out = topPFilter(logits, 1e-6)
    assert (kept(out).sum(-1) == 1).all()
    assert torch.equal(out.argmax(-1), logits.argmax(-1))


def test_top_p_kept_mass_at_least_p():
    logits = torch.randn(6, 30)
    for p in [0.3, 0.7, 0.95]:
        mass = (torch.softmax(logits, -1) * kept(topPFilter(logits, p))).sum(-1)
        assert (mass >= p - 1e-6).all()


def test_top_p_works_on_3d():
    logits = torch.randn(2, 7, 10)
    out = topPFilter(logits, 0.9)
    assert out.shape == logits.shape and kept(out).any(-1).all()


@pytest.mark.parametrize("p", [0., -0.1, 1.5])
def test_top_p_rejects_bad_p(p):
    with pytest.raises(AssertionError):
        topPFilter(torch.randn(1, 5), p)


# ------------------------ precedence ------------------------

def test_filter_precedence():
    logits = torch.log(torch.tensor([[0.15, 0.5, 0.05, 0.3]]))
    assert torch.equal(filterLogits(logits), logits)
    assert torch.equal(filterLogits(logits, topK=1), topKFilter(logits, 1))
    assert torch.equal(filterLogits(logits, topP=0.6), topPFilter(logits, 0.6))
    # top_p wins when both are given
    assert torch.equal(filterLogits(logits, topP=0.9, topK=1), topPFilter(logits, 0.9))
