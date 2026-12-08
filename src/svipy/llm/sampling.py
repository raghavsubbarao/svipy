"""
Logit filters for sampling from a categorical over the vocabulary.

Shared by the autoregressive (gptLargeLanguageModel.generateText) and
diffusion (maskedDiffusionLMSampler) samplers. Each filter keeps the logits
of the tokens it allows and sets the rest to -inf, so the result can be fed
straight to torch.distributions.Categorical(logits=...). They act on the
last axis, so any leading shape (B, V) or (B, L, V) works.
"""
from typing import Optional

import torch


def topKFilter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Keep the k largest logits along the last axis (ties at the k-th value
    are all kept), set the rest to -inf.
    """
    assert k >= 1, f"top_k must be >= 1, got {k}"
    k = min(k, logits.shape[-1])
    kth = torch.topk(logits, k, dim=-1).values[..., -1:]   # (..., 1)
    return logits.masked_fill(logits < kth, float('-inf'))


def topPFilter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """
    Nucleus filtering (Holtzman et al. 2020): keep the smallest set of
    most-probable tokens whose total probability is at least p, set the
    rest to -inf. The most probable token is always kept.
    """
    assert 0. < p <= 1., f"top_p must be in (0, 1], got {p}"
    sortedLogits, order = torch.sort(logits, dim=-1, descending=True)
    probs = torch.softmax(sortedLogits, dim=-1)
    # probability mass strictly before each token; drop a token once the
    # tokens ranked above it already reach p
    massBefore = torch.cumsum(probs, dim=-1) - probs
    dropSorted = massBefore >= p
    drop = torch.zeros_like(dropSorted).scatter(-1, order, dropSorted)
    return logits.masked_fill(drop, float('-inf'))


def filterLogits(logits: torch.Tensor, topP: Optional[float] = None,
                 topK: Optional[int] = None) -> torch.Tensor:
    """
    top_p if given, otherwise top_k if given, otherwise the logits unchanged.
    """
    if topP is not None:
        return topPFilter(logits, topP)
    if topK is not None:
        return topKFilter(logits, topK)
    return logits
