from typing import List, Optional
import torch

from svipy.model import baseTorchModel
from svipy.embed import (timeEmbedding, scalarConditionedNetwork, timeConditionedField,
                         positionEmbedding, learnablePositionEmbedding, nullTimeEmbedding,
                         adaNormTimeEmbedding, rotaryPositionEmbedding)
from svipy.svi.diffusion import noiseSchedule
from svipy.llm.transformer import transformerBlock, baseTransformer


class linearNoiseSchedule(noiseSchedule):
    def __init__(self):
        super(linearNoiseSchedule, self).__init__()

    def alpha(self, t):
        return 1. - t

    def dalpha(self, t):
        return -torch.ones_like(t)


class trigonometricNoiseSchedule(noiseSchedule):
    def __init__(self):
        super(trigonometricNoiseSchedule, self).__init__()

    def alpha(self, t):
        return torch.cos(t * torch.pi / 2.)

    def dalpha(self, t):
        return -torch.sin(t * torch.pi / 2.) * torch.pi / 2.


class maskedDiscretePath(torch.nn.Module):
    def __init__(self, schedule: noiseSchedule, vocabSize: int, tEps: float=1e-3):
        super(maskedDiscretePath, self).__init__()
        self.schedule = schedule
        self.maskIndex = vocabSize
        self.nTokens = vocabSize + 1
        self.tEps = tEps
        assert self.checkNoiseSchedule(), \
            (f"{type(schedule).__name__} is not a valid masking schedule: alpha (the "
             f"token survival probability) must satisfy alpha(0)=1, alpha(1)~0 and be "
             f"non-increasing on [0, 1]")

    def checkNoiseSchedule(self, tol: float = 1.0e-6, nGrid: int = 101) -> bool:
        """
        alpha(t) is the probability a token survives (is not masked) to time t,
        so a valid masking schedule must start with nothing masked, end with
        everything masked, and never unmask a token as t increases.
        """
        alpha = self.schedule.alpha(torch.linspace(0., 1., nGrid))

        startsClean = abs(alpha[0].item() - 1.) <= tol             # alpha(0) == 1
        endsMasked = abs(alpha[-1].item()) <= tol                  # alpha(1) ~ 0
        nonIncreasing = bool((torch.diff(alpha) <= tol).all())     # alpha non-increasing

        return startsClean and endsMasked and nonIncreasing

    def forward(self, xNoise: torch.Tensor, xData: torch.Tensor, t: torch.Tensor, protect=None):
        tx = self._expand(t, xNoise)
        xt = torch.where(xNoise < self.schedule.alpha(tx), xData, self.maskIndex)
        if protect is not None:
            xt = torch.where(protect, xData, xt)
        return xt, (xt == self.maskIndex)

    def revealProbability(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        assert (s <= t).all()
        alpha_s, alpha_t = self.schedule.alpha(s), self.schedule.alpha(t)
        return (alpha_s - alpha_t) / (1. - alpha_t)

    def elboWeight(self, t: torch.Tensor):
        t = t.clamp(min=self.tEps)
        return -self.schedule.dalpha(t) / (1. - self.schedule.alpha(t))

    @staticmethod
    def _expand(t, x):
        assert t.dim() == 1 and t.shape[0] == x.shape[0]
        return t.view(t.shape[0], *([1] * (x.dim() - 1)))


class diffTransformerBlock(transformerBlock):
    """
    transformerBlock with the call signature a diffusion denoiser needs:
    forward(input, tEmbed, embedding, i). The LLM transformerBlock is reused
    unchanged (same parameters, same state_dict keys); this class only adds
    the conditioning signature and a single override point, _norm, which is
    the only place time-conditioned subclasses differ.

    nFilmLayers: how many FiLM (gamma, beta) slots one block consumes, so the
    denoiser can size filmDims() and advance the slot index i without
    hard-coding it.
    """
    nFilmLayers = 0

    def _norm(self, x: torch.Tensor, k: int, tEmbed, embedding: Optional[timeEmbedding], i: int) -> torch.Tensor:
        """apply the k-th (0: pre-attention, 1: pre-MLP) layer norm"""
        return (self.norm1, self.norm2)[k](x)

    def _drop(self, y: torch.Tensor) -> torch.Tensor:
        return self.dropout(y) if self.dropout else y

    def forward(self, input: torch.Tensor, tEmbed: Optional[torch.Tensor] = None,
                embedding: Optional[timeEmbedding] = None, i: int = 0) -> torch.Tensor:
        # pre-norm residual block: b x nTokens x embedDim throughout
        y = input + self._drop(self.mha(self._norm(input, 0, tEmbed, embedding, i)))
        return y + self._drop(self.mlp(self._norm(y, 1, tEmbed, embedding, i)))


class filmTransformerBlock(diffTransformerBlock):
    """
    adaLN block: both layer norms lose their own affine and are modulated by
    the time embedding instead, using FiLM slots i (attention) and i + 1 (MLP).
    """
    nFilmLayers = 2

    def __init__(self, embedDim: int, contextLen: int, nHeads: int,
                 dropout: float = 0., bias: bool = False,
                 isCausal: bool = False, expansionRatio: int = 4,
                 rope: Optional[rotaryPositionEmbedding] = None):
        super(filmTransformerBlock, self).__init__(embedDim, contextLen, nHeads, dropout,
                                                   bias, isCausal, expansionRatio, rope)

        # layer norms are now pure normalization (zero mean, unit variance);
        # scale and shift come from the time embedding
        self.norm1 = torch.nn.LayerNorm(embedDim, elementwise_affine=False)
        self.norm2 = torch.nn.LayerNorm(embedDim, elementwise_affine=False)

    def _norm(self, x: torch.Tensor, k: int, tEmbed, embedding: timeEmbedding, i: int) -> torch.Tensor:
        # tokens are channels-last (B, L, E): gamma/beta broadcast over L
        return embedding.combine(x, tEmbed, (self.norm1, self.norm2)[k], i + k, featureDim=-1)


class scalarConditionedDiffusionTransformer(baseTransformer, scalarConditionedNetwork):
    def __init__(self, vocabSize: int, embedDim: int, contextLen: int,
                 nHeads: int, nLayers: int, dropout: float = 0., bias:bool=False,
                 positionEmbed: Optional[positionEmbedding] = None,
                 rope: Optional[rotaryPositionEmbedding] = None,
                 filmConditioned: bool = False):
        blockClass = filmTransformerBlock if filmConditioned else diffTransformerBlock
        super(scalarConditionedDiffusionTransformer, self).__init__(vocabSize + 1, vocabSize, embedDim, contextLen,
                                                                    nHeads, nLayers, dropout, bias, isCausal=False,
                                                                    expansionRatio=4, blockClass=blockClass,
                                                                    positionEmbed=positionEmbed, rope=rope)

        self.filmConditioned = filmConditioned

    def filmDims(self) -> List[int]:
        # one entry per FiLM slot, in the order forward() consumes them
        assert self.filmConditioned, ("filmDims() is only meaningful for a network built with "
                                      "filmConditioned=True")
        return [self.embedDim] * sum(block.nFilmLayers for block in self.blocks)

    def supportsEmbedding(self, embedding: timeEmbedding) -> bool:
        if self.filmConditioned:
            return isinstance(embedding, adaNormTimeEmbedding)
        else:
            return isinstance(embedding, nullTimeEmbedding)

    def forward(self, input: torch.Tensor, tEmbed: torch.Tensor, embedding: timeEmbedding):
        h, i = self._embed(input), 0

        for block in self.blocks:
            h = block(h, tEmbed, embedding, i)
            i += block.nFilmLayers

        h = self._head(h)
        return h  # return the logits


class maskedDiffusionLM(baseTorchModel):
    def __init__(self, pathGenerator: maskedDiscretePath, scoreField: timeConditionedField):
        super(maskedDiffusionLM, self).__init__()
        self.pathGenerator = pathGenerator
        self.scoreField = scoreField


    @staticmethod
    def _unpackBatch(data):
        """
        Accepts either a plain B x L tensor (unconditional pretraining)
        or a (tokens, protect) pair where protect is a (B, L) bool mask of
        positions that are never corrupted (e.g. the prompt) or None.
        """
        if torch.is_tensor(data):
            return data, None
        Xd = data[0]
        protect = data[1] if len(data) > 1 else None
        return Xd, protect

    def computeLoss(self, data) -> dict:
        Xd, protect = self._unpackBatch(data)
        Xd = Xd.to(self.device)
        if protect is not None:
            protect = protect.to(self.device)

        Xn = torch.rand(Xd.shape, device=self.device)
        t = torch.rand(Xd.shape[0], device=self.device)

        Xt, Xm = self.pathGenerator(Xn, Xd, t, protect)
        Xlogit = self.scoreField(Xt, t)  # B x T x V

        # per-token cross entropy against the clean tokens - only masked
        # positions contribute (unmasked tokens are carried over unchanged)
        crossEntropy = torch.nn.functional.cross_entropy(torch.transpose(Xlogit, 1, 2),
                                                         Xd, reduction='none')
        crossEntropy = torch.where(Xm, crossEntropy, 0.)

        # normalize by the number of tokens that COULD have been masked (not
        # the number that were - that varies with t and would break the ELBO)
        if protect is None:
            nFree = torch.full((Xd.shape[0],), Xd.shape[1], device=self.device, dtype=crossEntropy.dtype)
        else:
            # guard against input which is all context
            nFree = (Xd.shape[1] - torch.sum(protect, 1)).clamp(min=1).to(crossEntropy.dtype)

        totalLoss = torch.sum(crossEntropy, dim=1) * self.pathGenerator.elboWeight(t) / nFree

        # unweighted, lower variance diagnostic: mean CE over masked tokens
        maskedCrossEntropy = torch.sum(crossEntropy) / torch.sum(Xm).clamp(min=1)

        return {"totalLoss": torch.mean(totalLoss),
                "maskedCrossEntropy": maskedCrossEntropy}


class maskedDiffusionLMSampler(torch.nn.Module):
    """
    Reverse (unmasking) sampler for maskedDiffusionLM. Each step from time
    t_i to t_{i+1} < t_i samples a token for every masked position from the
    denoiser and reveals some of them; revealed tokens never change again.

    Every mode reveals, on average, p * nMasked positions per row per step,
    where p = (alpha_s - alpha_t) / (1 - alpha_t) is the path's reveal
    probability. They differ in how many are revealed in a given step and
    which positions are chosen:

      'exact'      - each masked position is revealed independently with
                     probability p, so the count per row is
                     Binomial(nMasked, p). This is the exact reverse process.
      'random'     - (default) the count per row is floor or ceil of
                     p * nMasked (stochastically rounded, so unbiased), and
                     the positions are chosen uniformly at random. For a
                     denoiser that ignores t this is still a valid sampler
                     (masked diffusion = any-order autoregression; the
                     schedule only sets how many tokens are decoded in
                     parallel), with less variable parallel decoding than
                     'exact'.
      'confidence' - the same count rule as 'random', but the positions are
                     those whose sampled token the model gives the highest
                     probability (MaskGIT-style ordering). A heuristic: it
                     does not sample the model's distribution, but it delays
                     uncertain positions until more context is visible,
                     which usually gives better samples at a given nSteps.

    A step that would reveal nothing returns its input without calling the
    denoiser. The count (and for 'exact' the positions) is known before the
    forward pass, so this skip is exact in every mode. It saves most when
    nSteps is large compared with the number of masked positions.
    """
    UNMASKING = ('exact', 'random', 'confidence')

    def __init__(self, path: maskedDiscretePath,
                 scoreField: timeConditionedField, unmasking: str = 'random'):
        super(maskedDiffusionLMSampler, self).__init__()
        assert unmasking in self.UNMASKING, f"unmasking must be one of {self.UNMASKING}, got {unmasking!r}"
        self.field = scoreField
        self.path = path
        self.unmasking = unmasking

    def _step(self, xt: torch.Tensor, revealProb: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        masked = (xt == self.path.maskIndex)  # positions still to be revealed

        def getTokens():
            # the only forward pass of the step: a candidate token for every position
            logits = self.field(xt, t)  # B x T x V
            dist = torch.distributions.Categorical(logits=logits)
            return dist.sample(), dist

        if self.unmasking == 'exact':
            # positions are fixed by independent coin flips before the forward pass
            revealMask = masked & (torch.rand(xt.shape, device=xt.device) < revealProb)
            if not revealMask.any():
                return xt   # nothing revealed in any row: skip the denoiser

            sampleTokens, _ = getTokens()
        else:
            # how many to reveal per row is known before the forward pass;
            # which ones ('confidence') may need the denoiser's output
            nReveal = self._revealCounts(masked, revealProb)
            if not (nReveal > 0).any():
                return xt   # nothing revealed in any row: skip the denoiser

            sampleTokens, dist = getTokens()
            if self.unmasking == 'confidence':
                scores = dist.probs.gather(-1, sampleTokens.unsqueeze(-1)).squeeze(-1)
            else:
                scores = torch.rand(xt.shape, device=xt.device)
            revealMask = self._topScoresMask(masked, scores, nReveal)

        # revealMask is a subset of masked, so revealed tokens are never overwritten
        return torch.where(revealMask, sampleTokens, xt)

    @staticmethod
    def _revealCounts(masked: torch.Tensor, revealProb: torch.Tensor) -> torch.Tensor:
        """
        Number of positions to reveal in each row ('random' / 'confidence').
        The mean is nMasked * revealProb, the same as 'exact'; it is rounded
        stochastically to floor or ceil so fractional counts are not
        systematically lost, and is exactly nMasked when revealProb == 1.
        :param masked: (B, L) bool, positions still masked
        :param revealProb: scalar reveal probability for this step
        :return: (B,) float counts
        """
        expected = masked.sum(dim=-1).to(revealProb.dtype) * revealProb  # (B,)
        return torch.floor(expected + torch.rand_like(expected))  # (B,)

    @staticmethod
    def _topScoresMask(masked: torch.Tensor, scores: torch.Tensor, nReveal: torch.Tensor) -> torch.Tensor:
        """
        Choose, in each row, the nReveal masked positions with the highest
        score: model confidence for 'confidence', uniform noise for 'random'.
        :param masked: (B, L) bool, positions still masked
        :param scores: (B, L) ranking score of each position
        :param nReveal: (B,) number of positions to reveal per row
        :return: (B, L) bool, positions to reveal (a subset of masked)
        """
        # rank masked positions by score; unmasked ones go last
        score = scores.masked_fill(~masked, float('-inf'))
        rank = score.argsort(dim=-1, descending=True).argsort(dim=-1)            # (B, L): 0 = highest score
        return masked & (rank < nReveal.unsqueeze(-1))

    @torch.no_grad()
    def interpolate(self, xt: torch.Tensor, s: float, t: float,
                    nSteps: int) -> torch.Tensor:
        """
        Run nSteps unmasking steps from time t down to time s < t.
        :param xt: (B, L) token ids at time t; positions equal to the mask
                   index are filled in, all others (e.g. a prompt) are kept
        :param s: end time (0 = fully revealed)
        :param t: start time (1 = fully masked)
        :param nSteps: number of steps (forward passes at most)
        :return: (B, L) token ids at time s
        """
        assert (s < t), f"s={s}, t={t} left no room between them"

        wasTraining = self.field.training
        try:
            self.field.eval()
            times = torch.linspace(t, s, nSteps + 1, device=xt.device, dtype=torch.float)
            revealProbs = self.path.revealProbability(times[1:], times[:-1])   # all steps, one call

            xs = xt
            for i in range(nSteps):
                xs = self._step(xs, revealProbs[i], times[i])
        finally:
            self.field.train(wasTraining)

        return xs

    def forward(self, xt: torch.Tensor, s: float, t: float, nSteps: int) -> torch.Tensor:
        return self.interpolate(xt, s, t, nSteps)
    