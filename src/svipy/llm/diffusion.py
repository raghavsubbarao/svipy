import abc
import math
from typing import Tuple, List  # Optional, Iterable, Union, overload, Tuple, List
# import numpy as np
import torch

from svipy.model import baseTorchModel
from svipy.svi.normflow import timeEmbedding, scalarConditionedNetwork, timeConditionedField
from svipy.svi.diffusion import noiseSchedule, conditionalPath
from svipy.llm.transformer import transformerBlock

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

    def forward(self, xNoise: torch.Tensor, xData: torch.Tensor, t: torch.Tensor, protect=None):
        tx = self._expand(t, xNoise)
        xt = torch.where(xNoise < self.schedule.alpha(tx), xData, self.maskIndex)
        if protect is not None:
            xt = torch.where(protect, xData, xt)
        return xt, (xt == self.maskIndex)

    def revealProbability(self, s: torch.Tensor, t: torch.Tensor):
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


class scalarConditionedDiffusionTransformer(scalarConditionedNetwork):
    def __init__(self, vocabSize: int, embedDim: int, contextLength: int, nHeads: int,
                 nLayers: int, dropout: float = 0., bias:bool=False, isCausal: bool=False):
        super(scalarConditionedDiffusionTransformer, self).__init__()
        self.wordEmbed = torch.nn.Embedding(vocabSize + 1, embedDim)
        self.positionEmbed = torch.nn.Embedding(contextLength, embedDim)
        self.dropout = torch.nn.Dropout(dropout) if dropout > 0 else None

        # transformer blocks
        self.blocks = torch.nn.Sequential(*[transformerBlock(embedDim, contextLength,
                                                             nHeads, dropout, bias, isCausal)
                                            for _ in range(nLayers)])

        self.norm = torch.nn.LayerNorm(embedDim)
        self.ffOut = torch.nn.Linear(embedDim, vocabSize, bias=False)

    def filmDims(self) -> List[int]:
        pass

    def forward(self, z: torch.Tensor, t_embed: torch.Tensor, embedding: timeEmbedding):
        _, seqLen = z.shape
        wordEmbeds = self.wordEmbed(z)
        positionEmbeds = self.positionEmbed(torch.arange(seqLen, device=z.device))
        x = wordEmbeds + positionEmbeds
        if self.dropout:
            x = self.dropout(x)
        x = self.blocks(x)
        x = self.norm(x)
        return self.ffOut(x)  # return the logits


class maskedDiffusionLM(baseTorchModel):
    def __init__(self, pathGenerator: maskedDiscretePath, scoreField: timeConditionedField):
        super(maskedDiffusionLM, self).__init__()
        self.pathGenerator = pathGenerator
        self.scoreField = scoreField


    @staticmethod
    def _unpackBatch(data):
        """
        Accepts either a plain (B, L) token tensor (unconditional pretraining)
        or a (tokens, protect) pair where protect is a (B, L) bool mask of
        positions that are never corrupted (e.g. the prompt) or None.
        """
        if torch.is_tensor(data):
            return data, None
        Xd = data[0]
        Xprotect = data[1] if len(data) > 1 else None
        return Xd, Xprotect

    def computeLoss(self, data) -> dict:
        Xd, Xprotect = self._unpackBatch(data)
        Xd = Xd.to(self.device)
        if Xprotect is not None:
            Xprotect = Xprotect.to(self.device)

        Xn = torch.rand(Xd.shape, device=self.device)
        t = torch.rand(Xd.shape[0], device=self.device)

        Xt, Xm = self.pathGenerator(Xn, Xd, t, Xprotect)
        Xlogit = self.scoreField(Xt, t)

        # per-token cross entropy against the clean tokens - only masked
        # positions contribute (unmasked tokens are carried over unchanged)
        crossEntropy = torch.nn.functional.cross_entropy(torch.transpose(Xlogit, 1, 2), Xd, reduction='none')
        crossEntropy = torch.where(Xm, crossEntropy, 0.)

        # normalise by the number of tokens that COULD have been masked (not
        # the number that were - that varies with t and would break the ELBO)
        # clamp guards against a row that is entirely prompt
        if Xprotect is None:
            nFree = torch.full((Xd.shape[0],), Xd.shape[1], device=self.device, dtype=crossEntropy.dtype)
        else:
            nFree = (Xd.shape[1] - torch.sum(Xprotect, 1)).clamp(min=1).to(crossEntropy.dtype)

        totalLoss = torch.sum(crossEntropy, dim=1) * self.pathGenerator.elboWeight(t) / nFree

        # unweighted, lower variance diagnostic: mean CE over masked tokens
        maskedCrossEntropy = torch.sum(crossEntropy) / torch.sum(Xm).clamp(min=1)

        return {"totalLoss": torch.mean(totalLoss),
                "maskedCrossEntropy": maskedCrossEntropy}

class maskedDiffusionSampler(torch.nn.Module):
    def __init__(self, scoreField: timeConditionedField, path: maskedDiscretePath, tEps: float=1e-3):
        super(maskedDiffusionSampler, self).__init__()
        self.field = scoreField
        self.path = path
        self.tEps = tEps

    def _step(self, xt: torch.Tensor,
              alpha_s: torch.Tensor, alpha_t: torch.Tensor,
              sigma_s: torch.Tensor, sigma_t: torch.Tensor,
              t: torch.Tensor, lamda: float) -> torch.Tensor:

        g = (sigma_s / sigma_t) * torch.sqrt(torch.clamp(1 - alpha_t * alpha_t / (alpha_s * alpha_s), min=0.))
        c = torch.sqrt(torch.clamp(sigma_s * sigma_s - lamda * lamda * g * g, min=0.))
        eta = self.field(xt, t)

        return (alpha_s / alpha_t) * (xt + sigma_t * eta) - c * eta + lamda * g * torch.randn_like(xt, device=xt.device)

    def interpolate(self, xt: torch.Tensor, s: float, t: float,
                    lamda: float, nSteps: int) -> torch.Tensor:
        s = max(s, self.tEps)
        t = min(t, 1. - self.tEps)
        assert (s < t), f"s={s}, t={t} left no room between them after clamping to tEps={self.tEps}"

        # alpha/sigma depend only on the time steps which are known upfront
        # so we compute them in a single vectorized call here rather than
        # computing them within backward. Also avoids computing them twice
        # (once when the time is at the beginning and the other at the end
        # of the interval).
        times = torch.linspace(t, s, nSteps + 1, device=xt.device, dtype=xt.dtype)
        alphas = self.path.schedule.alpha(times)
        sigmas = self.path.schedule.sigma(times)

        xs = xt
        for i in range(nSteps):
            xs = self._step(xs, alphas[i + 1], alphas[i], sigmas[i + 1], sigmas[i], times[i], lamda)

        return xs

    def forward(self, xt: torch.Tensor, s: float, t: float, lamda: float, nSteps: int) -> torch.Tensor:
        return self.interpolate(xt, s, t, lamda, nSteps)