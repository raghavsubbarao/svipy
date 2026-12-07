from typing import List, Optional
import torch

from svipy.model import baseTorchModel
from svipy.embed import (timeEmbedding, scalarConditionedNetwork, timeConditionedField,
                         positionEmbedding, learnablePositionEmbedding, nullTimeEmbedding, adaGnTimeEmbedding)
from svipy.recurrent.attention import multiHeadAttentionTorchSDP
from svipy.svi.diffusion import noiseSchedule
# from svipy.llm.transformer import transformerBlock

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



class diffTransformerBlock(torch.nn.Module):

    def __init__(self, embedDim, contextLength, nHeads,
                 dropout: float=0., bias: bool=False, isCausal: bool=False):
        super(diffTransformerBlock, self).__init__()
        self.mha = multiHeadAttentionTorchSDP(n_in=embedDim, n_out=embedDim,
                                              nHeads=nHeads, contextLength=contextLength,
                                              dropout=dropout, bias=bias, isCausal=isCausal)

        # feed forward
        self.mlp = torch.nn.Sequential(torch.nn.Linear(embedDim, 4 * embedDim),
                                       torch.nn.GELU(),
                                       torch.nn.Linear(4 * embedDim, embedDim))

        self.norm1 = torch.nn.LayerNorm(embedDim)
        self.norm2 = torch.nn.LayerNorm(embedDim)
        self.dropout = None
        if dropout > 0.:
            self.dropout = torch.nn.Dropout(dropout)

    def forward(self, input: torch.Tensor, tEmbed: Optional[torch.Tensor] = None,
                embedding: Optional[timeEmbedding] = None, i: Optional[int] = 0) -> torch.Tensor:
        shortcut = input  # skip connection
        y = self.mha(self.norm1(input))  # b x nTokens x embedDim
        if self.dropout:
            y = self.dropout(y)  # b x nTokens x embedDim
        y = y + shortcut  # Add the skip connection

        shortcut = y  # skip connection
        y = self.mlp(self.norm2(y))  # b x nTokens x embedDim
        if self.dropout:
            y = self.dropout(y)  # b x nTokens x embedDim
        y = y + shortcut     # Add the skip connection

        return y


class filmTransformerBlock(diffTransformerBlock):

    def __init__(self, embedDim, contextLength, nHeads,
                 dropout: float = 0., bias: bool = False, isCausal: bool = False):
        super(filmTransformerBlock, self).__init__(embedDim, contextLength, nHeads, dropout, bias, isCausal)

        # layer norms are now pure normalization by mean and average
        # scale and short handled by FiLM/Ada
        self.norm1 = torch.nn.LayerNorm(embedDim, elementwise_affine=False)
        self.norm2 = torch.nn.LayerNorm(embedDim, elementwise_affine=False)

    def forward(self, input: torch.Tensor, tEmbed: torch.Tensor, embedding: timeEmbedding, i: int) -> torch.Tensor:
        shortcut = input  # skip connection
        y = self.mha(embedding.combine(input, tEmbed, self.norm1, i)) # b x nTokens x embedDim
        if self.dropout:
            y = self.dropout(y)  # dropout: b x nTokens x embedDim
        y = y + shortcut  # Add the skip connection

        shortcut = y  # skip connection
        y = self.mlp(embedding.combine(y, tEmbed, self.norm2, i + 1))  # b x nTokens x embedDim
        if self.dropout:
            y = self.dropout(y)  # dropout: b x nTokens x embedDim
        y = y + shortcut  # Add the skip connection

        return y

class scalarConditionedDiffusionTransformer(scalarConditionedNetwork):
    def __init__(self, vocabSize: int, embedDim: int, contextLength: int, nHeads: int,
                 nLayers: int, dropout: float = 0., bias:bool=False, filmConditioned: bool = False,
                 positionEmbed: Optional[positionEmbedding] = None):
        super(scalarConditionedDiffusionTransformer, self).__init__()
        self.embedDim, self.nLayers = embedDim, nLayers
        self.wordEmbed = torch.nn.Embedding(vocabSize + 1, embedDim)
        self.positionEmbed = learnablePositionEmbedding(embedDim, contextLength) if positionEmbed is None else positionEmbed
        assert self.positionEmbed.nDims == embedDim
        assert self.positionEmbed.maxLength() is None or contextLength <= self.positionEmbed.maxLength()

        self.dropout = torch.nn.Dropout(dropout) if dropout > 0 else None

        # transformer blocks
        self.filmConditioned = filmConditioned
        if filmConditioned:
            self.blocks = torch.nn.Sequential(*[filmTransformerBlock(embedDim, contextLength,
                                                                     nHeads, dropout, bias, isCausal=False)
                                                for _ in range(nLayers)])
        else:
            self.blocks = torch.nn.Sequential(*[diffTransformerBlock(embedDim, contextLength,
                                                                     nHeads, dropout, bias, isCausal=False)
                                                for _ in range(nLayers)])

        self.norm = torch.nn.LayerNorm(embedDim)
        self.ffOut = torch.nn.Linear(embedDim, vocabSize, bias=False)

    def filmDims(self) -> List[int]:
        if self.filmConditioned:
            return [self.embedDim] * (2 * self.nLayers)
        else:
            return [self.embedDim] * (0)

    def supportsEmbedding(self, embedding: timeEmbedding) -> bool:
        if self.filmConditioned:
            return isinstance(embedding, adaGnTimeEmbedding)
        else:
            return isinstance(embedding, nullTimeEmbedding)

    def forward(self, input: torch.Tensor, tEmbed: torch.Tensor, embedding: timeEmbedding):
        _, seqLen = input.shape
        wordEmbeds = self.wordEmbed(input)
        positionEmbeds = self.positionEmbed(torch.arange(seqLen, device=input.device))
        x = wordEmbeds + positionEmbeds
        if self.dropout:
            x = self.dropout(x)

        for i, block in enumerate(self.blocks):
            x = block(x, tEmbed, embedding, 2*i)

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
    def __init__(self, path: maskedDiscretePath,
                 scoreField: timeConditionedField):
        super(maskedDiffusionLMSampler, self).__init__()
        self.field = scoreField
        self.path = path

    def _step(self, xt: torch.Tensor, revealProb, t: torch.Tensor) -> torch.Tensor:
        logits = self.field(xt, t)   # B x T x V
        sampleTokens = torch.distributions.Categorical(logits=logits).sample()

        revealMask = torch.rand(xt.shape, device=xt.device) < revealProb

        xSample = torch.where(revealMask, sampleTokens, self.path.maskIndex)
        return torch.where(xt != self.path.maskIndex, xt, xSample)

    @torch.no_grad()
    def interpolate(self, xt: torch.Tensor, s: float, t: float,
                    nSteps: int) -> torch.Tensor:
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
    