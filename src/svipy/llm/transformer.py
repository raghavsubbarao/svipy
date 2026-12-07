from typing import Optional
import torch

from svipy.embed import positionEmbedding, learnablePositionEmbedding, rotaryPositionEmbedding
from svipy.recurrent.attention import multiHeadAttentionTorchSDP

class transformerBlock(torch.nn.Module):

    def __init__(self, embedDim: int, contextLen: int, nHeads: int,
                 dropout: float=0., bias: bool=False,
                 isCausal: bool=False, expansionRatio: int = 4,
                 rope: Optional[rotaryPositionEmbedding] = None):
        super(transformerBlock, self).__init__()
        self.mha = multiHeadAttentionTorchSDP(n_in=embedDim, n_out=embedDim, nHeads=nHeads,
                                              contextLen=contextLen, dropout=dropout,
                                              bias=bias, isCausal=isCausal, rope=rope)

        # feed forward
        self.mlp = torch.nn.Sequential(torch.nn.Linear(embedDim, expansionRatio * embedDim),
                                       torch.nn.GELU(),
                                       torch.nn.Linear(expansionRatio * embedDim, embedDim))

        self.norm1 = torch.nn.LayerNorm(embedDim)
        self.norm2 = torch.nn.LayerNorm(embedDim)
        self.dropout = None
        if dropout > 0.:
            self.dropout = torch.nn.Dropout(dropout)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        shortcut = input  # skip connection
        y = self.norm1(input)  # layer norm: b x nTokens x embedDim
        y = self.mha(y)  # attention: b x nTokens x embedDim
        if self.dropout:
            y = self.dropout(y)  # dropout: b x nTokens x embedDim
        y = y + shortcut     # Add the skip connection

        shortcut = y  # skip connection
        y = self.norm2(y)  # layer norm: b x nTokens x embedDim
        y = self.mlp(y)  # feed-forward: b x nTokens x embedDim
        if self.dropout:
            y = self.dropout(y)  # dropout: b x nTokens x embedDim
        y = y + shortcut     # Add the skip connection

        return y


class baseTransformer(torch.nn.Module):
    def __init__(self, vocabSize: int, embedDim: int, contextLen: int, nHeads: int,
                 nLayers: int, dropout: float = 0., bias: bool = False, isCausal: bool = False,
                 expansionRatio: int = 4, blockClass=transformerBlock,
                 positionEmbed: Optional[positionEmbedding] = None,
                 rope: Optional[rotaryPositionEmbedding] = None):
        super(baseTransformer, self).__init__()
        self.embedDim, self.nLayers, self.contextLen = embedDim, nLayers, contextLen
        self.wordEmbed = torch.nn.Embedding(vocabSize, embedDim)
        self.positionEmbed = learnablePositionEmbedding(embedDim, contextLen) if positionEmbed is None else positionEmbed
        assert self.positionEmbed.nDims == embedDim
        assert self.positionEmbed.maxLen() is None or contextLen <= self.positionEmbed.maxLen()

        self.dropout = torch.nn.Dropout(dropout) if dropout > 0 else None

        # transformer blocks
        self.blocks = torch.nn.Sequential(*[blockClass(embedDim, contextLen, nHeads, dropout, bias,
                                                       isCausal=isCausal, rope=rope,
                                                       expansionRatio=expansionRatio)
                                            for _ in range(nLayers)])

        self.norm = torch.nn.LayerNorm(embedDim)
        self.ffOut = torch.nn.Linear(embedDim, vocabSize, bias=False)

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        _, seqLen = tokens.shape
        wordEmbeds = self.wordEmbed(tokens)
        positionEmbeds = self.positionEmbed(torch.arange(seqLen, device=tokens.device))
        h = wordEmbeds + positionEmbeds
        return self.dropout(h) if self.dropout else h

    def _head(self, input: torch.Tensor) -> torch.Tensor:
        return self.ffout(self.norm(x))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        h = self._embed(input)
        for block in self.blocks:
            h = block(h)
        h = self._head(h)
        return h  # return the logits

