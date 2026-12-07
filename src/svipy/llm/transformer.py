from typing import Optional
import torch

from svipy.embed import rotaryPositionEmbedding
from svipy.recurrent.attention import multiHeadAttentionTorchSDP

class transformerBlock(torch.nn.Module):

    def __init__(self, embedDim: int, contextLength: int, nHeads: int,
                 dropout: float=0., bias: bool=False,
                 isCausal: bool=False, expansionRatio: int = 4,
                 rope: Optional[rotaryPositionEmbedding] = None):
        super(transformerBlock, self).__init__()
        self.mha = multiHeadAttentionTorchSDP(n_in=embedDim, n_out=embedDim, nHeads=nHeads,
                                              contextLen=contextLength, dropout=dropout,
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
