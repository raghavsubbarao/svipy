import torch
from svipy.recurrent.attention import multiHeadAttentionTorchSDP
from svipy.embed import timeEmbedding

class transformerBlock(torch.nn.Module):

    def __init__(self, embedDim, contextLength, nHeads,
                 dropout: float=0., bias: bool=False, isCausal: bool=False):
        super(transformerBlock, self).__init__()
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


class filmTransformerBlock(torch.nn.Module):

    def __init__(self, embedDim, contextLength, nHeads,
                 dropout: float=0., bias: bool=False, isCausal: bool=False):
        super(filmTransformerBlock, self).__init__()
        self.mha = multiHeadAttentionTorchSDP(n_in=embedDim, n_out=embedDim,
                                              nHeads=nHeads, contextLength=contextLength,
                                              dropout=dropout, bias=bias, isCausal=isCausal)

        # feed forward
        self.mlp = torch.nn.Sequential(torch.nn.Linear(embedDim, 4 * embedDim),
                                       torch.nn.GELU(),
                                       torch.nn.Linear(4 * embedDim, embedDim))

        # layer norms are now pure normalization by mean and average
        # scale and short handled by FiLM/Ada
        self.norm1 = torch.nn.LayerNorm(embedDim, elementwise_affine=False)
        self.norm2 = torch.nn.LayerNorm(embedDim, elementwise_affine=False)
        self.dropout = None
        if dropout > 0.:
            self.dropout = torch.nn.Dropout(dropout)

    def forward(self, input: torch.Tensor, tEmbed: torch.Tensor, embedding: timeEmbedding, i: int):
        shortcut = input  # skip connection
        y = embedding.combine(input, tEmbed, self.norm1, i)  # b x nTokens x embedDim
        y = self.mha(y)  # attention: b x nTokens x embedDim
        if self.dropout:
            y = self.dropout(y)  # dropout: b x nTokens x embedDim
        y = y + shortcut     # Add the skip connection

        shortcut = y  # skip connection
        y = embedding.combine(y, tEmbed, self.norm2, i + 1)  # b x nTokens x embedDim
        y = self.mlp(y)  # feed-forward: b x nTokens x embedDim
        if self.dropout:
            y = self.dropout(y)  # dropout: b x nTokens x embedDim
        y = y + shortcut     # Add the skip connection

        return y