from typing import Optional

import torch

from svipy.model import baseTorchModel, baseLossTracker
from svipy.llm.transformer import transformerBlock, baseTransformer
from svipy.embed import (positionEmbedding, learnablePositionEmbedding, rotaryPositionEmbedding)

GPT2_SMALL_124M_CONFIG = {"vocabSize": 50257,     # Vocabulary size
                          "contextLen": 256,  # 1024,  # Context length
                          "embedDim": 768,        # Embedding dimension
                          "nHeads": 12,           # Number of attention heads
                          "nLayers": 12,          # Number of layers
                          "dropout": 0.1,         # Dropout rate
                          "bias": False           # Query-Key-Value bias
                          }

GPT2_MEDIUM_355M_CONFIG = {"vocabSize": 50257,     # Vocabulary size
                           "contextLen": 1024,  # Context length
                           "embedDim": 1024,       # Embedding dimension
                           "nHeads": 16,           # Number of attention heads
                           "nLayers": 24,          # Number of layers
                           "dropout": 0.1,         # Dropout rate
                           "bias": False           # Query-Key-Value bias
                           }

GPT2_LARGE_774M_CONFIG = {"vocabSize": 50257,     # Vocabulary size
                          "contextLen": 1024,  # Context length
                          "embedDim": 1280,       # Embedding dimension
                          "nHeads": 20,           # Number of attention heads
                          "nLayers": 36,          # Number of layers
                          "dropout": 0.1,         # Dropout rate
                          "bias": False           # Query-Key-Value bias
                          }

GPT2_XLARGE_1558M_CONFIG = {"vocabSize": 50257,     # Vocabulary size
                            "contextLen": 1024,  # Context length
                            "embedDim": 1600,       # Embedding dimension
                            "nHeads": 25,           # Number of attention heads
                            "nLayers":48,          # Number of layers
                            "dropout": 0.1,         # Dropout rate
                            "bias": False           # Query-Key-Value bias
                            }


class generativePretrainedTransformer(baseTransformer):
    def __init__(self, vocabSize: int, embedDim: int, contextLen: int,
                 nHeads: int, nLayers: int, dropout: float = 0., bias=False,
                 positionEmbed: Optional[positionEmbedding] = None,
                 rope: Optional[rotaryPositionEmbedding] = None):
        super(generativePretrainedTransformer, self).__init__(vocabSize, vocabSize, embedDim, contextLen,
                                                              nHeads, nLayers, dropout, bias, isCausal=True,
                                                              expansionRatio=4, blockClass=transformerBlock,
                                                              positionEmbed=positionEmbed, rope=rope)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        h = self._embed(input)
        for block in self.blocks:
            h = block(h)
        h = self._head(h)
        return h  # return the logits


class gptLargeLanguageModel(baseTorchModel):
    def __init__(self, network: generativePretrainedTransformer):
        super(gptLargeLanguageModel, self).__init__()
        self.gpt = network

        self.totalLossTracker = baseLossTracker(name="totalLoss")
        self.perplexLossTracker = baseLossTracker(name="perplexLoss")

    @property
    def contextLen(self):
        return self.gpt.contextLen

    @torch.no_grad()
    def generateText(self, tokens, nNewTokens, temperature=0.0, top_p=None, top_k=None, eos_id=None):
        # TODO: top_p and top_k sampling
        wasTraining = self.gpt.training

        try:
            self.gpt.eval()

            tokens = tokens.to(self.device)

            # tokens is (batch, nTokens) array of indices in the current context
            for _ in range(nNewTokens):
                # Crop current context if it exceeds the supported context size
                # E.g., if LLM supports only 5 tokens, and the context size is 10
                # then only the last 5 tokens are used as context
                conditioningTokens = tokens[:, -self.contextLen:]

                # Get the predictions
                logits = self.gpt(conditioningTokens)

                # Focus only on the last time step
                # (batch, nTokens, vocabSize) becomes (batch, vocabSize)
                logits = logits[:, -1, :]

                # Get the idx of the vocab entry with the highest logits value
                if temperature == 0:
                    nextToken = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)
                else:
                    nextToken = torch.distributions.Categorical(logits=logits / temperature).sample().unsqueeze(-1)

                # Append sampled index to the running sequence
                tokens = torch.cat((tokens, nextToken), dim=1)  # (batch, n_tokens + 1)
        finally:
            self.gpt.train(wasTraining)

        return tokens

    def computeLoss(self, data) -> dict:
        """
        Compute the losses for a single batch of data.
        :param data: a batch as produced by the DataLoader
        :return: dict of named scalar-tensor losses. Must include a
                 'totalLoss' key - the value backpropagated during
                 training and monitored for checkpointing / early stopping.
        """
        X, target = data
        X = X.to(self.device)
        targets = target.to(self.device)

        logits = self.gpt(X)

        totalLoss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        perplexLoss = torch.exp(totalLoss)

        return {"totalLoss": torch.mean(totalLoss),
                "perplexLoss": torch.mean(perplexLoss)}


if __name__ == "__main__":
    pass
