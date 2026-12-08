from typing import Optional

import torch
from torch.utils.data import DataLoader

from svipy.model import baseTorchModel, baseLossTracker
from svipy.llm.transformer import transformerBlock, baseTransformer
from svipy.llm.sampling import filterLogits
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
        """
        Autoregressive generation.
        :param tokens: (B, nTokens) prompt token ids
        :param nNewTokens: number of tokens to append
        :param temperature: 0 => greedy (argmax); otherwise sample from
                 softmax(logits / temperature), restricted by top_p / top_k
        :param top_p: nucleus sampling - keep the smallest set of tokens with
                 total probability >= top_p. Takes precedence over top_k
        :param top_k: keep only the top_k most likely tokens (used when top_p is None)
        :param eos_id: not implemented yet
        :return: (B, nTokens + nNewTokens) token ids
        """
        if eos_id is not None:
            raise NotImplementedError("eos_id stopping is not implemented")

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

                if temperature == 0:
                    # greedy: the filters never remove the argmax, so they are irrelevant here
                    nextToken = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)
                else:
                    # temperature first, then top_p / top_k on the tempered distribution
                    logits = filterLogits(logits / temperature, topP=top_p, topK=top_k)
                    nextToken = torch.distributions.Categorical(logits=logits).sample().unsqueeze(-1)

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
    import os
    import urllib.request

    # 1. Download the dataset if it doesn't exist locally
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    file_path = "../../../data/tiny_shakespeare.txt"

    if not os.path.exists(file_path):
        urllib.request.urlretrieve(url, file_path)

    # 2. Read the text
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Total characters: {len(text)}")

    cudaavailable = torch.cuda.is_available()
    mpsavailable = torch.backends.mps.is_available()
    curr_device = torch.cuda.current_device()

    device = torch.device("cuda" if cudaavailable else "mps" if mpsavailable else "cpu")
    device_count = torch.cuda.device_count()
    device_name = torch.cuda.get_device_name(0)

    print(f'Cuda available: {cudaavailable}')
    print(f'Current device: {curr_device}')
    print(f'Device: {device}')
    print(f'Device count: {device_count}')
    print(f'Device name: {device_name}')

    class llmDataset(torch.utils.data.Dataset):

        def __init__(self, txt, maxLength, stride=1):
            self.text = txt
            self.chars = sorted(list(set(text)))
            self.vocabSize = len(self.chars)
            self.embedDim = len(self.chars)
            self.stoi = {ch: i for i, ch in enumerate(self.chars)}
            self.itos = {i: ch for i, ch in enumerate(self.chars)}

            # Tokenize the entire text
            self.tokenIds = torch.tensor([self.stoi[c] for c in txt], dtype=torch.long)

            # Sliding window to chunk text into overlapping sequences of maxLength
            chunks = [(torch.tensor(self.tokenIds[i:i + maxLength]),  # input
                       torch.tensor(self.tokenIds[i + 1: i + maxLength + 1]))  # target
                      for i in range(0, len(self.tokenIds) - maxLength, stride)]

            self.__inputIds, self.__targetIds = zip(*chunks)

        @property
        def inputIds(self):
            return self.__inputIds

        @property
        def targetIds(self):
            return self.__targetIds

        def __len__(self):
            return len(self.inputIds)

        def __getitem__(self, idx):
            return self.inputIds[idx], self.targetIds[idx]


    llmds = llmDataset(text, 64, 10)

    network = generativePretrainedTransformer(vocabSize=llmds.vocabSize, embedDim=256, contextLen=64, nHeads=4,
                                              nLayers=6, dropout=0.1, bias=True)

    llm = gptLargeLanguageModel(network).to(device)
    dl = DataLoader(llmds, batch_size=32, shuffle=True)
    llm.gpt(next(iter(dl))[0].to(device))

    prompt = "Let us kill him and we'll have corn at our own price."
    tokens = torch.tensor([llmds.stoi[c] for c in prompt], dtype=torch.long)
    tokens = llm.generateText(tokens.view(1, -1).to(device), 20, 0.1).cpu().numpy()[0]
    print(''.join([llmds.itos[i] for i in tokens]))