import abc
from typing import Optional, Tuple, List

import torch

#################################
#        Time Embeddings        #
#################################
# Shared home for every embedding that turns a scalar (time, position, ...)
# into the parameters/tensors a conditioned network consumes - such as
# time embeddings for diffusion/flow matching/CNFs, or positional embeddings
# (RoPE, etc.) for vision transformers and LLMs.
class timeEmbedding(torch.nn.Module, abc.ABC):
    """
    Abstract base class for time embeddings. This class contains the
    logic for converting a scalar time input into the appropriate
    parameters/tensors to pass into a scalar conditioned network

    The logic of how these parameters are passed on to the network
    is encoded in the combine function.
    """
    @abc.abstractmethod
    def combine(self, input: torch.Tensor, tEmbed: torch.Tensor, layer: torch.nn.Module, i: int) -> torch.Tensor:
        """
        :param input: the input tensor
        :param tEmbed: the time embedding tensor
        :param layer: the layer to apply
        :param i: index of the time embeddings to apply.
                  generally corresponds to the layer
        :return:
        """
        pass

    @staticmethod
    def _expandToMatch(t: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        t: (leadDim, k) - a per-example (leadDim=B) or shared (leadDim=1) tensor.
            Pads trailing singleton dims and expands so it broadcasts against a
            spatial x of shape (B, k, *spatial); a no-op for flat x (B, k).
        """
        if target.dim() > 2:
            t = t.view(*t.shape, *([1] * (target.dim() - 2))).expand(-1, -1, *target.shape[2:])
        return t


class identityTimeEmbedding(timeEmbedding):
    def __init__(self):
        super().__init__()

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return t.reshape(-1, 1)   # (B, dim)

    def combine(self, input: torch.Tensor, tEmbed: torch.Tensor, layer: torch.nn.Module, i: int) -> torch.Tensor:
        if i == 0:
            # only the first layer takes the time as an input
            tEmbed = self._expandToMatch(tEmbed, input)

            # feature axis for flat inputs (dim=2),
            # channel axis for spatial input (dim > 2)
            dim = 1
            return layer(torch.cat([input, tEmbed], dim=dim))
        else:
            return layer(input)


class fourierTimeEmbedding(timeEmbedding):
    def __init__(self, nDims: int):
        super().__init__()
        assert nDims % 2 == 0
        self.nDims = nDims
        self.nFreqs = nDims // 2
        frequencies = torch.pow(10000.0, -2 * torch.arange(self.nFreqs) / self.nDims)
        self.register_buffer('frequencies', frequencies)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(-1, 1)  # (B, 1) or (1, 1) for a scalar/shared t
        angles = t * self.frequencies  # (B, dim//2,)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)   # (B, dim)

    def combine(self, input: torch.Tensor, tEmbed, layer: torch.nn.Module, i: int) -> torch.Tensor:
        if i == 0:
            # only the first layer takes the time as an input
            tEmbed = self._expandToMatch(tEmbed, input)

            # feature axis for flat inputs (dim=2),
            # channel axis for spatial input (dim > 2)
            dim = 1
            return layer(torch.cat([input, tEmbed], dim=dim))
        else:
            return layer(input)


class filmTimeEmbedding(timeEmbedding):
    """
    Film applies a scaling and translation to each layer of
    the network. Therefore, each t is converted into two lists
    of parameters with dimensions corresponding to the hidden
    dimensions of each layer.
    """
    def __init__(self, nDims: int, dims: List[int],
                 hiddenDims: Optional[List[int]] = None,
                 activation: Optional[torch.nn.Module] = None):
        # dims: the output width of every FiLM-able layer, in order -
        #       i.e. exactly network.filmDims() for whichever network
        #       this pairs. One (gamma, beta) pair gets produced per entry
        super().__init__()
        assert nDims % 2 == 0
        self.nDims = nDims
        self.nFreqs = nDims // 2
        self.dims = dims

        frequencies = torch.pow(10000.0, -2 * torch.arange(self.nFreqs) / self.nDims)
        self.register_buffer('frequencies', frequencies)

        self.activation = activation if activation is not None else torch.nn.SiLU()

        if hiddenDims is None:
            self.net = torch.nn.ModuleList()
            self.out = torch.nn.Linear(self.nDims, 2 * sum(self.dims))
        else:
            dims = [self.nDims] + hiddenDims
            self.net = torch.nn.ModuleList([torch.nn.Linear(d_in, d_out)
                                            for d_in, d_out in zip(dims[:-1], dims[1:])])
            self.out = torch.nn.Linear(hiddenDims[-1], 2 * sum(self.dims))

    def forward(self, t: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        t = t.reshape(-1, 1)  # (B, 1) or (1, 1) for a scalar/shared t
        angles = t * self.frequencies  # (B, dim//2)
        h = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, dim)
        for layer in self.net:
            h = self.activation(layer(h))  # (leadingDim, 2 * sum(dims))
        params = self.out(h)  # no activation on final step
        chunks = params.split([2 * d for d in self.dims], dim=-1)
        gammas = [c[..., :d] for c, d in zip(chunks, self.dims)]
        betas = [c[..., d:] for c, d in zip(chunks, self.dims)]
        return list(zip(gammas, betas))  # one (gamma_i, beta_i) pair per layer, indexable by i

    def combine(self, input: torch.Tensor, tEmbed, layer: torch.nn.Module, i: int):
        gamma, beta = tEmbed[i]  # each (leadingDim, d_i)
        out = layer(input)
        gamma = self._expandToMatch(gamma, out)
        beta = self._expandToMatch(beta, out)
        return gamma * out + beta


class adaGnTimeEmbedding(filmTimeEmbedding):
    def __init__(self, nDims: int, dims: List[int],
                 hiddenDims: Optional[List[int]] = None,
                 activation: Optional[torch.nn.Module] = None):
        super(adaGnTimeEmbedding, self).__init__(nDims, dims,
                                                 hiddenDims, activation)

    def combine(self, input: torch.Tensor, tEmbed, layer: torch.nn.Module, i: int):
        gamma, beta = tEmbed[i]  # each (leadingDim, d_i)
        out = layer(input)
        gamma = self._expandToMatch(gamma, out)
        beta = self._expandToMatch(beta, out)
        return (1 + gamma) * out + beta


class positionEmbedding(torch.nn.Module, abc.ABC):
    """
    Abstract base class for time embeddings. This class contains the
    logic for converting a scalar time input into the appropriate
    parameters/tensors to pass into a scalar conditioned network

    The logic of how these parameters are passed on to the network
    is encoded in the combine function.
    """
    @abc.abstractmethod
    def combine(self, input: torch.Tensor, tEmbed: torch.Tensor, layer: torch.nn.Module, i: int) -> torch.Tensor:
        """
        :param input: the input tensor
        :param tEmbed: the time embedding tensor
        :param layer: the layer to apply
        :param i: index of the time embeddings to apply.
                  generally corresponds to the layer
        :return:
        """
        pass

    @staticmethod
    def _expandToMatch(t: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        t: (leadDim, k) - a per-example (leadDim=B) or shared (leadDim=1) tensor.
            Pads trailing singleton dims and expands so it broadcasts against a
            spatial x of shape (B, k, *spatial); a no-op for flat x (B, k).
        """
        if target.dim() > 2:
            t = t.view(*t.shape, *([1] * (target.dim() - 2))).expand(-1, -1, *target.shape[2:])
        return t


class transformerPositionEmbedding(positionEmbedding):
    def __init__(self, nDims: int, nLength: int):
        super().__init__()
        self.embed = torch.nn.Embedding(nLength, nDims)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.embed(t).reshape(-1, 1)  # (B, 1) or (1, 1) for a scalar/shared t

    def combine(self, input: torch.Tensor, tEmbed, layer: torch.nn.Module, i: int) -> torch.Tensor:
        if i == 0:
            # only the first layer takes the time as an input
            tEmbed = self._expandToMatch(tEmbed, input)
            return layer(torch.cat([input, tEmbed], dim=dim))
        else:
            return layer(input)


#################################
#   Networks and Time Fields    #
#################################
# The base classes defining how a network and a time embedding combine -
# specific architectures (MLP/CNN/UNet/...) live alongside whatever module
# uses them, but the contract itself belongs here with the embeddings.
class scalarConditionedNetwork(torch.nn.Module, abc.ABC):
    """
    Consumes a state tensor z (B x ...) together with an already-computed,
    batch-aligned time embedding tEmbed and produces an output of the same
    shape as z. Owns all architecture-specific knowledge — MLP vs conv,
    how many layers/blocks — while the *embedding* owns how tEmbed combines
    with each layer (concatenation, FiLM, ...), since that logic  depends on
    the embedding, not the network.
    """
    @abc.abstractmethod
    def filmDims(self) -> List[int]:
        """
        Output width of every FiLM-able layer, in order - what a paired
        filmTimeEmbedding needs to produce one (gamma, beta) pair per entry.
        """
        pass

    @abc.abstractmethod
    def forward(self, input: torch.Tensor, tEmbed: torch.Tensor, embedding: timeEmbedding) -> torch.Tensor:
        pass

    def supportsEmbedding(self, embedding: timeEmbedding) -> bool:
        # accept al time embeddings by default
        return True


class timeConditionedField(torch.nn.Module):
    """
    Pairs a time embedding with a scalarConditionedNetwork that consumes z and
    the embedded time together. Owns exactly the time-handling logic that's
    independent of the network's architecture — looking up (or passing
    through) the time embedding, and broadcasting a single shared t (as used
    by a continuousNormFlow's ODE solver, where every row of the batch is at
    the same integration time) across the batch as required. Everything about
    how z and the embedded time actually combine — concatenation, FiLM,
    convolutional broadcasting, etc. — is the injected network's
    responsibility, letting the same field machinery work with any network
    architecture.

    Used directly as the network that generates the regression target for
    flow matching and score matching. continuousNormFlow needs stochastic
    trace estimation on top of this (Hutchinson's estimator) to compute a
    log-det-Jacobian during ODE integration - see cnfDynamics in
    svi/normflow.py, a thin subclass adding exactly that, since it's
    CNF-specific machinery rather than a time-embedding concern.
    """
    def __init__(self, network: scalarConditionedNetwork, embedding=None):
        super(timeConditionedField, self).__init__()
        self.network = network
        self.timeEmbedding = embedding if embedding else identityTimeEmbedding()
        assert self.network.supportsEmbedding(self.timeEmbedding), \
            f"{type(self.network)} does not support embedding {self.timeEmbedding}"

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tEmbed = self.timeEmbedding(t)
        if isinstance(tEmbed, torch.Tensor) and tEmbed.shape[0] == 1:
            # For CFM and diffusion, t will now be of dimension B x ...
            # For CNFs, t is constant across the batch and is of shape 1x1.
            # This needs to be broadcast across the batch so expand if
            # necessary! (FiLM embeddings are unbatched per-layer vectors
            # that already broadcast correctly against z without this.)
            tEmbed = tEmbed.expand(z.shape[0], -1)

        return self.network(z, tEmbed, self.timeEmbedding)
