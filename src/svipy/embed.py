import abc
from typing import Optional, Tuple, List

import torch

#################################
#   Shared sinusoidal features  #
#################################
# Fourier time embeddings, sinusoidal position embeddings and (later) RoPE
# all use the same geometric frequency ladder base^(-2i/nDims), i = 0..nDims/2-1.
# These are plain functions rather than a shared base class: the classes
# that use them have different contracts (combine vs additive vs rotation),
# so they share maths, not an interface.
def sinusoidalFrequencies(nDims: int, base: float = 10000.0) -> torch.Tensor:
    """
    :param nDims: embedding width, must be even
    :param base: longest wavelength scale (10000 in Vaswani et al.)
    :return: (nDims // 2,) frequencies base^(-2i/nDims)
    """
    assert nDims % 2 == 0, f"nDims must be even, got {nDims}"
    return torch.pow(base, -2 * torch.arange(nDims // 2) / nDims)


def sinusoidalFeatures(t: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
    """
    :param t: scalar or (N,) values (times or positions); flattened to (N, 1)
    :param frequencies: (nDims // 2,) from sinusoidalFrequencies
    :return: (N, nDims) features [sin(x * f), cos(x * f)]
    """
    angles = t.reshape(-1, 1) * frequencies
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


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
    def combine(self, input: torch.Tensor, tEmbed: torch.Tensor,
                layer: torch.nn.Module, i: int, featureDim: int = 1) -> torch.Tensor:
        """
        :param input: the input tensor
        :param tEmbed: the time embedding tensor
        :param layer: the layer to apply
        :param i: index of the time embeddings to apply.
                  generally corresponds to the layer
        :param featureDim: the feature/channel axis of input (and of layer's
                  output). 1 for channels-first data - (B, k) or (B, C, H, W)
                  as used by MLPs/CNNs/UNets; -1 for channels-last sequences
                  (B, L, E) as used by transformers
        :return:
        """
        pass

    @abc.abstractmethod
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        pass

    @staticmethod
    def _expandToMatch(t: torch.Tensor, target: torch.Tensor, featureDim: int = 1) -> torch.Tensor:
        """
        t: (leadDim, k) - a per-example (leadDim=B) or shared (leadDim=1) tensor.
            Moves k onto target's featureDim and expands every other non-batch
            axis to target's size, so the result can be concatenated with or
            broadcast against target along featureDim:
              featureDim=1:  (B, k) -> (B, k, *spatial)   for (B, C, *spatial)
              featureDim=-1: (B, k) -> (B, L, k)          for (B, L, E)
            A no-op for flat targets (B, k).
        """
        if target.dim() == 2:
            return t

        featureDim = featureDim % target.dim()
        assert featureDim != 0, "featureDim cannot be the batch axis"

        # shape to view t - [B/1,...,k,...] where k is on featureDim
        shape = [1] * target.dim()
        shape[0], shape[featureDim] = t.shape

        # shape to convert to - keep t's shape on batch and featureDim
        sizes = list(target.shape)
        sizes[0], sizes[featureDim] = -1, -1

        return t.view(shape).expand(sizes)  # reshape and return


class nullTimeEmbedding(timeEmbedding):
    def __init__(self):
        super(nullTimeEmbedding, self).__init__()

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return t.reshape(-1, 1)   # (B, dim)

    def combine(self, input: torch.Tensor, tEmbed: torch.Tensor,
                layer: torch.nn.Module, i: int, featureDim: int = 1) -> torch.Tensor:
        # ignore embedding - apply layer and return
        return layer(input)


class concatTimeEmbedding(timeEmbedding, abc.ABC):
    """
    Time enters only at the first layer, concatenated to the input along the
    feature axis - so that layer must be built tEmbed-width wider (timeDim).
    Subclasses only decide what the embedded time looks like (forward).
    Not usable with fixed-width residual networks such as transformers.
    """
    def combine(self, input: torch.Tensor, tEmbed: torch.Tensor,
                layer: torch.nn.Module, i: int, featureDim: int = 1) -> torch.Tensor:
        if i == 0:
            # only the first layer takes the time as an input
            tEmbed = self._expandToMatch(tEmbed, input, featureDim)
            return layer(torch.cat([input, tEmbed], dim=featureDim))
        else:
            return layer(input)


class identityTimeEmbedding(concatTimeEmbedding):
    def __init__(self):
        super(identityTimeEmbedding, self).__init__()

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return t.reshape(-1, 1)   # (B, dim)


class fourierTimeEmbedding(concatTimeEmbedding):
    def __init__(self, nDims: int, base: float=10000.0, timeScale: float=1.):
        # timeScale: multiplies t, see filmTimeEmbedding
        super().__init__()
        self.nDims = nDims
        self.register_buffer('frequencies', timeScale * sinusoidalFrequencies(nDims, base))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # (B,) or scalar/shared t -> (B, nDims) or (1, nDims)
        return sinusoidalFeatures(t, self.frequencies)


class filmTimeEmbedding(timeEmbedding):
    """
    Film applies a scaling and translation to each layer of
    the network. Therefore, each t is converted into two lists
    of parameters with dimensions corresponding to the hidden
    dimensions of each layer.
    """
    def __init__(self, nDims: int, dims: List[int],
                 hiddenDims: Optional[List[int]] = None,
                 activation: Optional[torch.nn.Module] = None,
                 zeroInit: bool = False, timeScale: float = 1.):
        # dims: the output width of every FiLM-able layer, in order -
        #       i.e. exactly network.filmDims() for whichever network
        #       this pairs. One (gamma, beta) pair gets produced per entry
        # zeroInit: zero the output layer so every gamma and beta starts at 0.
        #       Meant for adaGnTimeEmbedding, where (1 + gamma) * out + beta
        #       is then the identity at init (DiT's adaLN-Zero) and each
        #       modulated layer starts out as its unconditioned counterpart.
        #       With plain FiLM it would zero every modulated layer instead
        # timeScale: multiplies t. The frequencies are meant for positions that
        #       run into the thousands, so on t in [0, 1] most features barely
        #       move; 1000 matches the integer steps of DDPM. It is part of the
        #       frequencies buffer, so a checkpoint carries the scale it was
        #       trained with
        super().__init__()
        self.nDims = nDims
        self.dims = dims
        self.register_buffer('frequencies', timeScale * sinusoidalFrequencies(nDims))

        self.activation = activation if activation is not None else torch.nn.SiLU()

        if hiddenDims is None:
            self.net = torch.nn.ModuleList()
            self.out = torch.nn.Linear(self.nDims, 2 * sum(self.dims))
        else:
            dims = [self.nDims] + hiddenDims
            self.net = torch.nn.ModuleList([torch.nn.Linear(d_in, d_out)
                                            for d_in, d_out in zip(dims[:-1], dims[1:])])
            self.out = torch.nn.Linear(hiddenDims[-1], 2 * sum(self.dims))

        if zeroInit:
            torch.nn.init.zeros_(self.out.weight)
            torch.nn.init.zeros_(self.out.bias)

    def forward(self, t: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        h = sinusoidalFeatures(t, self.frequencies)  # (B, nDims) or (1, nDims)
        for layer in self.net:
            h = self.activation(layer(h))  # (leadingDim, 2 * sum(dims))
        params = self.out(h)  # no activation on final step
        chunks = params.split([2 * d for d in self.dims], dim=-1)
        gammas = [c[..., :d] for c, d in zip(chunks, self.dims)]
        betas = [c[..., d:] for c, d in zip(chunks, self.dims)]
        return list(zip(gammas, betas))  # one (gamma_i, beta_i) pair per layer, indexable by i

    def combine(self, input: torch.Tensor, tEmbed: torch.Tensor,
                layer: torch.nn.Module, i: int, featureDim: int = 1) -> torch.Tensor:
        gamma, beta = tEmbed[i]  # each (leadingDim, d_i)
        out = layer(input)
        gamma = self._expandToMatch(gamma, out, featureDim)
        beta = self._expandToMatch(beta, out, featureDim)
        return self._modulate(out, gamma, beta)

    @staticmethod
    def _modulate(out: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return gamma * out + beta


class adaNormTimeEmbedding(filmTimeEmbedding):
    """
    FiLM parameterised around the identity: (1 + gamma) * out + beta. Pair
    with zeroInit=True so every modulated layer starts unconditioned. Applies
    to any normalisation without its own affine (GroupNorm in the UNet,
    LayerNorm in the diffusion transformer - adaLN).
    """
    def __init__(self, nDims: int, dims: List[int],
                 hiddenDims: Optional[List[int]] = None,
                 activation: Optional[torch.nn.Module] = None,
                 zeroInit: bool = True, timeScale: float = 1.):
        super(adaNormTimeEmbedding, self).__init__(nDims, dims, hiddenDims, activation, zeroInit, timeScale)

    @staticmethod
    def _modulate(out: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return (1 + gamma) * out + beta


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


#################################
#      Position Embedding       #
#################################
class positionEmbedding(torch.nn.Module, abc.ABC):
    """
    Abstract base class for position embeddings.
    """
    def __init__(self, nDims: int):
        super(positionEmbedding, self).__init__()
        self.nDims = nDims

    @abc.abstractmethod
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        pass

    def maxLen(self) -> int | None:
        return None


class nullPositionEmbedding(positionEmbedding):
    def __init__(self, nDims: int):
        super(nullPositionEmbedding, self).__init__(nDims)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=positions.device)


class learnablePositionEmbedding(positionEmbedding):
    def __init__(self, nDims: int, length: int):
        super(learnablePositionEmbedding, self).__init__(nDims)
        self.embedding = torch.nn.Embedding(length, nDims)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        assert torch.max(positions) < self.embedding.num_embeddings
        return self.embedding(positions)

    def maxLen(self) -> int:
        return self.embedding.num_embeddings


class sinusoidalPositionEmbedding(positionEmbedding):
    def __init__(self, nDims: int, base: float = 10000.):
        super().__init__(nDims)
        self.register_buffer('frequencies', sinusoidalFrequencies(nDims, base))

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        assert positions.dim() == 1
        return sinusoidalFeatures(positions, self.frequencies)   # (L, nDims)


class rotaryPositionEmbedding(torch.nn.Module):
    """
    Rotary position embedding (RoPE). Since it is relative spatial
    embedding this is not derived from timeEmbedding or positionEmbedding.
    object needs to be passed as an argument to the ctor of a transformer

    For ease of implementation, index i is paired with i + d / 2 for
    applying the rotations. Pairing consecutive indices would be mathematically
    equivalent but the code be a bit messier.
    """
    def __init__(self, nDims: int, maxLen: int, base: float = 10000.):
        super(rotaryPositionEmbedding, self).__init__()

        assert nDims % 2 == 0
        self.nDims = nDims
        self.maxLen = maxLen
        angles = torch.arange(maxLen)[:, None] * sinusoidalFrequencies(nDims, base)

        # persistent = False => not checkpointed as they are fully determined
        self.register_buffer('sin', angles.sin(), persistent=False)
        self.register_buffer('cos', angles.cos(), persistent=False)

    def forward(self, input: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        :param input: shape (B, H, L, dHead)
        :param positions: shape (L,)
        :return:
        """
        cos, sin = self.cos[positions].to(input.dtype), self.sin[positions].to(input.dtype)
        x1, x2 = input.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
