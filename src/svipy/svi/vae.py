import math
from typing import Tuple

import torch

from svipy.model import baseTorchModel
from svipy.svi.normflow import normFlowPrior, normFlowPosterior

class vaeEncoder:
    def __init__(self, nn: torch.nn.Module) -> None:
        self.__module = nn

    def __getattr__(self, item):
        return getattr(self.__module, item)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.__module(x)

    @property
    def module(self):
        return self.__module

    @staticmethod
    def sampleLatent(mu: torch.Tensor, logVar: torch.Tensor) -> torch.Tensor:
        """
        :param mu:
        :param logVar:
        :return:
        """
        samples = torch.normal(torch.zeros(mu.shape), torch.ones(mu.shape)).to(mu.device)
        return mu + torch.exp(logVar / 2.) * samples

    @staticmethod
    def klLoss(mu: torch.Tensor, logVar: torch.Tensor) -> torch.Tensor:
        """
        :param mu:
        :param logVar:
        :return:
        """
        prob = (torch.square(mu) + torch.exp(logVar) - logVar - 1.) / 2.
        return torch.mean(torch.sum(prob.flatten(start_dim=1), dim=1))

    @staticmethod
    def logLikelihood(z, mu, logVar):
        """
        log q(z|x) at a specific z, diagonal Gaussian. Left unreduced over
        the batch (shape (B,)) so it can be combined with a vae.posterior's
        log-likelihood before a single final mean.
        """
        prob = torch.square(z - mu) * torch.exp(-logVar) + logVar + math.log(2 * math.pi)
        return -0.5 * torch.sum(prob.flatten(start_dim=1), dim=1)

    @staticmethod
    def priorLogLikelihood(z):
        """
        likelihood of a standard normal distribution. Used to update the
        ELBO when there is no prior but there is a vae.posterior
        """
        prob = torch.square(z) + math.log(2 * math.pi)
        return -0.5 * torch.sum(prob.flatten(start_dim=1), dim=1)

class vaeDecoder:
    def __init__(self, nn: torch.nn.Module) -> None:
        self.__module = nn

    def __getattr__(self, item):
        return getattr(self.__module, item)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.__module(x)

    @property
    def module(self):
        return self.__module

    @staticmethod
    def reconstructionLoss(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """
        :param x:
        :param recon:
        :return:
        """
        return torch.nn.functional.mse_loss(x, recon, reduction='mean')


#################################
#               VAE             #
#################################
class variationalAutoencoder(baseTorchModel):
    """
    Variational Autoencoder implementation. Defaults to \beta=1
    but can also act as a beta VAE
    """
    def __init__(self, encoder: vaeEncoder, decoder: vaeDecoder, beta: float = 1.0,
                 prior: normFlowPrior | None = None, posterior: normFlowPosterior | None = None,
                 kineticEnergyWeight: float = 0.0, **kwargs):
        # initialization
        super(variationalAutoencoder, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.register_module('encoder_module', self.encoder.module)
        self.register_module('decoder_module', self.decoder.module)

        self.prior = prior
        if prior is None:
            pass
        else:
            self.register_module('prior_module', self.prior.flow)

        self.posterior = posterior
        if posterior is None:
            pass
        else:
            self.register_module('posterior_module', self.posterior.flow)

        # beta = 1.0 for the original [Kingma,Welling 2013] version but can
        # be adjusted for beta-VAEs.
        # beta > 1 allows for disentangling of generative factors [Higgins 2017]
        self.beta = beta

        # Kinetic energy regularization (Finlay et al. 2020) for any prior or
        # posterior flow that tracks one (currently continuousNormFlow) - see
        # kineticEnergyReg(). 0.0 disables it, matching every other flow type
        # which has no such attribute at all.
        self.kineticEnergyWeight = kineticEnergyWeight

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zParams = self.encoder(x)
        mean, logVar = torch.split(zParams, split_size_or_sections=zParams.shape[1] // 2, dim=1)
        return mean, logVar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zMean, zLogVar = self.encode(inputs)  # get the mean and variance
        z0 = self.encoder.sampleLatent(zMean, zLogVar)

        if self.posterior:
            zk, fldj = self.posterior_module(z0)
        else:
            zk = z0
            fldj = torch.zeros((z0.shape[0],), device=self.device)

        recon = self.decoder(zk)
        return recon, zMean, zLogVar, z0, zk, fldj

    def deterministicRecon(self, inputs: torch.Tensor) -> torch.Tensor:
        z0, _ = self.encode(inputs)  # get the mean and variance

        if self.posterior:
            zk, _ = self.posterior_module(z0)
        else:
            zk = z0

        return self.decoder(zk)

    def kineticEnergyReg(self) -> torch.Tensor:
        """
        Mean kinetic energy (Finlay et al. 2020) accumulated by the prior
        and/or posterior flow's *last* forward call, summed over whichever
        of the two actually track it (e.g. continuousNormFlow) - 0 for any
        flow that doesn't (IAF/MAF/realNVP), so this is always safe to call.
        """
        reg = torch.zeros((), device=self.device)
        for wrapper in (self.prior, self.posterior):
            energy = getattr(getattr(wrapper, 'flow', None), 'kineticEnergy', None)
            if energy is not None:
                reg = reg + energy.mean()
        return reg

    def computeLoss(self, data) -> dict:
        X = data.to(self.device)
        recon, zMean, zLogVar, z0, zk, fldj = self.forward(X)

        reconLoss = self.decoder.reconstructionLoss(X, recon)
        if self.prior is None and self.posterior is None:
            klLoss = self.encoder.klLoss(zMean, zLogVar)  # closed form formula
        else:
            klLoss = self.encoder.logLikelihood(z0, zMean, zLogVar) - fldj
            if self.prior is not None:
                klLoss = klLoss - self.prior.logLikelihood(zk)  # if prior exists
            else:
                klLoss = klLoss - self.encoder.priorLogLikelihood(zk)
            klLoss = torch.mean(klLoss)

        kineticReg = self.kineticEnergyReg()
        totalLoss = reconLoss + self.beta * klLoss + self.kineticEnergyWeight * kineticReg

        return {"totalLoss": totalLoss, "reconLoss": reconLoss, "klLoss": klLoss,
                "fldj": torch.mean(-fldj), "kineticReg": kineticReg}


#################################
#              VQ-VAE           #
#################################
class vaeVectorQuantizer(torch.nn.Module):
    def __init__(self, nEmbeddings, dEmbeddings, **kwargs):
        super(vaeVectorQuantizer, self).__init__(**kwargs)
        self.dEmbedding = dEmbeddings
        self.nEmbeddings = nEmbeddings

        # Initialize the embeddings which we will quantize.
        embeddings = torch.FloatTensor(self.dEmbedding, self.nEmbeddings).uniform_(-3 ** 0.5, 3 ** 0.5)
        self.register_parameter('embeddings', torch.nn.Parameter(embeddings))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: B x D x ... tensor - the codebook is applied independently
        at every position along the trailing dims (e.g. each spatial location
        of a B x D x H x W feature map gets its own nearest codebook entry).
        :return: tensor of the same shape as x, with each D-vector replaced
        by its nearest codebook entry.
        """
        # move the embedding dim to the end and flatten everything else
        # (batch + any spatial dims) into one dim, so every position is
        # quantized independently against the same shared codebook
        inputShape = x.shape
        flattened = torch.movedim(x, 1, -1).reshape(-1, self.dEmbedding)

        # Quantization.
        codeIndices = self.codeIndices(flattened)
        encodings = torch.nn.functional.one_hot(codeIndices, self.nEmbeddings).type(self.embeddings.dtype)
        quantized = encodings @ torch.transpose(self.embeddings, 0, 1)

        # restore the original B x D x ... layout
        quantized = quantized.reshape(inputShape[0], *inputShape[2:], self.dEmbedding)
        quantized = torch.movedim(quantized, -1, 1)

        return quantized

    def codeIndices(self, y: torch.Tensor) -> torch.Tensor:
        # Calculate L2-norm between inputs and codes
        distances = -2 * y @ self.embeddings
        distances += torch.sum(y * y, dim=1, keepdim=True)
        distances += torch.sum(self.embeddings * self.embeddings, dim=0, keepdim=True)

        # Derive the indices for minimum distances.
        return torch.argmin(distances, dim=1)


class vqVariationalAutoencoder(baseTorchModel):
    def __init__(self, encoder: vaeEncoder, decoder: vaeDecoder,
                 nDims: int, nEmbeddings: int,
                 beta: float = 0.25, data_var: float = 1.0, **kwargs):
        # initialization
        super(vqVariationalAutoencoder, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.register_module('encoder_module', self.encoder.module)
        self.register_module('decoder_module', self.decoder.module)

        # hidden states
        self.nDims = nDims
        self.nEmbeddings = nEmbeddings

        # parameters
        self.data_var = data_var
        self.beta = beta  # This parameter is best kept between [0.1, 2.0] as per the paper.

        self.vq = vaeVectorQuantizer(nEmbeddings, nDims)

    def encode(self, x):
        return self.vq(self.encoder(x))

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.encode(x)

    def reconstruct(self, x):
        return self.decoder(self.encode(x))

    def computeLoss(self, data) -> dict:
        X = data.to(self.device)
        z_e = self.encoder(X)
        z_q = self.vq(z_e)

        # Calculate vector quantization losses
        codeLoss = torch.mean(torch.mean(torch.pow(torch.flatten(z_q - z_e.detach(), 1), 2), dim=-1))  # codebook loss
        commLoss = torch.mean(torch.mean(torch.pow(torch.flatten(z_q.detach() - z_e, 1), 2), dim=-1))  # commitment loss

        # Straight-through estimator
        z_q = z_e + (z_q - z_e).detach()

        # reconstruction
        recon = self.decode(z_q)

        # reconstruction loss
        reconLoss = self.decoder.reconstructionLoss(X, recon)  # torch.mean(torch.mean(torch.flatten(X - recon, 1) ** 2, dim=-1))

        # total loss
        vqLoss = codeLoss + self.beta * commLoss
        totalLoss = reconLoss / self.data_var + vqLoss

        return {"totalLoss": totalLoss, "reconLoss": reconLoss,
                "codeLoss": codeLoss, "commLoss": commLoss, "vqLoss": vqLoss}


#################################
#             AVAE              #
#################################
class autoencodingVariationalAutoencoder(baseTorchModel):
    """
    Autoencoding Variational Autoencoder
    https://arxiv.org/abs/2012.03715
    """
    def __init__(self, encoder: vaeEncoder, decoder: vaeDecoder, rho: float = 0.99, **kwargs):
        # initialization
        super(autoencodingVariationalAutoencoder, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.register_module('encoder_module', self.encoder.module)
        self.register_module('decoder_module', self.decoder.module)

        assert (rho <= 1.0)
        self.rho = rho
        self.rhoSqr = rho * rho

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zParams = self.encoder(x)
        mean, logVar = torch.split(zParams, split_size_or_sections=zParams.shape[1] // 2, dim=1)
        return mean, logVar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zMean, zLogVar = self.encode(inputs)  # get the mean and variance
        z = torch.normal(torch.zeros(zMean.shape), torch.ones(zMean.shape)).to(self.device)  # sample normal RV
        recon = self.decoder(zMean + torch.exp(zLogVar / 2.) * z)  # Reparameterization trick!
        return recon, zMean, zLogVar

    def computeLoss(self, data) -> dict:
        X = data.to(self.device)

        # auxiliary variables
        recon, zMean, zLogVar = self.forward(X)
        auxX = recon.detach()
        auxZMean, auxZlogVar = self.encode(auxX)

        reconLoss = self.decoder.reconstructionLoss(X, recon)  # reconstruction loss
        klLoss = self.encoder.klLoss(zMean, zLogVar)  # kl loss

        # conditional loss which makes a VAE into an AVAE!
        condLoss = torch.square(auxZMean - self.rho * zMean) / (1 - self.rhoSqr)
        condLoss += (torch.exp(auxZlogVar) + self.rhoSqr * torch.exp(zLogVar)) / (1 - self.rhoSqr)
        condLoss += math.log(1 - self.rhoSqr)  # constant - should not impact optimization
        condLoss = torch.mean(torch.mean(condLoss - auxZlogVar - 1., dim=1)) / 2.0

        totalLoss = reconLoss + klLoss + condLoss  # total loss

        return {"totalLoss": totalLoss, "reconLoss": reconLoss, "klLoss": klLoss, "condLoss": condLoss}


if __name__ == "__main__":
    m = vaeVectorQuantizer(nEmbeddings=10, dEmbeddings=100)
    input = torch.randn(20, 25, 2, 2)
    output = m(input)

