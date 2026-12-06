import abc
import math
from typing import Tuple  # Optional, Iterable, Union, overload, Tuple, List
# import numpy as np
import torch

from svipy.model import baseTorchModel
from svipy.embed import timeConditionedField

#################################
#     Abstract base classes     #
#################################
class noiseSchedule(abc.ABC):
    """
    Base cass for a noise schedule that works across flow matching,
    diffusion and discrete diffusion. alpha is ALWAYS assumed to be
    the weight applied to the data!
    For flow matching, alpha(0)=0
    For score matching, alpha(0) = 1.
    """
    def __init__(self):
        pass

    @abc.abstractmethod
    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        pass

    @abc.abstractmethod
    def dalpha(self, t: torch.Tensor) -> torch.Tensor:
        pass


class normalNoiseSchedule(noiseSchedule, abc.ABC):
    """
    Normal noise schedule for continuous time diffusion. Still abstract but
    defines a sigma which is ALWAYS assumed to be the scale of the noise.
    """
    def __init__(self):
        super(normalNoiseSchedule, self).__init__()

    @abc.abstractmethod
    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        pass

    @abc.abstractmethod
    def dsigma(self, t: torch.Tensor) -> torch.Tensor:
        pass


class conditionalPath(torch.nn.Module, abc.ABC):
    """
    A base class for sampling a path between noise and data given a time.
    Returns the necessary target (flow, score) based on the model.
    """
    def __init__(self, schedule: normalNoiseSchedule):
        super(conditionalPath, self).__init__()
        self.schedule = schedule
        self.reverseSign = 1.

    @abc.abstractmethod
    def forward(self, xNoise, xData, t) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (x_t, u_t): interpolated point and target (velocity/score)."""
        pass

    def generate(self, xNoise: torch.Tensor, xData: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        :param xNoise: B x ... tensor where B=batch_size
        :param xData:
        :param t:
        :return: tensor of size (B,...) of samples xt
        """
        return self.forward(xNoise, xData, t)[0]

    def target(self, xn: torch.Tensor, xd: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        :param xn: B x ... tensor where B=batch_size
        :param xd:
        :param t:`
        :return: tensor of size (B,...) of flow velocities for flow matching
        """
        return self.forward(xn, xd, t)[1]

    @staticmethod
    def _expand(t, x):
        assert t.dim() == 1 and t.shape[0] == x.shape[0]
        return t.view(t.shape[0], *([1] * (x.dim() - 1)))

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        return self.schedule.alpha(t)

    def dalpha(self, t: torch.Tensor) -> torch.Tensor:
        return self.schedule.dalpha(t)

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.schedule.sigma(t)

    def dsigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.schedule.dsigma(t)


class reversedConditionalPath(conditionalPath):
    """
    Presents a wrapped conditionalPath under the opposite time convention
    - t=0 becomes t=1 and vice versa - without touching the wrapped path's
    own formulas. Used to adapt paths written in the standard diffusion
    convention (t=0 data, t=1 noise - e.g. varPreservingConditionalPath and
    its subclasses) to the flow matching convention and
    continuousNormFlow.generate()/interpolate() assume (t=0 noise, t=1 data),
    while leaving the wrapped path available in its native form for diffusion
    -specific use (noise schedules, SNR weighting, etc.)that wants the
    original convention.
    """
    def __init__(self, path: conditionalPath):
        super(reversedConditionalPath, self).__init__(path.schedule)
        self.path = path

    def forward(self, xNoise: torch.Tensor, xData: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # t is unexpanded of dimension (B,) here - the wrapped path does its own _expand
        xt, ut = self.path(xNoise, xData, 1. - t)
        return xt, -ut

    def dalpha(self, t: torch.Tensor) -> torch.Tensor:
        return -self.schedule.dalpha(t)

    def dsigma(self, t: torch.Tensor) -> torch.Tensor:
        return -self.schedule.dsigma(t)

#################################
#         Flow Matching         #
#################################
class optimalTransportNoiseSchedule(normalNoiseSchedule, abc.ABC):
    """
    Optimal transport noise schedules for flow matching.
    Given alpha, sigma(t) = 1 - alpha(t)
    Furthermore, since these are specific to flow matching
    t=0 corresponds to noise => alpha(0)=0, sigma(0)=1
    """
    def __init__(self):
        super(optimalTransportNoiseSchedule, self).__init__()

    # this is generic but unsafe! assumes alpha \in (0, 1)
    def sigma(self, t):
        return 1. - self.alpha(t)

    def dsigma(self, t):
        return -self.dalpha(t)


class linearOTNoiseSchedule(optimalTransportNoiseSchedule):
    """
    Linear optimal transport noise schedules
    alpha:[0, 1] -> (0, 1)  alpha(t)=t
    Sigma is redefined to reach a minimum of sigma_min at t=1
    """
    def __init__(self, sigmaMin=1.0e-4):
        super(linearOTNoiseSchedule, self).__init__()
        self.sigmaMin = sigmaMin

    def alpha(self, t):
        return t

    def dalpha(self, t):
        return torch.ones_like(t)

    def sigma(self, t):
        return 1 - (1 - self.sigmaMin) * t

    def dsigma(self, t):
        return -(1 - self.sigmaMin) * torch.ones_like(t)


class optimalTransportConditionalPath(conditionalPath):
    def __init__(self, schedule: optimalTransportNoiseSchedule):
        super(optimalTransportConditionalPath, self).__init__(schedule)

    def forward(self, xNoise: torch.Tensor, xData: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        :param xNoise: B x ... tensor where B=batch_size
        :param xData:
        :param t:
        :return: tensor of size (B,...) xt and velocities
        """
        tx = self._expand(t, xNoise)
        return (self.alpha(tx) * xData + self.sigma(tx) * xNoise,
                self.dalpha(tx) * xData + self.dsigma(tx) * xNoise)


class conditionalFlowMatcher(baseTorchModel):
    def __init__(self, pathGenerator: conditionalPath, velocityField: timeConditionedField):
        super(conditionalFlowMatcher, self).__init__()
        self.pathGenerator = pathGenerator
        self.velocityField = velocityField

    def computeLoss(self, data) -> dict:
        xData = data.to(self.device)
        xNoise = torch.randn_like(xData, device=self.device)  # generate the noise
        t = torch.rand(xData.shape[0], device=self.device)  # sample the times

        Xt, Ut = self.pathGenerator(xNoise, xData, t)
        Vt = self.velocityField(Xt, t)

        totalLoss = torch.mean(torch.sum(torch.square(Vt - Ut).flatten(start_dim=1), dim=1))
        return {"totalLoss": totalLoss}


#################################
#           Diffusion           #
#################################
class varPreservingNoiseSchedule(normalNoiseSchedule, abc.ABC):
    """
    VAR preserving noise schedules - mainly for score matching.
    Given alpha, alpha(t)^2 + sigma(t)^2 = 1
    Furthermore, since these follow the score matching convention
    t=0, corresponds to data => alpha(0)=1, sigma(0)=0
    """
    def __init__(self):
        super(varPreservingNoiseSchedule, self).__init__()

    def sigma(self, t):
        return torch.sqrt(1. - self.alpha(t) * self.alpha(t))

    def dsigma(self, t):
        return -self.alpha(t) * self.dalpha(t) / self.sigma(t)


class trigonometricVarPreservingNoiseSchedule(varPreservingNoiseSchedule):
    def __init__(self):
        super(trigonometricVarPreservingNoiseSchedule, self).__init__()

    def alpha(self, t):
        return torch.cos(t * torch.pi / 2.)

    def dalpha(self, t):
        return -torch.sin(t * torch.pi / 2.) * torch.pi / 2.

    # overwrite for efficiency
    def sigma(self, t):
        return torch.sin(t * torch.pi / 2.)

    def dsigma(self, t):
        return torch.cos(t * torch.pi / 2.) * torch.pi / 2.


class cosineDDPMVarPreservingNoiseSchedule(varPreservingNoiseSchedule):
    def __init__(self, s=0.008):
        super(cosineDDPMVarPreservingNoiseSchedule, self).__init__()
        self.s = s
        self.a = 1. / (1 + self.s) * torch.pi / 2
        self.b = self.s * self.a
        self.cosB = math.cos(self.b)

    def _g(self, t):
        return self.a * t + self.b

    def alpha(self, t):
        return torch.cos(self._g(t)) / self.cosB

    def dalpha(self, t):
        return -torch.sin(self._g(t)) * self.a / self.cosB


class linearVarPreservingNoiseSchedule(varPreservingNoiseSchedule):
    def __init__(self, betaMin=0.1, betaMax=20.0):
        super(linearVarPreservingNoiseSchedule, self).__init__()
        self.betaMin = betaMin
        self.betaMax = betaMax

    def beta(self, t):
        return self.betaMin + (self.betaMax - self.betaMin) * t

    def alpha(self, t):
        return torch.exp(-self.betaMin * t / 2.0 - (self.betaMax - self.betaMin) * t * t / 4.0)

    def dalpha(self, t):
        return - self.beta(t) * self.alpha(t) / 2.0


class varPreservingConditionalPath(conditionalPath):
    def __init__(self, schedule: varPreservingNoiseSchedule, target='score'):
        super(varPreservingConditionalPath, self).__init__(schedule)

        assert target in ['velocity', 'score']
        self.target = target
        self.reverseSign = -1.0 if target == 'velocity' else 1.0

    def forward(self, xNoise: torch.Tensor, xData: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        :param xNoise: noise (for diffusion/score matching) - B x ... where B=batch_size
        :param xData: data (for diffusion/score matching) - B x ... where B=batch_size
        :param t:t=0 is clean data, t=1 is noise - the standard diffusion
                 convention, matching alpha/dalpha/sigma/dsigma and the papers
                 they're taken from. This is the OPPOSITE of linearConditionalPath
                 (and of conditionalFlowMatcher/continuousNormFlow, which assume
                 t=0 is noise, t=1 is data) - wrap with reversedConditionalPath to
                 present this path for flow matching
        :return: tensor of size (B,...) xt and scores
        """
        tx = self._expand(t, xNoise)
        xt = self.alpha(tx) * xData + self.sigma(tx) * xNoise
        if self.target == 'velocity':
            target = self.dalpha(tx) * xData + self.dsigma(tx) * xNoise
        elif self.target == 'score':
            # the score is given by -xn/sigma(t), but we return -xn as
            # the regression target. this is to avoid the loss driven by
            # regions where sigma(t)->0. therefore we match the noise
            # directly and then return the score only at inference time
            target = -xNoise
        else:
            raise Exception(f'Unknown target type: {self.target}')

        return xt, target


class conditionalScoreMatcher(baseTorchModel):
    def __init__(self, pathGenerator: conditionalPath,
                 scoreField: timeConditionedField,
                 sampling='uniform', reweight=True):
        super(conditionalScoreMatcher, self).__init__()
        self.pathGenerator = pathGenerator
        self.scoreField = scoreField
        self.sampling = sampling
        self.reweight = reweight

    def computeLoss(self, data) -> dict:
        Xd = data.to(self.device)
        Xn = torch.randn_like(Xd, device=self.device)

        if self.sampling == 'uniform':
            t = torch.rand(Xd.shape[0], device=self.device)
            qt = torch.ones_like(t)
        else:
            # oversample near t=1 via a Beta-like skew; q(t) is this density
            t = torch.rand(Xd.shape[0], device=self.device)
            t = 1 - (1 - t) * (1 - t)  # skews samples toward 1; q(t) = 2(1-t)
            qt = 2 * (1 - t) + 1e-4  # avoid div-by-zero right at t=1

        Xt, Ut = self.pathGenerator(Xn, Xd, t)
        Vt = self.scoreField(Xt, t)

        if self.reweight:
            assert isinstance(self.pathGenerator.schedule, varPreservingNoiseSchedule), \
                "SNR reweighting does not work for non-VAR preserving schedules"
            alpha = self.pathGenerator.alpha(t)
            sigma = self.pathGenerator.sigma(t)
            snr = torch.pow(alpha, 2) / torch.pow(sigma, 2).clamp(min=1e-8)
            gamma = 5.0  # Hang et al.'s recommended default
            weight = torch.clamp(snr, max=gamma) / snr.clamp(min=1e-8)
        else:
            weight = torch.ones_like(t)

        perExample = torch.sum(torch.square(Vt - Ut).flatten(start_dim=1), dim=1)
        totalLoss = torch.mean(weight * perExample / qt)

        return {"totalLoss": totalLoss}


class diffusionSampler(torch.nn.Module):
    def __init__(self, path: varPreservingConditionalPath,
                 scoreField: timeConditionedField, tEps: float=1e-3):
        super(diffusionSampler, self).__init__()
        self.field = scoreField
        self.path = path

        # _step divides by alpha_t (and, inside g, by sigma_t) - which are
        # identically 0 at the t=1/t=0 endpoints by construction (pure noise
        # has alpha=0, clean data has sigma=0), not just numerically close
        # to it, so x_t genuinely carries no information to invert over here.
        # Clamp the endpoints actually visited away from 0/1 by tEps so e.g.
        # the natural-looking forward(x1, 0., 1., ...) call - which mirrors
        # continuousNormFlow.generate()'s own 0.,1. convention - doesn't
        # silently blow up on its very first step. Same role minSigma plays
        # for linearConditionalPath's analogous boundary degeneracy.
        self.tEps = tEps

    def _step(self, xt: torch.Tensor,
              alpha_s: torch.Tensor, alpha_t: torch.Tensor,
              sigma_s: torch.Tensor, sigma_t: torch.Tensor,
              t: torch.Tensor, lamda: float) -> torch.Tensor:

        g = (sigma_s / sigma_t) * torch.sqrt(torch.clamp(1 - alpha_t * alpha_t / (alpha_s * alpha_s), min=0.))
        c = torch.sqrt(torch.clamp(sigma_s * sigma_s - lamda * lamda * g * g, min=0.))
        eta = self.field(xt, t)

        return (alpha_s / alpha_t) * (xt + sigma_t * eta) - c * eta + lamda * g * torch.randn_like(xt, device=xt.device)

    @torch.no_grad()
    def interpolate(self, xt: torch.Tensor, s: float, t: float,
                    lamda: float, nSteps: int) -> torch.Tensor:
        s = max(s, self.tEps)
        t = min(t, 1. - self.tEps)
        assert (s < t), f"s={s}, t={t} left no room between them after clamping to tEps={self.tEps}"

        wasTraining = self.field.training
        try:
            self.field.eval()

            # alpha/sigma depend only on the time steps which are known
            # upfront so we compute them in a single vectorized call
            times = torch.linspace(t, s, nSteps + 1, device=xt.device, dtype=xt.dtype)
            alphas = self.path.alpha(times)
            sigmas = self.path.sigma(times)

            xs = xt
            for i in range(nSteps):
                xs = self._step(xs, alphas[i + 1], alphas[i], sigmas[i + 1], sigmas[i], times[i], lamda)
        finally:
            self.field.train(wasTraining)

        return xs

    def forward(self, xt: torch.Tensor, s: float, t: float, lamda: float, nSteps: int) -> torch.Tensor:
        return self.interpolate(xt, s, t, lamda, nSteps)


if __name__ == "__main__":
    from svipy.svi.normflow import scalarConditionedNetworkUNet, adaGnTimeEmbedding, scalarConditionedNetworkUNetResidual
    # tcn = scalarConditionedNetworkUNet(3, [32, 64, 128, 256], t_dim=0,
    #                                    addResidual=True, addAttention=True)
    tcn = scalarConditionedNetworkUNetResidual(3, [32, 32, 64, 128, 256])
    embed = adaGnTimeEmbedding(32, tcn.filmDims(), [128])
    tcf = timeConditionedField(tcn, embed)

    ns = cosineDDPMVarPreservingNoiseSchedule()
    p = varPreservingConditionalPath(schedule=ns, target='score')

    model_diff_ddpm = conditionalScoreMatcher(p, tcf)

    B = 32
    input = torch.rand((B, 3, 64, 64))
    model_diff_ddpm.computeLoss(input)
