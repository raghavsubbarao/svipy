import abc
import math
from typing import Tuple, Optional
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

    def drift(self, t):
        """
        Drift for continuous time SDE
        dx(t) = f(t) x(t) dt + g(t) dW(t)
        f(t) = dalpha(t) / alpha(t)
        """
        # forward drift is drift(t) * x
        return self.dalpha(t) / self.alpha(t)

    def diffusion2(self, t):  # g(t)^2
        """
        Drift for continuous time SDE
        dx(t) = f(t) x(t) dt + g(t) dW(t)
        d sigma^2(t) / dt = 2 f(t) * sigma^2(t) + g(t)^2
        """
        a, b = self.alpha(t), self.sigma(t)
        return (2. * b / a) * (a * self.dsigma(t) - b * self.dalpha(t))

    def logSnr(self, t: torch.Tensor) -> torch.Tensor:
        return 2. * (torch.log(self.alpha(t)) - torch.log(self.sigma(t)))

    def dlogSnr(self, t: torch.Tensor) -> torch.Tensor:
        return 2. * (self.dalpha(t) / self.alpha(t) - self.dsigma(t) / self.sigma(t))

    def inverseLogSnr(self, logSnr: torch.Tensor) -> torch.Tensor:
        """
        The t at which logSnr(t) takes the given value. Only needed to sample
        times uniformly in log-SNR, so it is optional for a schedule.
        """
        raise NotImplementedError(f'{type(self).__name__} does not define inverseLogSnr')


class reversedNoiseSchedule(normalNoiseSchedule):
    """
    Reverses a given noise schedule and rewires all the pipes
    """
    def __init__(self, schedule: normalNoiseSchedule):
        super(reversedNoiseSchedule, self).__init__()
        self.schedule = schedule

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        return self.schedule.alpha(1. - t)

    def dalpha(self, t: torch.Tensor) -> torch.Tensor:
        return -self.schedule.dalpha(1. - t)

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.schedule.sigma(1. - t)

    def dsigma(self, t: torch.Tensor) -> torch.Tensor:
        return -self.schedule.dsigma(1. - t)


class conditionalPath(torch.nn.Module, abc.ABC):
    """
    A base class for sampling a path between noise and data given a time.
    Returns the necessary target (flow, score) based on the model.
    """
    def __init__(self, schedule: normalNoiseSchedule) -> None:
        super(conditionalPath, self).__init__()
        self.schedule = schedule

    @abc.abstractmethod
    def forward(self, xNoise, xData, t) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return (x_t, u_t): interpolated point and target (velocity/score/error/data).
        """
        pass

    def generate(self, xNoise: torch.Tensor, xData: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        :param xNoise: B x ... tensor where B=batch_size
        :param xData: B x ... tensor where B=batch_size
        :param t: B x ... tensor where B=batch_size
        :return: tensor of size (B,...) of samples xt
        """
        return self.forward(xNoise, xData, t)[0]

    def target(self, xNoise: torch.Tensor, xData: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        :param xNoise: B x ... tensor where B=batch_size
        :param xData: B x ... tensor where B=batch_size
        :param t: B x ... tensor where B=batch_size
        :return: tensor of size (B,...) of flow velocities for flow matching
        """
        return self.forward(xNoise, xData, t)[1]

    def weight(self, t: torch.Tensor) -> torch.Tensor:
        """
        Weight for loss minimization - uniform weight by default
        """
        return torch.ones_like(t)

    @staticmethod
    def _expand(t: torch.Tensor, x: torch.Tensor):
        """
        reshape t as required
        """
        assert t.dim() == 1 and t.shape[0] == x.shape[0]
        return t.view(t.shape[0], *([1] * (x.dim() - 1)))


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
        return (self.schedule.alpha(tx) * xData + self.schedule.sigma(tx) * xNoise,
                self.schedule.dalpha(tx) * xData + self.schedule.dsigma(tx) * xNoise)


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

    # this is generic but unsafe! assumes alpha \in (0, 1)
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

    def inverseLogSnr(self, logSnr):
        # sigma / alpha = tan(pi t / 2)
        return torch.atan(torch.exp(-logSnr / 2.)) * 2. / torch.pi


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

    def inverseLogSnr(self, logSnr):
        # cos(g) = cosB * alpha with alpha^2 = sigmoid(logSnr). atan2 rather than
        # acos, which loses precision near t=0 where cos(g) is almost 1
        cosG2 = self.cosB ** 2 * torch.sigmoid(logSnr)
        sinG2 = math.sin(self.b) ** 2 + self.cosB ** 2 * torch.sigmoid(-logSnr)
        return (torch.atan2(torch.sqrt(sinG2), torch.sqrt(cosG2)) - self.b) / self.a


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

    def inverseLogSnr(self, logSnr):
        # -log alpha^2 = betaMin * t + (betaMax - betaMin) * t^2 / 2 = softplus(-logSnr),
        # solved for the positive root in the form that does not cancel near t=0
        c = torch.nn.functional.softplus(-logSnr)
        return 2. * c / (self.betaMin + torch.sqrt(
            self.betaMin ** 2 + 2. * (self.betaMax - self.betaMin) * c
        ))


class varPreservingConditionalPath(conditionalPath):
    def __init__(self, schedule: normalNoiseSchedule, target='score'):
        super(varPreservingConditionalPath, self).__init__(schedule)
        assert target in ['velocity', 'score', 'noise', 'data']
        self.target = target

    def forward(self, xNoise: torch.Tensor, xData: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        :param xNoise: noise (for diffusion/score matching) - B x ... where B=batch_size
        :param xData: data (for diffusion/score matching) - B x ... where B=batch_size
        :param t:t=0 is clean data, t=1 is noise - the standard diffusion
                 convention, matching alpha/dalpha/sigma/dsigma and the papers
                 they're taken from. This is the OPPOSITE of linearConditionalPath
                 (and of conditionalFlowMatcher/continuousNormFlow, which assume
                 t=0 is noise, t=1 is data) - use reversedNoiseSchedule when using this
                 for flow matching.
        :return: tensor of size (B,...) xt and targets
        """
        tx = self._expand(t, xNoise)
        a, b = self.schedule.alpha(tx), self.schedule.sigma(tx)
        xt = a * xData + b * xNoise
        if self.target == 'velocity':
            target = self.schedule.dalpha(tx) * xData + self.schedule.dsigma(tx) * xNoise
        elif self.target == 'score':
            # regress on score * sigma as score diverges at t=0
            target = -xNoise
        elif self.target == 'noise':
            target = xNoise
        elif self.target == 'data':
            target = xData
        else:
            raise Exception(f'Unknown target type: {self.target}')

        return xt, target

    def weight(self, t: torch.Tensor) -> torch.Tensor:
        # get the ELBO weight depending on the target
        if self.target == 'velocity':
            return torch.ones_like(t)
        else:
            a, b = self.schedule.alpha(t), self.schedule.sigma(t)
            dr = 2. * (a * self.schedule.dsigma(t) - b * self.schedule.dalpha(t))
            if self.target == 'data':
                return dr * a / torch.pow(b, 3).clamp(min=1e-12)  # sigma^3 is already 4e-9 at t=1e-3
            elif self.target in ('noise', 'score'):
                return dr / (a * b).clamp(min=1e-8)
            else:
                raise Exception(f'Unknown target type: {self.target}')

    def toScore(self, target: torch.Tensor, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tx = t if t.dim() == 0 else self._expand(t, xt)
        if self.target == 'score':
            return target / self.schedule.sigma(tx)
        elif self.target == 'noise':
            return -target / self.schedule.sigma(tx)
        elif self.target == 'data':
            a, b = self.schedule.alpha(tx), self.schedule.sigma(tx)
            return (a * target - xt) / (b * b).clamp(min=1e-8)
        else:
            raise Exception(f'Unknown target type: {self.target}')


class conditionalDiffusionMatcher(baseTorchModel):
    """
    maxWeight decides WHICH objective is trained: None is the exact ELBO weight,
    a number caps it (1. is a uniform weight for the score and noise targets).
    sampling only decides how t is drawn. The loss is divided by the density
    q(t), so its expectation does not depend on it, only its variance:
        'uniform' - t ~ U(0, 1)
        'skewed'  - more samples near t=1
        'logSnr'  - uniform in log-SNR over [tEps, 1 - tEps]. For score and noise
                    q(t) is proportional to the ELBO weight, so weight / q is constant.
    To train the ELBO itself use sampling='logSnr', maxWeight=None with a score or
    noise target. The loss is then twice the diffusion term of the negative ELBO in
    nats, over [tEps, 1 - tEps] and without the prior and reconstruction terms.
    """
    def __init__(self, pathGenerator: conditionalPath,
                 scoreField: timeConditionedField,
                 sampling='uniform', maxWeight: Optional[float] = 20.,
                 tEps: float = 1e-3):
        super(conditionalDiffusionMatcher, self).__init__()
        assert sampling in ['uniform', 'skewed', 'logSnr'], f'Unknown sampling: {sampling}'
        self.pathGenerator = pathGenerator
        self.scoreField = scoreField
        self.sampling = sampling
        self.maxWeight = maxWeight

        if sampling == 'logSnr':
            # log-SNR is infinite at t=0 and t=1, so stop tEps short of both
            ends = pathGenerator.schedule.logSnr(
                torch.tensor([1. - tEps, tEps], dtype=torch.float64)
            )
            self.logSnrMin, self.logSnrMax = ends.tolist()

    def _sampleTimes(self, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        :return: n times t and the density q(t) they were drawn from
        """
        u = torch.rand(n, device=self.device)
        if self.sampling == 'uniform':
            return u, torch.ones_like(u)
        elif self.sampling == 'skewed':
            t = 1 - (1 - u) * (1 - u)  # skews samples toward 1; q(t) = 1 / (2 sqrt(1 - t))
            return t, 1. / (2 * torch.sqrt(1 - t) + 1e-4)  # avoid div-by-zero right at t=1
        else:
            schedule, width = (self.pathGenerator.schedule, self.logSnrMax - self.logSnrMin)
            t = schedule.inverseLogSnr(self.logSnrMin + width * u)
            return t, schedule.dlogSnr(t).abs() / width

    def computeLoss(self, data) -> dict:
        Xd = data.to(self.device)
        Xn = torch.randn_like(Xd, device=self.device)
        t, qt = self._sampleTimes(Xd.shape[0])
        Xt, Ut = self.pathGenerator(Xn, Xd, t)
        Vt = self.scoreField(Xt, t)
        weight = self.pathGenerator.weight(t)
        if self.maxWeight is not None:
            weight = weight.clamp(max=self.maxWeight)

        perExample = torch.sum(torch.square(Vt - Ut).flatten(start_dim=1), dim=1)
        totalLoss = torch.mean(weight * perExample / qt)

        return {"totalLoss": totalLoss}

    def score(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.pathGenerator.toScore(self.scoreField(xt, t), xt, t)


class diffusionSampler(torch.nn.Module, abc.ABC):
    def __init__(self, path: varPreservingConditionalPath,
                 scoreField: timeConditionedField, tEps: float=1e-3):
        super(diffusionSampler, self).__init__()
        assert path.target in ['score', 'noise', 'data'], f"diffusion requires score, noise or data, not {path.target}"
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

    def _toScore(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.path.toScore(self.field(xt, t), xt, t)

    @abc.abstractmethod
    def _step(self, xt: torch.Tensor, i: int, params: Tuple[torch.Tensor], eta: float) -> torch.Tensor:
        pass

    @abc.abstractmethod
    def _precalc(self, times: torch.Tensor):
        """Vectorized per-step tensors this subclass's _step needs, each shaped like `times`."""
        pass

    @torch.no_grad()
    def interpolate(self, xt: torch.Tensor, s: float, t: float,
                    eta: float, nSteps: int) -> torch.Tensor:
        s = max(s, self.tEps)
        t = min(t, 1. - self.tEps)
        assert (s < t), f"s={s}, t={t} left no room between them after clamping to tEps={self.tEps}"

        wasTraining = self.field.training
        try:
            self.field.eval()
            times = torch.linspace(t, s, nSteps + 1, device=xt.device, dtype=xt.dtype)
            params = self._precalc(times)

            xs = xt
            for i in range(nSteps):
                xs = self._step(xs, i, params, eta)
        finally:
            self.field.train(wasTraining)

        return xs

    def forward(self, xt: torch.Tensor, s: float, t: float, lamda: float, nSteps: int) -> torch.Tensor:
        return self.interpolate(xt, s, t, lamda, nSteps)


class ancestralGaussianSampler(diffusionSampler):
    def __init__(self, path: varPreservingConditionalPath,
                 scoreField: timeConditionedField, tEps: float=1e-3):
        super(ancestralGaussianSampler, self).__init__(path, scoreField, tEps)

    def _precalc(self, times):
        return times, self.path.schedule.alpha(times), self.path.schedule.sigma(times)

    def _step(self, xt: torch.Tensor, i: int, params: Tuple[torch.Tensor], eta: float) -> torch.Tensor:
        times, alphas, sigmas = params
        alpha_s, alpha_t = alphas[i + 1], alphas[i]
        sigma_s, sigma_t = sigmas[i + 1], sigmas[i]
        rho_t, rho_s = torch.pow(alpha_t / sigma_t, 2), torch.pow(alpha_s / sigma_s, 2)

        score = self._toScore(xt, times[i])
        pred = (alpha_s / alpha_t) * (xt + sigma_t * sigma_t * score)
        pred = pred - torch.sqrt(1 - eta + eta * rho_t / rho_s) * sigma_s * sigma_t * score

        return pred + torch.sqrt(eta * (1 - rho_t / rho_s)) * sigma_s * torch.randn_like(xt, device=xt.device)


class eulerMaruyamaSampler(diffusionSampler):
    def __init__(self, path: varPreservingConditionalPath,
                 scoreField: timeConditionedField, tEps: float=1e-3):
        super(eulerMaruyamaSampler, self).__init__(path, scoreField, tEps)

    def _precalc(self, times):
        return times, self.path.schedule.drift(times), self.path.schedule.diffusion2(times)

    def _step(self, xt: torch.Tensor, i: int, params: Tuple[torch.Tensor], eta: float) -> torch.Tensor:
        times, drifts, diffusions = params
        f_t, g2_t = drifts[i], diffusions[i]
        dt = times[i] - times[i + 1]

        score = self._toScore(xt, times[i])
        pred = xt - (f_t * xt - (1 + eta * eta) * g2_t * score / 2.) * dt
        return pred + eta * torch.sqrt(g2_t * dt) * torch.randn_like(xt, device=xt.device)


if __name__ == "__main__":
    from svipy.svi.normflow import scalarConditionedNetworkUNet, adaNormTimeEmbedding, scalarConditionedNetworkUNetResidual
    # tcn = scalarConditionedNetworkUNet(3, [32, 64, 128, 256], t_dim=0,
    #                                    addResidual=True, addAttention=True)
    tcn = scalarConditionedNetworkUNetResidual(3, [32, 32, 64, 128, 256])
    embed = adaNormTimeEmbedding(32, tcn.filmDims(), [128])
    tcf = timeConditionedField(tcn, embed)

    ns = cosineDDPMVarPreservingNoiseSchedule()
    p = varPreservingConditionalPath(schedule=ns, target='score')

    model_diff_ddpm = conditionalDiffusionMatcher(p, tcf)

    B = 32
    input = torch.rand((B, 3, 64, 64))
    model_diff_ddpm.computeLoss(input)
