import pytest
import torch

from svipy.svi.diffusion import (ancestralGaussianSampler, conditionalDiffusionMatcher,
                                 cosineDDPMVarPreservingNoiseSchedule, eulerMaruyamaSampler,
                                 linearVarPreservingNoiseSchedule,
                                 trigonometricVarPreservingNoiseSchedule, varPreservingConditionalPath)

SCHEDULES = [trigonometricVarPreservingNoiseSchedule, cosineDDPMVarPreservingNoiseSchedule,
             linearVarPreservingNoiseSchedule]
TARGETS = ['score', 'noise', 'data']

MU, S0 = 2., 0.5  # data ~ N(MU, S0^2), so every optimal prediction is known in closed form


class optimalField(torch.nn.Module):
    """The exact minimiser of the regression for each target, on Gaussian data."""
    def __init__(self, schedule, target):
        super().__init__()
        self.schedule, self.target = schedule, target
        self.dummy = torch.nn.Parameter(torch.zeros(()))  # so models have a device

    def score(self, xt, t):
        t = t if t.dim() == 0 else t.view(-1, *([1] * (xt.dim() - 1)))
        a, b = self.schedule.alpha(t), self.schedule.sigma(t)
        return -(xt - a * MU) / (a * a * S0 * S0 + b * b), a, b

    def forward(self, xt, t):
        score, a, b = self.score(xt, t)
        return {'score': b * score, 'noise': -b * score, 'data': (xt + b * b * score) / a}[self.target]


class zeroField(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(()))

    def forward(self, xt, t):
        return torch.zeros_like(xt) + self.dummy


@pytest.mark.parametrize('schedule', SCHEDULES)
@pytest.mark.parametrize('target', TARGETS)
def testWeightIsExactElbo(schedule, target):
    schedule = schedule()
    t = torch.linspace(0.05, 0.95, 19, dtype=torch.float64, requires_grad=True)
    a, b = schedule.alpha(t), schedule.sigma(t)
    dataWeight = -torch.autograd.grad((a * a / (b * b)).sum(), t)[0]  # -dSNR/dt
    expected = dataWeight if target == 'data' else dataWeight * (b / a) ** 2
    assert torch.allclose(varPreservingConditionalPath(schedule, target).weight(t), expected)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('shared', [True, False])
def testScoreRecoversTrueScore(target, shared):
    schedule = cosineDDPMVarPreservingNoiseSchedule()
    field = optimalField(schedule, target)
    model = conditionalDiffusionMatcher(varPreservingConditionalPath(schedule, target), field)
    xt = torch.randn(4, 1, 3, 3, dtype=torch.float64)
    t = torch.tensor(0.3, dtype=torch.float64) if shared else torch.tensor([0.05, 0.3, 0.6, 0.9], dtype=torch.float64)
    assert torch.allclose(model.score(xt, t), field.score(xt, t)[0])


@pytest.mark.parametrize('target', TARGETS)
def testTargetsAndLossStayBounded(target):
    schedule = trigonometricVarPreservingNoiseSchedule()
    path = varPreservingConditionalPath(schedule, target)
    t = torch.tensor([1e-6, 1e-3, 0.5, 1 - 1e-3, 1 - 1e-6], dtype=torch.float64)
    ones = torch.ones(5, 4, dtype=torch.float64)
    assert path(ones, ones, t)[1].abs().max() <= 1.
    assert path.weight(t).max() > 1e3  # the exact ELBO does diverge

    # zero predictions on data and noise of order 1: the loss is at most about maxWeight per pixel
    torch.manual_seed(0)
    model = conditionalDiffusionMatcher(path, zeroField(), maxWeight=20.)
    assert model.computeLoss(torch.ones(4096, 16))['totalLoss'] < 20. * 16 * 1.1


def testScoreAndNoiseAreTheSameLoss():
    schedule = cosineDDPMVarPreservingNoiseSchedule()
    losses = []
    for target in ('score', 'noise'):
        model = conditionalDiffusionMatcher(varPreservingConditionalPath(schedule, target),
                                            optimalField(schedule, target))
        torch.manual_seed(0)
        losses.append(model.computeLoss(torch.randn(256, 4) * S0 + MU)['totalLoss'])
    assert torch.allclose(*losses)


def testMaxWeightOneIsUniform():
    path = varPreservingConditionalPath(trigonometricVarPreservingNoiseSchedule(), 'score')
    model = conditionalDiffusionMatcher(path, zeroField(), maxWeight=1.)
    torch.manual_seed(0)
    loss = model.computeLoss(torch.zeros(64, 8))['totalLoss']
    torch.manual_seed(0)
    assert torch.allclose(loss, torch.randn(64, 8).pow(2).sum(dim=1).mean())


@pytest.mark.parametrize('sampler', [ancestralGaussianSampler, eulerMaruyamaSampler])
@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('eta', [0., 1.])
def testSamplersRecoverData(sampler, target, eta):
    torch.manual_seed(0)
    schedule = cosineDDPMVarPreservingNoiseSchedule()
    x = sampler(varPreservingConditionalPath(schedule, target),
                optimalField(schedule, target)).interpolate(torch.randn(20000), 0., 1., eta, 500)
    assert abs(x.mean() - MU) < 0.03
    assert abs(x.std() - S0) < 0.03


@pytest.mark.parametrize('sampling', ['skewed', 'logSnr'])
@pytest.mark.parametrize('schedule', SCHEDULES)
def testSamplingKeepsTheLoss(sampling, schedule):
    # importance sampling t changes the variance of the loss, not its expectation
    path = varPreservingConditionalPath(schedule(), 'noise')
    model = conditionalDiffusionMatcher(path, zeroField(), sampling=sampling, maxWeight=1.)
    torch.manual_seed(0)
    loss = model.computeLoss(torch.zeros(400000, 8))['totalLoss']
    assert abs(loss / 8 - 1.) < 0.02  # E[noise^2] per pixel


def testUnknownSamplingRaises():
    path = varPreservingConditionalPath(trigonometricVarPreservingNoiseSchedule(), 'noise')
    with pytest.raises(AssertionError):
        conditionalDiffusionMatcher(path, zeroField(), sampling='logsnr')


@pytest.mark.parametrize('schedule', SCHEDULES)
@pytest.mark.parametrize('dtype, tol', [(torch.float64, 1e-9), (torch.float32, 1e-4)])
def testInverseLogSnr(schedule, dtype, tol):
    schedule = schedule()
    t = torch.linspace(1e-3, 1 - 1e-3, 999, dtype=dtype)
    assert (schedule.inverseLogSnr(schedule.logSnr(t)) - t).abs().max() < tol


@pytest.mark.parametrize('schedule', SCHEDULES)
def testDlogSnr(schedule):
    schedule = schedule()
    t = torch.linspace(0.01, 0.99, 99, dtype=torch.float64, requires_grad=True)
    assert torch.allclose(schedule.dlogSnr(t), torch.autograd.grad(schedule.logSnr(t).sum(), t)[0])


@pytest.mark.parametrize('schedule', SCHEDULES)
@pytest.mark.parametrize('target', ['score', 'noise'])
def testLogSnrSamplingCancelsTheElboWeight(schedule, target):
    path = varPreservingConditionalPath(schedule(), target)
    model = conditionalDiffusionMatcher(path, zeroField(), sampling='logSnr', maxWeight=None)
    torch.manual_seed(0)
    t, q = model._sampleTimes(10000)
    assert t.min() > 0.99e-3 and t.max() < 1 - 0.99e-3
    width = torch.full_like(t, model.logSnrMax - model.logSnrMin)
    assert torch.allclose(path.weight(t) / q, width, rtol=1e-3)


@pytest.mark.parametrize('schedule', SCHEDULES)
@pytest.mark.parametrize('target', TARGETS)
def testElboLossMatchesClosedForm(schedule, target):
    # Gaussian data has mmse S0^2 / (1 + S0^2 * SNR), so the integral over SNR is a log ratio
    schedule = schedule()
    model = conditionalDiffusionMatcher(varPreservingConditionalPath(schedule, target),
                                        optimalField(schedule, target).double(),
                                        sampling='logSnr', maxWeight=None)
    torch.manual_seed(0)
    loss = model.computeLoss(torch.randn(200000, 4, dtype=torch.float64) * S0 + MU)['totalLoss']
    snr0, snr1 = torch.tensor([model.logSnrMin, model.logSnrMax]).exp()
    assert torch.allclose(loss / 4, torch.log((1 + S0 ** 2 * snr1) / (1 + S0 ** 2 * snr0)).to(loss.dtype), rtol=0.02)


@pytest.mark.parametrize('t, s', [(0.9, 0.85), (0.5, 0.45), (0.1, 0.05), (0.02, 0.01)])
def testAncestralNoiseMatchesDdpmPosterior(t, s):
    schedule = cosineDDPMVarPreservingNoiseSchedule()
    sampler = ancestralGaussianSampler(varPreservingConditionalPath(schedule, 'noise'), zeroField())
    params = sampler._precalc(torch.tensor([t, s], dtype=torch.float64))
    torch.manual_seed(0)
    # identical inputs, so all the spread in the output is the noise added by the step
    noise = sampler._step(torch.zeros(200000, dtype=torch.float64), 0, params, 1.)

    (alphaT, alphaS), (sigmaT, sigmaS) = params[1], params[2]
    forwardVar = sigmaT ** 2 - (alphaT / alphaS) ** 2 * sigmaS ** 2  # var(x_t | x_s)
    assert torch.allclose(noise.std(), sigmaS / sigmaT * torch.sqrt(forwardVar), rtol=0.01)


@pytest.mark.parametrize('eta', [0.2, 0.5, 0.8, 1.])
def testEtaMeansTheSameInBothSamplers(eta):
    # over a small step both samplers should add the same noise, of std eta * g * sqrt(dt)
    path = varPreservingConditionalPath(cosineDDPMVarPreservingNoiseSchedule(), 'noise')
    times = torch.tensor([0.5, 0.499], dtype=torch.float64)
    stds = []
    for cls in (ancestralGaussianSampler, eulerMaruyamaSampler):
        sampler = cls(path, zeroField())
        torch.manual_seed(0)
        stds.append(sampler._step(torch.zeros(10000, dtype=torch.float64), 0, sampler._precalc(times), eta).std())
    assert torch.allclose(*stds, rtol=0.01)
