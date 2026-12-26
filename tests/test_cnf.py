import pytest
import torch

from svipy.embed import identityTimeEmbedding, timeConditionedField
from svipy.svi.normflow import continuousNormFlow, scalarConditionedNetworkMLP

D = 3


@pytest.fixture
def field():
    torch.manual_seed(0)
    net = scalarConditionedNetworkMLP([D, 16, 16], timeDim=1, activation=torch.nn.Tanh())
    return timeConditionedField(net, identityTimeEmbedding()).double()


@pytest.fixture
def z():
    torch.manual_seed(1)
    return torch.randn(4, D, dtype=torch.float64)


class exactTraceFlow(continuousNormFlow):
    """Exact trace in place of Hutchinson's estimate, so log-dets can be compared exactly."""
    def _trace(self, z, t, f=None):
        return sum(torch.autograd.grad(f[:, k].sum(), z, retain_graph=True)[0][:, k] for k in range(D))


@pytest.mark.parametrize('t0, t1', [(0., 1.), (1., 0.), (0.3, 0.8)])
def testSampleMatchesInterpolate(field, z, t0, t1):
    flow = continuousNormFlow(field)
    assert torch.allclose(flow.sample(z, t0, t1), flow.interpolate(z, t0, t1)[0])


def testSampleSkipsTraceAndGrad(field, z):
    def failingProbe(_):
        raise AssertionError("sample should not draw a probe")

    out = continuousNormFlow(field, probeSampler=failingProbe).sample(z)
    assert out.shape == z.shape
    assert not out.requires_grad


@pytest.mark.parametrize('direction, t0, t1', [('generate', 0., 1.), ('normalize', 1., 0.)])
def testLogDetMatchesJacobian(field, z, direction, t0, t1):
    out, logDet = exactTraceFlow(field, direction=direction)(z)

    def flowMap(zi):
        return continuousNormFlow(field).interpolate(zi[None], t0, t1)[0][0]

    eps = 1e-5
    for i in range(z.shape[0]):
        # finite differences, as the flow detaches its input
        J = torch.stack([(flowMap(z[i] + eps * e) - flowMap(z[i] - eps * e)) / (2 * eps)
                         for e in torch.eye(D, dtype=z.dtype)], dim=1)
        assert torch.allclose(torch.linalg.slogdet(J)[1], logDet[i], atol=1e-6)
