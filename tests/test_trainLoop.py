import pytest
import torch

from svipy.model import baseTorchModel, earlyStopping


class quadratic(baseTorchModel):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(5.))

    def computeLoss(self, data):
        return {'totalLoss': self.w ** 2}


LOADER = torch.utils.data.DataLoader(torch.zeros(8, 1), batch_size=4)  # 2 batches per epoch


def train(model, startEpoch, epochs):
    model.trainLoop(LOADER, torch.optim.SGD(model.parameters(), lr=0.01), epochs,
                    validDataLoader=LOADER, startEpoch=startEpoch)


def histories(model):
    return [list(tracker.trackers['totalLoss'].losses)
            for tracker in (model.epochTrackers['train'], model.epochTrackers['valid'], model.trainTrackers)]


@pytest.mark.parametrize('startEpoch, epochs', [(3, 8),   # rewind and go further
                                                (3, 4),   # rewind and stop short of the old end
                                                (5, 7),   # carry on from the end
                                                (0, 2)])  # start again
def testStartEpochOverwritesLaterHistory(startEpoch, epochs):
    model = quadratic()
    train(model, 0, 5)
    before = histories(model)
    train(model, startEpoch, epochs)
    for old, new, perEpoch in zip(before, histories(model), (1, 1, 2)):
        kept = startEpoch * perEpoch
        assert len(new) == epochs * perEpoch
        assert new[:kept] == old[:kept]
        assert new[kept] < old[-1]  # the weights are not rewound, so the new losses carry on down


# ------------------------ checkpoints ------------------------

class regression(baseTorchModel):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))

    def computeLoss(self, data):
        return {'totalLoss': ((self.net(data) - data.sum(dim=1, keepdim=True)) ** 2).mean()}


DATA = torch.utils.data.DataLoader(torch.randn(32, 3, generator=torch.Generator().manual_seed(0)), batch_size=8)
SCHEDULERS = {'exponential': lambda o: torch.optim.lr_scheduler.ExponentialLR(o, gamma=0.8),
              'plateau': lambda o: torch.optim.lr_scheduler.ReduceLROnPlateau(o, patience=0, threshold=0.5)}


def build(scheduler='exponential', patience=100, minDelta=0.):
    model = regression()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    return model, optimizer, SCHEDULERS[scheduler](optimizer), earlyStopping(patience=patience, minDelta=minDelta)


def run(state, epochs, path, startEpoch=0):
    model, optimizer, scheduler, stopper = state
    model.trainLoop(DATA, optimizer, epochs, validDataLoader=DATA, scheduler=scheduler, earlyStopper=stopper,
                    emaDecay=0.9, checkpointPath=f'{path}/', checkPointName='m', startEpoch=startEpoch)


def assertSameTensors(a, b):
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize('scheduler', SCHEDULERS)
def testResumingMatchesAnUninterruptedRun(scheduler, tmp_path):
    torch.manual_seed(0)
    full = build(scheduler)
    run(full, 8, tmp_path)

    resumed = build(scheduler)  # new objects with other initial weights, as in a fresh kernel
    startEpoch = resumed[0].loadCheckpoint(f'{tmp_path}/m-2.model', *resumed[1:])
    assert startEpoch == 3
    run(resumed, 8, tmp_path, startEpoch)

    assertSameTensors(full[0].state_dict(), resumed[0].state_dict())
    assertSameTensors(full[0].emaShadow, resumed[0].emaShadow)
    assert histories(full[0]) == histories(resumed[0])
    assert full[1].param_groups[0]['lr'] == resumed[1].param_groups[0]['lr'] < 0.05
    assert (full[3].best, full[3].bestEpoch) == (resumed[3].best, resumed[3].bestEpoch)


def testBestWeightsSurviveResuming(tmp_path):
    torch.manual_seed(0)
    first = build(minDelta=1e6)  # nothing after epoch 0 counts as an improvement
    run(first, 3, tmp_path)
    best = first[0].state_dict()  # trainLoop restored epoch 0

    resumed = build(patience=5, minDelta=1e6)
    startEpoch = resumed[0].loadCheckpoint(f'{tmp_path}/m-2.model', *resumed[1:])
    assert not torch.equal(resumed[0].net[0].weight, best['net.0.weight'])
    run(resumed, 100, tmp_path, startEpoch)
    assert resumed[3].numBadEpochs == 5  # counts the 2 bad epochs from before the restart
    assert len(resumed[0].epochTrackers['valid'].trackers['totalLoss'].losses) == 6
    assertSameTensors(resumed[0].state_dict(), best)


def testLoadOnlyTheModel(tmp_path):
    first = build()
    run(first, 2, tmp_path)
    model = regression()
    assert model.loadCheckpoint(f'{tmp_path}/m-1.model') == 2
    assertSameTensors(model.emaShadow, first[0].emaShadow)


def testCheckpointWithoutTheRequestedState(tmp_path):
    # files written before saveCheckpoint existed have no scheduler, stopper or EMA decay
    old, optimizer, scheduler, stopper = build()
    run((old, optimizer, None, None), 2, tmp_path)
    file = f'{tmp_path}/old.model'
    torch.save({'epoch': 1, 'model_state_dict': old.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                'train_trackers': old.trainTrackers, 'epoch_trackers': old.epochTrackers,
                'validation_loss': 1., 'ema_state_dict': old.emaShadow}, file)

    model, optimizer, scheduler, stopper = build()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(ValueError, match='scheduler_state_dict'):
        model.loadCheckpoint(file, optimizer, scheduler)
    assertSameTensors(model.state_dict(), before)  # a failed load changes nothing
    assert model.loadCheckpoint(file, optimizer) == 2
    run((model, optimizer, scheduler, stopper), 4, tmp_path, 2)
    assert len(model.epochTrackers['train'].trackers['totalLoss'].losses) == 4
