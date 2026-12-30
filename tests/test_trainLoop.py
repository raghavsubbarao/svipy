import pytest
import torch

from svipy.model import baseTorchModel, earlyStopping, paramAnnealer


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


# ------------------------ keeping only the latest and best ------------------------

class scripted(baseTorchModel):
    """The validation loss follows a script, and w counts the training steps."""
    def __init__(self, losses):
        super().__init__()
        self.script, self.beta = list(losses), 0.
        self.w = torch.nn.Parameter(torch.tensor(0.))

    def computeLoss(self, data):
        return {'totalLoss': -self.w}

    def validStep(self, data):
        return {'totalLoss': torch.tensor(self.script.pop(0))}


ONE_BATCH = torch.utils.data.DataLoader(torch.zeros(4, 1), batch_size=4)


def runScripted(model, epochs, path, startEpoch=0, **kwargs):
    model.trainLoop(ONE_BATCH, torch.optim.SGD(model.parameters(), lr=1.), epochs, checkpointPath=f'{path}/',
                    checkPointName='m', startEpoch=startEpoch, keepAllCheckpoints=False,
                    **{'validDataLoader': ONE_BATCH, **kwargs})


def savedEpochs(path):
    epochs = {}
    for file in path.iterdir():
        model = scripted([])
        epochs[file.name] = model.loadCheckpoint(str(file)) - 1
        assert model.w == epochs[file.name] + 1  # the weights belong to that epoch
    return epochs


@pytest.mark.parametrize('stopper', [None, lambda: earlyStopping(patience=10)])
def testKeepsOnlyLatestAndBest(stopper, tmp_path):
    runScripted(scripted([3., 1., 2., 4.]), 4, tmp_path, earlyStopper=stopper and stopper())
    assert savedEpochs(tmp_path) == {'m-latest.model': 3, 'm-best.model': 1}


def testBestFollowsTheEarlyStopper(tmp_path):
    model = scripted([3., 2.95, 1., 0.95, 0.94])
    runScripted(model, 9, tmp_path, earlyStopper=earlyStopping(patience=2, minDelta=0.1))
    assert savedEpochs(tmp_path) == {'m-latest.model': 4, 'm-best.model': 2}
    assert model.w == 3  # the same epoch that trainLoop restored


def testBestIgnoresAnnealingEpochs(tmp_path):
    # the loss is low while beta is still ramping up, which does not make those epochs good
    runScripted(scripted([0.1, 0.2, 5., 4., 6.]), 5, tmp_path, annealers=[paramAnnealer('beta', 0., 1., 3)])
    assert savedEpochs(tmp_path) == {'m-latest.model': 4, 'm-best.model': 3}


@pytest.mark.parametrize('stopper', [None, lambda: earlyStopping(patience=10)])
def testBestSurvivesResuming(stopper, tmp_path):
    stopper = stopper or (lambda: None)
    runScripted(scripted([3., 1., 2.]), 3, tmp_path, earlyStopper=stopper())
    model, newStopper = scripted([1.5, 1.4]), stopper()
    startEpoch = model.loadCheckpoint(f'{tmp_path}/m-latest.model', earlyStopper=newStopper)
    runScripted(model, 5, tmp_path, startEpoch, earlyStopper=newStopper)
    assert savedEpochs(tmp_path) == {'m-latest.model': 4, 'm-best.model': 1}


def testOnlyLatestWithoutValidation(tmp_path):
    runScripted(scripted([]), 3, tmp_path, validDataLoader=None)
    assert savedEpochs(tmp_path) == {'m-latest.model': 2}


def testKeepsEveryCheckpointByDefault(tmp_path):
    run(build(), 3, tmp_path)
    assert {file.name for file in tmp_path.iterdir()} == {'m-0.model', 'm-1.model', 'm-2.model'}


def testFailedSaveKeepsTheOldCheckpoint(tmp_path, monkeypatch):
    runScripted(scripted([1.]), 1, tmp_path)

    def crash(obj, file):
        open(file, 'w').write('half a file')
        raise OSError('disk full')
    monkeypatch.setattr(torch, 'save', crash)
    with pytest.raises(OSError):
        scripted([]).saveCheckpoint(f'{tmp_path}/m-latest.model', 1)
    assert scripted([]).loadCheckpoint(f'{tmp_path}/m-latest.model') == 1


# ------------------------ fixed validation draws ------------------------

class noisy(regression):
    def computeLoss(self, data):
        return super().computeLoss(data + torch.randn_like(data))


def runNoisy(lr=0.05, **kwargs):
    torch.manual_seed(0)
    model = noisy()
    trainLoader = torch.utils.data.DataLoader(DATA.dataset, batch_size=8, shuffle=True)
    validLoader = torch.utils.data.DataLoader(DATA.dataset, batch_size=8, shuffle=True)
    model.trainLoop(trainLoader, torch.optim.SGD(model.parameters(), lr=lr), 4, validDataLoader=validLoader, **kwargs)
    return model, model.epochTrackers['valid'].trackers['totalLoss'].losses


def testValidationIsTheSameEveryEpochForAnUnchangedModel():
    assert len(set(runNoisy(lr=0.)[1])) == 1
    assert len(set(runNoisy(lr=0., validSeed=None)[1])) == 4


def testValidSeedDoesNotAffectTraining():
    (first, firstLosses), (second, secondLosses) = runNoisy(validSeed=0), runNoisy(validSeed=1)
    assertSameTensors(first.state_dict(), second.state_dict())
    assert firstLosses != secondLosses
    assert len(set(histories(first)[0])) == 4  # training still draws afresh every epoch
