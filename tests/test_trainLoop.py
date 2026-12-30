import pytest
import torch

from svipy.model import baseTorchModel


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
