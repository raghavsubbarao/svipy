import abc
import contextlib
import copy
import os
import shutil

import torch
from tqdm.auto import tqdm
from typing import Optional, List


class earlyStopping:
    """
    Monitors the 'totalLoss' returned by validStep across epochs and signals
    trainLoop to stop once it fails to improve by at least minDelta for
    `patience` consecutive epochs. Optionally snapshots the best weights seen
    and restores them once training stops.
    """
    def __init__(self, patience: int = 10, minDelta: float = 0.0,
                 mode: str = 'min', restoreBestWeights: bool = True):
        assert mode in ('min', 'max')
        self.patience = patience
        self.minDelta = minDelta
        self.mode = mode
        self.restoreBestWeights = restoreBestWeights

        self.best = None
        self.bestEpoch = None
        self.numBadEpochs = 0
        self.__bestState = None

    def __isImprovement(self, current: float) -> bool:
        if self.best is None:
            return True
        if self.mode == 'min':
            return current < self.best - self.minDelta
        return current > self.best + self.minDelta

    def step(self, current: float, epoch: int, model: torch.nn.Module) -> bool:
        """
        Call once per epoch with the monitored validation loss.
        :return: True if training should stop.
        """
        if self.__isImprovement(current):
            self.best = current
            self.bestEpoch = epoch
            self.numBadEpochs = 0
            if self.restoreBestWeights:
                self.__bestState = copy.deepcopy(model.state_dict())
        else:
            self.numBadEpochs += 1

        return self.numBadEpochs >= self.patience

    def state_dict(self) -> dict:
        return {'best': self.best, 'bestEpoch': self.bestEpoch,
                'numBadEpochs': self.numBadEpochs, 'bestState': self.__bestState}

    def load_state_dict(self, state: dict) -> None:
        self.best = state['best']
        self.bestEpoch = state['bestEpoch']
        self.numBadEpochs = state['numBadEpochs']
        self.__bestState = state['bestState']

    def restore(self, model: torch.nn.Module) -> None:
        if self.restoreBestWeights and self.__bestState is not None:
            model.load_state_dict(self.__bestState)


class paramAnnealer:
    """
    Linearly ramps a named attribute of the model from `start` to
    `end` over the first `warmupEpochs` epochs, then holds it at
    `end`. Originally used to combat posterior collapse in a VAE:
    but can be used for any named scalar attribute.
    """
    def __init__(self, param: str, start: float, end: float, warmupEpochs: int):
        assert warmupEpochs > 0
        self.param = param
        self.start = start
        self.end = end
        self.warmupEpochs = warmupEpochs

    def value(self, epoch: int) -> float:
        if epoch >= self.warmupEpochs - 1:
            return self.end
        return self.start + (self.end - self.start) * (epoch / (self.warmupEpochs - 1))

    def isDone(self, epoch: int) -> bool:
        return epoch >= self.warmupEpochs - 1

    def step(self, epoch: int, model: torch.nn.Module) -> float:
        """
        Call once per epoch. Sets model.<param> to the current schedule value
        and returns it.
        """
        assert hasattr(model, self.param)
        current = self.value(epoch)
        setattr(model, self.param, current)
        return current


class baseLossTracker:
    def __init__(self, name):
        self.__name = name
        self.__losses = []

    @property
    def losses(self):
        return self.__losses

    def clear(self):
        self.__losses = []

    def truncate(self, n: int):
        self.__losses = self.__losses[:n]

    def updateState(self, loss):
        self.__losses.append(loss)

    def result(self):
        return self.__losses[-1]


class lossTrackerCollection:
    """
    Lazily creates and updates a baseLossTracker per named loss, so models
    don't need to hand-declare one tracker per loss term.
    """
    def __init__(self):
        self.__trackers = {}

    @property
    def trackers(self):
        return self.__trackers

    @property
    def metrics(self):
        return list(self.__trackers.values())

    def update(self, losses: dict) -> dict:
        result = {}
        for name, value in losses.items():
            if name not in self.__trackers:
                self.__trackers[name] = baseLossTracker(name)
            self.__trackers[name].updateState(value)
            result[name] = self.__trackers[name].result()
        return result

    def clear(self):
        for tracker in self.__trackers.values():
            tracker.clear()

    def truncate(self, n: int):
        for tracker in self.__trackers.values():
            tracker.truncate(n)

    def plot(self, axes: dict, **lineKwargs):
        """
        Draw each tracked metric's history (by index - epoch or batch,
        whichever this collection was updated at) onto a caller-supplied
        axes. Metrics with no matching key in `axes` are skipped, so several
        collections with only partially-overlapping metric names can share
        the same set of subplots.
        :param axes: dict mapping metric name -> matplotlib Axes to draw on.
        """
        for name, tracker in self.trackers.items():
            if name in axes:
                axes[name].plot(tracker.losses, **lineKwargs)

    @staticmethod
    def plotComparison(histories: dict, figsize=None, losses: Optional[List[str]] = None):
        """
        One subplot per metric name (union across all given collections), so
        metrics on very different scales (e.g. totalLoss vs klLoss) each get
        their own y-axis instead of collapsing onto a shared one.
        :param histories: named collections to overlay, e.g.
               {'train': model.epochTrackers['train'], 'valid': model.epochTrackers['valid']}
               figsize:
               losses:
        :return: (fig, axes) - axes is a dict keyed by metric name, so callers
                 can keep customizing individual subplots afterwards.
        """
        import matplotlib.pyplot as plt

        names = []
        for collection in histories.values():
            for name in collection.trackers:
                if name not in names and (losses is None or name in losses):
                    names.append(name)

        fig, axesList = plt.subplots(len(names), 1, figsize=figsize or (6, 3 * len(names)), squeeze=False)
        axes = {name: axesList[i, 0] for i, name in enumerate(names)}

        for splitName, collection in histories.items():
            collection.plot(axes, label=splitName)

        for name, ax in axes.items():
            ax.set_title(name)
            ax.set_xlabel('epoch')
            ax.legend()

        fig.tight_layout()
        return fig, axes


class baseTorchModel(torch.nn.Module, abc.ABC):
    def __init__(self, *args, **kwargs):
        super(baseTorchModel, self).__init__(*args, **kwargs)

        # todo: do we need per-batch tracking? remove if not required
        self.trainTrackers = lossTrackerCollection()  # per batch
        self.epochTrackers = {'train': lossTrackerCollection(),
                              'valid': lossTrackerCollection()}  # per epoch

        # exponential moving average of the parameters - off by default,
        # see enableEMA(). Tracked as plain tensors (not a state_dict/buffer)
        # so it's never saved/loaded by state_dict() itself - checkpointing
        # it explicitly in trainLoop below is a separate, opt-in step.
        self.emaDecay = None
        self.emaShadow = None

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def metrics(self):
        return self.trainTrackers.metrics

    @abc.abstractmethod
    def computeLoss(self, data) -> dict:
        """
        Compute the losses for a single batch of data.
        :param data: a batch as produced by the DataLoader
        :return: dict of named scalar-tensor losses. Must include a
                 'totalLoss' key - the value backpropagated during
                 training and monitored for checkpointing / early stopping.
        """
        pass

    def enableEMA(self, decay: float):
        """
        Starts tracking an exponential moving average of this model's
        parameters - standard practice in diffusion training (DDPM, ADM,
        Stable Diffusion all use it): sampling from the EMA weights instead
        of the raw trained ones smooths over the step-to-step noise in the
        final checkpoint, which otherwise shows up as some generations
        being clean and others collapsing for no clear reason.

        Call directly, or pass emaDecay to trainLoop to have it called
        automatically. Idempotent - calling again only updates the decay
        rate, it does not reset an average already in progress, so it's
        safe to call at the top of a resumed trainLoop().
        :param decay: typical values are 0.999-0.9999 - closer to 1 means
                      the average moves slower and smooths over more steps.
        """
        self.emaDecay = decay
        if self.emaShadow is None:
            self.emaShadow = {name: param.detach().clone()
                              for name, param in self.named_parameters()}

    @torch.no_grad()
    def _updateEMA(self):
        for name, param in self.named_parameters():
            self.emaShadow[name].mul_(self.emaDecay).add_(param.detach(), alpha=1. - self.emaDecay)

    @contextlib.contextmanager
    def useEMA(self):
        """
        Temporarily swaps in the EMA-averaged parameters - e.g. for sampling
        after training - restoring the trained parameters on exit. No-op if
        enableEMA() was never called. Mutates parameters in place (rather
        than swapping in new Parameter objects) so any optimizer state keyed
        by parameter identity stays valid; only use this between optimizer
        steps, not from inside one.
        """
        if self.emaShadow is None:
            yield self
            return

        originals = {name: param.detach().clone() for name, param in self.named_parameters()}
        with torch.no_grad():
            for name, param in self.named_parameters():
                param.copy_(self.emaShadow[name])
        try:
            yield self
        finally:
            with torch.no_grad():
                for name, param in self.named_parameters():
                    param.copy_(originals[name])

    def trainStep(self, data, optimizer, gradientClippingNorm=None):
        losses = self.computeLoss(data)

        optimizer.zero_grad()
        losses['totalLoss'].backward()
        if gradientClippingNorm is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters(), gradientClippingNorm)
        optimizer.step()
        if self.emaShadow is not None:
            self._updateEMA()

        return self.trainTrackers.update({name: loss.detach() for name, loss in losses.items()})

    @torch.no_grad()
    def validStep(self, data):
        return self.computeLoss(data)

    def saveCheckpoint(self, path: str, epoch: int,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
                       earlyStopper: Optional[earlyStopping] = None) -> None:
        """
        Saves everything needed to resume after `epoch` (counted from 0).
        """
        checkpoint = {'epoch': epoch, 'model_state_dict': self.state_dict(),
                      'train_trackers': self.trainTrackers,
                      'epoch_trackers': self.epochTrackers}
        if self.emaShadow is not None:
            checkpoint['ema_state_dict'] = self.emaShadow
            checkpoint['ema_decay'] = self.emaDecay
        for name, item in (('optimizer', optimizer), ('scheduler', scheduler), ('early_stopper', earlyStopper)):
            if item is not None:
                checkpoint[f'{name}_state_dict'] = item.state_dict()
        # write to a temporary file first, so a crash cannot leave a broken checkpoint at path
        torch.save(checkpoint, f'{path}.tmp')
        os.replace(f'{path}.tmp', path)

    def loadCheckpoint(self, path: str,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
                       earlyStopper: Optional[earlyStopping] = None) -> int:
        """
        Restores the weights, EMA weights and loss history, plus the state of
        whichever of optimizer, scheduler and earlyStopper are passed in. Their
        saved state replaces settings such as the learning rate, so leave one
        out to start it afresh.
        :return: the epoch to resume from, to pass to trainLoop as startEpoch
        """
        # load to the CPU: each load_state_dict below copies to the right device
        with torch.serialization.safe_globals([lossTrackerCollection, baseLossTracker]):
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)

        items = {'optimizer': optimizer, 'scheduler': scheduler, 'early_stopper': earlyStopper}
        items = {f'{name}_state_dict': item for name, item in items.items() if item is not None}
        missing = [key for key in items if key not in checkpoint]
        if missing:
            raise ValueError(f'{path} has no {", ".join(missing)}: load it without passing those in')

        self.load_state_dict(checkpoint['model_state_dict'])
        for key, item in items.items():
            item.load_state_dict(checkpoint[key])
        self.trainTrackers = checkpoint['train_trackers']
        self.epochTrackers = checkpoint['epoch_trackers']
        self.emaDecay = checkpoint.get('ema_decay', self.emaDecay)
        self.emaShadow = checkpoint.get('ema_state_dict')
        if self.emaShadow is not None:
            self.emaShadow = {name: value.to(self.device) for name, value in self.emaShadow.items()}

        return checkpoint['epoch'] + 1

    def _isBestEpoch(self, epoch: int, validationLoss: Optional[float],
                     earlyStopper: Optional[earlyStopping], annealers: List[paramAnnealer]) -> bool:
        if earlyStopper is not None:
            return earlyStopper.bestEpoch == epoch
        if validationLoss is None or not all(annealer.isDone(epoch) for annealer in annealers):
            return False
        history = self.epochTrackers['valid'].trackers['totalLoss'].losses
        return validationLoss <= min(loss for i, loss in enumerate(history)
                                     if all(annealer.isDone(i) for annealer in annealers))

    def trainLoop(self,
                  trainDataLoader: torch.utils.data.DataLoader,
                  optimizer: torch.optim.Optimizer,
                  epochs: int, reportIters: int = 100, verbose=False,
                  validDataLoader: Optional[torch.utils.data.DataLoader] = None,
                  checkpointPath: Optional[str] = None, checkPointName: Optional[str] = None,
                  scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
                  earlyStopper: Optional[earlyStopping] = None,
                  annealers: Optional[List[paramAnnealer]] = None,
                  gradientClippingNorm: Optional[float] = None,
                  emaDecay: Optional[float] = None,
                  startEpoch: int = 0,
                  keepAllCheckpoints: bool = True,
                  validSeed: Optional[int] = 0):
        """
        :param keepAllCheckpoints: True writes <checkPointName>-<epoch>.model every
               epoch. False keeps only <checkPointName>-latest.model and
               <checkPointName>-best.model, overwriting them as training goes on.
               Best is the earlyStopper's best epoch, or without one the lowest
               validation loss once any annealing is done.
        :param validSeed: seeds the random draws of every validation pass, so that
               its loss only changes when the model does. Training randomness is
               not affected. None draws afresh every epoch.
        """

        if earlyStopper is not None and validDataLoader is None:
            raise ValueError("earlyStopping requires a validDataLoader to monitor")

        if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) and validDataLoader is None:
            raise ValueError("Reduce on plateau LR scheduler requires a validDataLoader to monitor")

        if emaDecay is not None:
            self.enableEMA(emaDecay)

        annealers = annealers or []
        trainSize = len(trainDataLoader.dataset)

        self.trainTrackers.truncate(startEpoch * len(trainDataLoader))
        self.epochTrackers['train'].truncate(startEpoch)
        self.epochTrackers['valid'].truncate(startEpoch)

        pbar = range(startEpoch, epochs) if verbose else tqdm(range(startEpoch, epochs))
        for t in pbar:
            if verbose:
                print(f"Epoch {t + 1}\n-------------------------------")
            else:
                # pbar.set_postfix({'epoch': t+1})
                pass

            for annealer in annealers:
                current = annealer.step(t, self)
                if verbose:
                    print(f"{annealer.param}: {current:>5f}")

            # Set the model to training mode - do here
            # in case theres a validation dataset
            self.train()

            trainTotals, nTrainBatches = {}, 0
            pbarDataLoader = trainDataLoader if verbose else tqdm(trainDataLoader, leave=False)
            for batch, data in enumerate(pbarDataLoader):
                metrics = self.trainStep(data, optimizer, gradientClippingNorm)
                for name, value in metrics.items():
                    trainTotals[name] = trainTotals.get(name, 0.0) + value.item()
                nTrainBatches += 1

                if verbose:
                    if (batch + 1) % reportIters == 0:
                        print(' '.join([f'{metric}: {metrics[metric]:0.5f}' for metric in metrics]) +
                              f'[{(batch + 1) * trainDataLoader.batch_size:>5d}/{trainSize:>5d}]')
                else:
                    if (batch + 1) % reportIters == 0:
                        pbarDataLoader.set_postfix({metric: f'{metrics[metric]:>0.3f}' for metric in metrics})

            self.epochTrackers['train'].update({name: total / nTrainBatches for name, total in trainTotals.items()})

            validationLoss = None
            if validDataLoader:
                self.eval()

                totals, nBatches = {}, 0
                with torch.random.fork_rng(enabled=validSeed is not None):
                    if validSeed is not None:
                        torch.manual_seed(validSeed)
                    for data in validDataLoader:
                        losses = self.validStep(data)
                        for name, loss in losses.items():
                            totals[name] = totals.get(name, 0.0) + loss.item()
                        nBatches += 1

                validMetrics = {name: total / nBatches for name, total in totals.items()}
                validationLoss = validMetrics['totalLoss']
                self.epochTrackers['valid'].update(validMetrics)

                if verbose:
                    print(f"Validation Error: {validationLoss:>7f}")
                else:
                    pbar.set_postfix({"validation loss": f'{validationLoss:>7f}'})

            if scheduler:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(validationLoss)
                else:
                    scheduler.step()

            stillAnnealing = any(not annealer.isDone(t) for annealer in annealers)
            shouldStop = (earlyStopper is not None and not stillAnnealing
                          and earlyStopper.step(validationLoss, t, self))

            # after the scheduler and stopper have stepped, so that resuming continues from here
            if checkpointPath:
                assert(checkPointName is not None)
                prefix = checkpointPath + checkPointName
                path = f'{prefix}-{t}.model' if keepAllCheckpoints else f'{prefix}-latest.model'
                self.saveCheckpoint(path, t, optimizer, scheduler, earlyStopper)
                if not keepAllCheckpoints and self._isBestEpoch(t, validationLoss, earlyStopper, annealers):
                    shutil.copyfile(path, f'{prefix}-best.model.tmp')
                    os.replace(f'{prefix}-best.model.tmp', f'{prefix}-best.model')

            if shouldStop:
                print(f"Early stopping: no improvement in {earlyStopper.patience} epochs "
                      f"(best={earlyStopper.best:>7f} @ epoch {earlyStopper.bestEpoch + 1})")
                break

        if earlyStopper is not None:
            earlyStopper.restore(self)


class reshape(torch.nn.Module):
    def __init__(self, shape):
        super(reshape, self).__init__()
        self.__shape = shape

    def forward(self, inputs: torch.tensor):
        return inputs.view(-1, *self.__shape)
