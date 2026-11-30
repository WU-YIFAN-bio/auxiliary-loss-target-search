"""Loss arithmetic: works with Python scalars or scalar autograd tensors."""

from dataclasses import dataclass
import math
from typing import Mapping


@dataclass(frozen=True)
class TaskSetting:
    """A target point for a nonnegative loss, and its quadratic penalty weight."""

    target: float
    weight: float

    def __post_init__(self):
        for name, value in (("target", self.target), ("weight", self.weight)):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")


def combine_losses(main_loss, auxiliary_losses: Mapping, settings: Mapping):
    """Return main_loss + sum(weight * (raw_aux_loss - target)**2).

    Pass already-reduced scalar losses. Tensors stay in the computation graph:
    this function does not call item(), detach(), float(), or backward().
    Targets and weights are fixed hyperparameters during an individual trial.
    This targets points; it does not impose hard interval constraints.
    """
    if set(auxiliary_losses) != set(settings):
        raise ValueError("Auxiliary loss names must exactly match setting names.")
    values = [main_loss, *auxiliary_losses.values()]
    for value in values:
        if hasattr(value, "ndim") and value.ndim != 0:
            raise ValueError("Reduce each loss to a scalar before combining it.")
    total = main_loss
    for name, loss in auxiliary_losses.items():
        setting = settings[name]
        if not isinstance(setting, TaskSetting):
            raise TypeError("Each task setting must be a TaskSetting.")
        if setting.weight != 0:
            total = total + setting.weight * (loss - setting.target) ** 2
    return total
