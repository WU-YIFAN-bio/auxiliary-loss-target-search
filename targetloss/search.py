"""Outer-loop hyperparameter search. This module never accesses datasets."""

import csv
from dataclasses import dataclass, field
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import time
from types import MappingProxyType
from typing import Callable, Mapping

from .losses import TaskSetting


@dataclass(frozen=True)
class TaskSpace:
    targets: tuple
    weights: tuple

    def __post_init__(self):
        object.__setattr__(self, "targets", tuple(self.targets))
        object.__setattr__(self, "weights", tuple(self.weights))
        if not self.targets or not self.weights:
            raise ValueError("Each task needs at least one target and weight.")
        if len(set(self.targets)) != len(self.targets) or len(set(self.weights)) != len(self.weights):
            raise ValueError("Candidate targets and weights must not contain duplicates.")
        for target, weight in itertools.product(self.targets, self.weights):
            TaskSetting(target, weight)


def _number(value, name):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; the search stops on invalid training results.")
    return result


class TrialReporter:
    """Collect validation observations for ONE freshly initialized training run.

    report() returns True when patience is exhausted. The training callback must
    then stop. It must also save its own model checkpoint whenever is_best is
    True, if model weights will be needed later. No model objects are saved here.
    """

    def __init__(self, auxiliary_names, patience=None, min_delta=0.0):
        self.auxiliary_names = frozenset(auxiliary_names)
        self.patience = patience
        self.min_delta = min_delta
        self.history = []
        self.best = None
        self.is_best = False
        self.should_stop = False
        self._patience_best = math.inf
        self._stale = 0

    def report(self, epoch, *, main_val_loss, main_train_loss,
               auxiliary_losses: Mapping, total_train_loss):
        """Report epoch-mean losses, NOT just the last batch's losses.

        main_val_loss must be the ORIGINAL main-task loss on validation data.
        Use evaluation mode and disable gradients when computing validation.
        Never pass test-set results or the transformed total as this metric.
        """
        if self.should_stop:
            raise RuntimeError("Training must stop when report() returns True.")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("Epoch must be a positive integer.")
        if self.history and epoch <= self.history[-1]["epoch"]:
            raise ValueError("Epochs must be strictly increasing.")
        if set(auxiliary_losses) != self.auxiliary_names:
            raise ValueError("Report every configured auxiliary loss by name.")
        record = {
            "epoch": epoch,
            "main_val_loss": _number(main_val_loss, "main_val_loss"),
            "main_train_loss": _number(main_train_loss, "main_train_loss"),
            "total_train_loss": _number(total_train_loss, "total_train_loss"),
            "auxiliary_losses": {
                name: _number(value, name) for name, value in auxiliary_losses.items()
            },
        }
        if any(value < 0 for value in [record["main_val_loss"], record["main_train_loss"],
                                       *record["auxiliary_losses"].values()]):
            raise ValueError("This first version expects nonnegative base losses.")
        self.history.append(record)
        score = record["main_val_loss"]
        self.is_best = self.best is None or score < self.best["main_val_loss"]
        if self.is_best:
            self.best = record
        if score < self._patience_best - self.min_delta:
            self._patience_best = score
            self._stale = 0
        else:
            self._stale += 1
        self.should_stop = self.patience is not None and self._stale >= self.patience
        return self.should_stop


@dataclass
class SearchResult:
    best_settings: dict
    best_mean_main_val_loss: float
    trials: list
    runs: list
    histories: list = field(repr=False)
    metadata: dict = field(default_factory=dict)

    def save(self, directory):
        """Write JSON/CSV reports only to the explicitly supplied directory.

        Existing files with these names are overwritten. No timestamps, device
        information, data samples, paths, or model weights are included in JSON.
        """
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        summary = {
            "best_settings": _settings_dict(self.best_settings),
            "best_mean_main_val_loss": self.best_mean_main_val_loss,
        }
        (output / "best_config.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        trial_rows = []
        for trial in self.trials:
            row = {key: value for key, value in trial.items() if key != "settings"}
            for name, setting in trial["settings"].items():
                row[f"target:{name}"] = setting.target
                row[f"weight:{name}"] = setting.weight
            trial_rows.append(row)
        _save_csv(output / "trials.csv", trial_rows)
        _save_csv(output / "runs.csv", self.runs)
        rows = []
        for history in self.histories:
            for record in history["history"]:
                row = {"trial": history["trial"], "seed": history["seed"]}
                row.update({key: value for key, value in record.items() if key != "auxiliary_losses"})
                row.update({f"aux_train:{name}": value
                            for name, value in record["auxiliary_losses"].items()})
                rows.append(row)
        _save_csv(output / "history.csv", rows)


def _settings_dict(settings):
    return {name: {"target": value.target, "weight": value.weight}
            for name, value in settings.items()}


def _save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def search(train_fn: Callable, space: Mapping, *, seeds=(42,), method="random",
           max_trials=20, random_state=42, patience=None, min_delta=0.0):
    """Try fixed target/weight configurations with independent training runs.

    Callback: train_fn(settings, seed, reporter), returning None. For EACH call,
    initialize a fresh model AND optimizer, use the same train/validation split,
    and report validation metrics. Never continue a previous trial's model.

    Ranking uses mean(best main validation loss) across the SAME seeds for every
    configuration. Total loss and training speed are never ranking criteria.
    Ties keep the first evaluated configuration. Not an online target controller,
    a Bayesian optimizer, or a guarantee of global optimality.
    """
    if not space or any(not isinstance(name, str) or not name.strip() for name in space):
        raise ValueError("Provide nonempty, named auxiliary task search spaces.")
    if any(not isinstance(value, TaskSpace) for value in space.values()):
        raise TypeError("Each search space must be a TaskSpace.")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds
    ):
        raise ValueError("Provide one or more distinct integer seeds.")
    if method not in ("grid", "random"):
        raise ValueError("method must be grid or random.")
    if isinstance(max_trials, bool) or not isinstance(max_trials, int) or max_trials < 1:
        raise ValueError("max_trials must be a positive integer.")
    if patience is not None and (isinstance(patience, bool) or
                                 not isinstance(patience, int) or patience < 1):
        raise ValueError("patience must be None or a positive integer.")
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative.")
    names = tuple(space)
    choices = [tuple(TaskSetting(target, weight)
                     for target, weight in itertools.product(space[name].targets, space[name].weights))
               for name in names]
    total = math.prod(len(values) for values in choices)
    count = min(max_trials, total)
    if method == "grid":
        indices = range(count)
    else:
        indices = random.Random(random_state).sample(range(total), count)
    trials, runs, histories = [], [], []
    for trial_id, index in enumerate(indices, start=1):
        selected = []
        for values in reversed(choices):
            index, position = divmod(index, len(values))
            selected.append(values[position])
        settings = dict(zip(names, reversed(selected)))
        per_seed = []
        for seed in seeds:
            reporter = TrialReporter(names, patience, min_delta)
            start = time.perf_counter()
            train_fn(MappingProxyType(settings), seed, reporter)
            seconds = time.perf_counter() - start
            if reporter.best is None:
                raise ValueError("The training callback did not report any epochs.")
            score = reporter.best["main_val_loss"]
            per_seed.append(score)
            runs.append({
                "trial": trial_id, "seed": seed, "best_main_val_loss": score,
                "best_epoch": reporter.best["epoch"],
                "last_epoch": reporter.history[-1]["epoch"],
                "early_stopped": reporter.should_stop, "elapsed_seconds": seconds,
            })
            histories.append({"trial": trial_id, "seed": seed, "history": reporter.history})
        trials.append({
            "trial": trial_id, "mean_main_val_loss": statistics.mean(per_seed),
            "std_main_val_loss": statistics.pstdev(per_seed), "seed_count": len(seeds),
            "settings": settings,
        })
    best = min(trials, key=lambda row: row["mean_main_val_loss"])
    return SearchResult(
        best_settings=best["settings"], best_mean_main_val_loss=best["mean_main_val_loss"],
        trials=trials, runs=runs, histories=histories,
        metadata={"method": method, "candidate_count": total,
                  "evaluated_configurations": count, "seeds": list(seeds),
                  "search_random_state": random_state, "patience": patience,
                  "min_delta": min_delta, "targets_fixed_within_trial": True},
    )
