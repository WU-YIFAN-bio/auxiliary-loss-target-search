"""Offline toy multi-head training. Standard library only; no downloads.

Shared 2D->1D linear encoder, one main regression head, two auxiliary heads
reconstructing the two input coordinates. These are separate losses, not
Transformer attention heads. This tiny example demonstrates software behavior,
not evidence of usefulness on real-world datasets.
"""

import argparse
import math
from pathlib import Path
import random

from targetloss import TaskSpace, combine_losses, search


def make_data(count, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        x1, x2 = rng.uniform(-1, 1), rng.uniform(-1, 1)
        main_y = 2 * x1 + 0.5 * x2 + rng.gauss(0, 0.1)
        rows.append((x1, x2, main_y, x1, x2))
    return rows


def losses_and_gradients(parameters, rows):
    """Full-batch MSE and exact analytic gradients for each of three heads."""
    w1, w2, *heads = parameters
    losses = [0.0] * 3
    gradients = [[0.0] * 5 for _ in range(3)]
    for x1, x2, *targets in rows:
        hidden = w1 * x1 + w2 * x2
        for task, (head, target) in enumerate(zip(heads, targets)):
            error = head * hidden - target
            losses[task] += error * error / len(rows)
            factor = 2 * error / len(rows)
            gradients[task][0] += factor * head * x1
            gradients[task][1] += factor * head * x2
            gradients[task][2 + task] += factor * hidden
    return losses, gradients


def make_trainer(train_rows, validation_rows, epochs):
    def train(settings, seed, reporter):
        # A new model, with identical initialization seed for each configuration.
        rng = random.Random(seed)
        parameters = [rng.uniform(-0.4, 0.4) for _ in range(5)]
        learning_rate = 0.04
        for epoch in range(1, epochs + 1):
            losses, gradients = losses_and_gradients(parameters, train_rows)
            auxiliary = {"reconstruct_x1": losses[1], "reconstruct_x2": losses[2]}
            coefficients = [1.0] + [
                2 * settings[name].weight * (auxiliary[name] - settings[name].target)
                for name in auxiliary
            ]
            # Compute all gradients at the same parameters, then update together.
            gradient = [sum(coefficients[task] * gradients[task][j] for task in range(3))
                        for j in range(5)]
            # Same clipping for every trial; large quadratic penalties can be unstable.
            norm = math.sqrt(sum(value * value for value in gradient))
            scale = min(1.0, 5.0 / max(norm, 1e-12))
            parameters = [value - learning_rate * scale * grad
                          for value, grad in zip(parameters, gradient)]
            measured, _ = losses_and_gradients(parameters, train_rows)
            validation, _ = losses_and_gradients(parameters, validation_rows)
            auxiliary = {"reconstruct_x1": measured[1], "reconstruct_x2": measured[2]}
            stop = reporter.report(
                epoch, main_val_loss=validation[0], main_train_loss=measured[0],
                auxiliary_losses=auxiliary,
                total_train_loss=combine_losses(measured[0], auxiliary, settings),
            )
            if stop:
                break
    return train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1:
        parser.error("trials and epochs must be positive")
    # Data is fixed across configurations and initialization seeds. No test set is used.
    trainer = make_trainer(make_data(96, 100), make_data(64, 200), args.epochs)
    baseline = search(
        trainer, {name: TaskSpace((0.0,), (0.0,))
                  for name in ("reconstruct_x1", "reconstruct_x2")},
        seeds=(11, 22, 33), max_trials=1,
    )
    result = search(
        trainer,
        {name: TaskSpace(targets=(0.0, 0.1, 0.4), weights=(0.0, 0.2, 1.0))
         for name in ("reconstruct_x1", "reconstruct_x2")},
        seeds=(11, 22, 33), method="random", max_trials=args.trials,
        random_state=42, patience=25,
    )
    output = Path(__file__).resolve().parent / "search_results"
    baseline.save(output / "main_only")
    result.save(output)
    print("Main-only mean best validation MSE:", baseline.best_mean_main_val_loss)
    print("Search mean best validation MSE:", result.best_mean_main_val_loss)
    for name, setting in result.best_settings.items():
        print(f"{name}: target={setting.target}, weight={setting.weight}")
    print("Results saved to search_results. This is a toy validation experiment, not a final test result.")


if __name__ == "__main__":
    main()
