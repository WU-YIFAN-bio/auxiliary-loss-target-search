# Auxiliary Loss Target Search

An experimental tool for exploring whether guiding auxiliary losses toward chosen values can help the main task in multi-head models. It applies a quadratic transformation to each auxiliary loss and searches user-provided target values and weights.

```text
total_loss = main_loss + Σ lambda_i × (auxiliary_loss_i − target_i)²
```

Targets are points, not strict ranges. Lambda controls penalty strength. Targets and weights remain fixed within each training run.

The user provides candidate target values and weights, together with a model and training function. The tool tries combinations of these values in order or by random sampling; it does not generate new values. Each combination is trained with several random seeds and compared using the average of the best main-task validation loss from each run. Lower is better. Total loss and test-set results are not used to select the configuration.

## Code

| File | Purpose |
|---|---|
| `targetloss/losses.py` | Store task settings and combine losses. |
| `targetloss/search.py` | Search targets and weights, record metrics, and save results. |
| `targetloss/__init__.py` | Provide the package's import interface. |
| `example.py` | Demonstrate usage with synthetic data and a small three-head linear model. |

## Example

Requires Python 3.10 or later; the example uses only the standard library.

```bash
python3 example.py
```

Files directly inside `search_results` contain the target-and-weight search results: the selected settings (`best_config.json`), configuration comparisons (`trials.csv`), and training records (`runs.csv` and `history.csv`). The `main_only` subfolder contains the same four report files for the baseline, where both auxiliary weights are zero and only the main-task loss drives training.

The example demonstrates usage, not effectiveness on real-world tasks.

## AI use statement

ChatGPT Work was used for code generation and documentation writing. The project author ran the code and reviewed the workflow and results.
