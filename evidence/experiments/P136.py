# %% [markdown]
# ---
# title: Can a forecast use a covariate known in advance?
# description: Forecast a seasonal series whose level rises on promotion rows, with the future promotions supplied as known covariates or hidden like the target.
# evidence-group: Time series
# evidence-readout:
# - {label: Known promotions, metric: [known_error], format: error}
# - {label: Hidden promotions, metric: [hidden_error], format: error}
# - {label: Seasonal naive, metric: [seasonal_error], format: error}
# evidence-review:
#   question: When a future driver of the target is known in advance, does declaring it as a known covariate make the forecast use it?
#   modeling: Each series adds a level, a seasonal cycle of twelve rows with a random phase, a lift on promotion rows, and noise. Promotions are independent per row, so no history predicts them. Every arm reads 48 rows and forecasts the next six values of y.
#   comparison:
#     kind: Controlled comparison
#     metric: Normalized mean absolute error
#     conditions:
#     - {label: Known promotions, path: [known_error], format: number}
#     - {label: Hidden promotions, path: [hidden_error], format: number}
#     - {label: Seasonal naive, path: [seasonal_error], format: number}
#     - {label: Known, promotion rows, path: [known_promotion_error], format: number}
#     - {label: Hidden, promotion rows, path: [hidden_promotion_error], format: number}
#     definition: Mean absolute error over the six forecast rows of every held-out origin, divided by the training standard deviation of y, averaged over seeds. The promotion-row errors score only forecast rows with a promotion.
#     direction: Lower error indicates a more accurate forecast.
#   note: Both learned arms share the branch, budget, training series and held-out origins; only the known covariate changes.
# evidence-plot:
#   renderer: plot
#   focus: How much of the forecast error do known promotions remove, on all forecast rows and on promotion rows?
#   comparison: Score every method on the same held-out origins for each seed.
#   limit: The promotion lift is constant and promotions are independent of the season.
# evidence-cost:
#   candidate: 250
# ---
#
# ## Example
#
# A series with a seasonal cycle of twelve rows. The level rises by 1.5 on rows
# with a promotion. The six future rows carry their promotions but no `y`.
#
# ```yaml
# history: [{y: 0.8, promotion: false}, {y: 2.9, promotion: true}, ...]   # 48 rows
# future: [{y: null, promotion: true}, {y: null, promotion: false}, ...]   # 6 rows
# ```
#
# ## Comparison
#
# Two chronological branches learn the same forecast. One declares
# `known=("promotion",)`, so the future promotions stay visible. The other hides
# them with the target. The value one season earlier needs no training and
# ignores promotions.
#
# ## Result
#
# Known promotions must cut the forecast error well below the hidden arm and the
# seasonal naive forecast, and most of the gain must come on promotion rows.
#
# ## Method
#
# Draw 2,048 training, 256 validation and 512 test series per seed. Train each
# arm for 400 AdamW updates at learning rate 0.002 and batch size 32 on each of
# three seeds.
#
# %%
# /// script
# requires-python = ">=3.12"
# dependencies = ["lightning", "matplotlib>=3.10", "numpy", "polars", "pyyaml>=6", "relflow>=0.7.0", "torch"]
#
# [tool.relflow.evidence]
# capability = "training"
# types = ["Number", "Boolean"]
# conditions = ["hidden-values", "objectives"]
# ///

"""Compare a forecast with known future promotions against one that hides them."""

import sys
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightning.pytorch as lit
import numpy as np
import polars as pl
import relflow as rf
from policies import CONTROL
from reporting import experiment, report

LENGTH = 48
HORIZON = 6
SEASON = 12
LIFT = 1.5
RATE = 0.25
STEPS = 400
ARMS = {"known": ("promotion",), "hidden": ()}


class Series(rf.Branch):
    y = rf.Number
    promotion = rf.Boolean


def records(seed: int, count: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``count`` series of ``LENGTH + HORIZON`` rows and their promotions."""
    rng = np.random.default_rng(seed)
    t = np.arange(LENGTH + HORIZON)
    for _ in range(count):
        promotion = rng.random(t.size) < RATE
        cycle = rng.uniform(0.5, 1.5) * np.sin(2 * np.pi * t / SEASON + rng.uniform(0, 2 * np.pi))
        yield rng.normal() + cycle + LIFT * promotion + rng.normal(scale=0.1, size=t.size), promotion


def series(*, seed: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    values, promotion = zip(*records(seed, count), strict=True)
    return np.stack(values), np.stack(promotion)


def frame(values: np.ndarray, promotion: np.ndarray, *, hidden: int, known: bool) -> pl.DataFrame:
    """Build records whose final ``hidden`` rows have no target, and no promotion unless it is known."""
    future = values.shape[1] - hidden
    rows = [
        [
            {
                "y": None if i >= future else float(v),
                "promotion": None if i >= future and not known else bool(p),
            }
            for i, (v, p) in enumerate(zip(record, flags, strict=True))
        ]
        for record, flags in zip(values, promotion, strict=True)
    ]
    return pl.DataFrame({"series": rows})


def trial(seed: int, steps: int | None, accelerator: str) -> dict:
    train, train_promotion = series(seed=seed + 1, count=2048)
    val, val_promotion = series(seed=seed + 2, count=256)
    test, test_promotion = series(seed=seed + 3, count=512)
    scale = float(train.std())
    truth = test[:, LENGTH:]
    promoted = test_promotion[:, LENGTH:]
    predicted = {"seasonal": test[:, LENGTH - SEASON : LENGTH - SEASON + HORIZON]}
    for name, known in ARMS.items():
        lit.seed_everything(seed, workers=True)
        task = rf.forecast(horizon=HORIZON, targets="y", known=known)

        class Forecaster(rf.Model):
            series = Series.chronological(length=LENGTH, task=task)

        model = Forecaster(preset=CONTROL.name, d_model=32)
        model.fit(
            rf.PolarsDataModule(
                train=frame(train, train_promotion, hidden=0, known=True),
                validate=frame(val, val_promotion, hidden=0, known=True),
                seed=seed,
                num_workers=0,
                persistent_workers=False,
                pin_memory=False,
            ),
            max_steps=STEPS if steps is None else min(steps, STEPS),
            max_epochs=-1,
            batch_size=32,
            learning_rate=0.002,
            early_stopping=False,
            rollback=False,
            precision="32-true",
            accelerator=accelerator,
            strategy="auto",
            devices=1,
            deterministic=True,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        origins = frame(test, test_promotion, hidden=HORIZON, known=bool(known))
        output = model.eval().predict(origins, batch_size=64)["predictions"].struct.field("series").to_list()
        predicted[name] = np.array([[row["y"]["content"] for row in record[-HORIZON:]] for record in output])
    error = {name: np.abs(value - truth) / scale for name, value in predicted.items()}
    return {
        "seed": seed,
        "origins": len(truth),
        "promotion_rows": int(promoted.sum()),
        "finite": all(bool(np.isfinite(value).all()) for value in predicted.values()),
        "error": {name: float(value.mean()) for name, value in error.items()},
        "promotion_error": {name: float(value[promoted].mean()) for name, value in error.items()},
        "plain_error": {name: float(value[~promoted].mean()) for name, value in error.items()},
    }


@experiment("P136", seed=13601)
def run(seed, steps, accelerator):
    trials = [trial(seed=seed + 10 * i, steps=steps, accelerator=accelerator) for i in range(3)]
    names = trials[0]["error"]
    mean = {name: float(np.mean([t["error"][name] for t in trials])) for name in names}
    promotion = {name: float(np.mean([t["promotion_error"][name] for t in trials])) for name in names}
    metrics = {
        "trials": trials,
        **{f"{name}_error": value for name, value in mean.items()},
        **{f"{name}_promotion_error": value for name, value in promotion.items()},
    }
    return metrics, {
        "Every arm returns finite forecasts": all(t["finite"] for t in trials),
        "Known promotions cut the forecast error by at least a third": mean["known"] < (2 / 3) * mean["hidden"],
        "Known promotions beat the seasonal naive forecast": mean["known"] < mean["seasonal"],
        "Known promotions halve the error on promotion rows": promotion["known"] < 0.5 * promotion["hidden"],
    }


def plot(bundle, spec):
    """Show the error of every method on all forecast rows and on promotion rows."""
    import matplotlib.pyplot as plt
    import numpy as np

    trials = bundle.record["metrics"]["trials"]
    names = {"known": "Known promotions", "hidden": "Hidden promotions", "seasonal": "Seasonal naive"}
    groups = {"error": "All forecast rows", "promotion_error": "Promotion rows", "plain_error": "Other rows"}
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    width = 0.8 / len(names)
    for index, (key, label) in enumerate(names.items()):
        values = [np.mean([t[group][key] for t in trials]) for group in groups]
        ax.bar(np.arange(len(groups)) + index * width, values, width, label=label)
    ax.set_xticks(np.arange(len(groups)) + width * (len(names) - 1) / 2, list(groups.values()))
    ax.set(ylabel="Normalized mean absolute error")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(fontsize=8)
    return fig, "Bars average the same held-out origins over every seed.", {}


if __name__ == "__main__":
    report(run)
