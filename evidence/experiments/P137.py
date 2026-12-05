# %% [markdown]
# ---
# title: Does the default Conv depth see the start of a long history?
# description: Forecast rows whose level is set by a marker at the start of a 336-row history, with the default Conv depth that covers the history and a shallow Conv that does not.
# evidence-group: Time series
# evidence-readout:
# - {label: Default depth, metric: [default_error], format: error}
# - {label: Four blocks, metric: [shallow_error], format: error}
# - {label: Mean forecast, metric: [mean_error], format: error}
# evidence-review:
#   question: Does a chronological branch whose Conv depth is left to its default reach information at the start of its history?
#   modeling: Each series opens with 48 rows around a level of +1.5 or -1.5, then 288 rows of zero-mean noise. The six future rows return to the opening level, so only a model that reads the opening rows can forecast them. Every arm reads 336 rows and forecasts the next six values.
#   comparison:
#     kind: Controlled comparison
#     metric: Normalized mean absolute error
#     conditions:
#     - {label: Default depth, path: [default_error], format: number}
#     - {label: Four blocks, path: [shallow_error], format: number}
#     - {label: Mean forecast, path: [mean_error], format: number}
#     definition: Mean absolute error over the six forecast rows of every held-out origin, divided by the training standard deviation of y, averaged over seeds.
#     direction: Lower error indicates a more accurate forecast.
#   note: Both arms share the branch, budget, training series and held-out origins; only the Conv depth changes.
# evidence-plot:
#   renderer: plot
#   focus: Does the default depth reach the opening level that four blocks cannot see?
#   comparison: Score both arms and the mean forecast on the same held-out origins for each seed.
#   limit: One marker of fixed size at a fixed position; the noise between it and the forecast is Gaussian.
# evidence-cost:
#   candidate: 520
# ---
#
# ## Example
#
# The first 48 rows sit near +1.5, the next 288 rows are noise around zero, and
# the six future rows return to +1.5.
#
# ```yaml
# history: [1.4, 1.7, 1.5, ..., 0.3, -0.9, 0.1]   # 336 rows
# future: [null, null, null, null, null, null]
# ```
#
# ## Comparison
#
# Two chronological branches learn the same forecast. The default leaves
# `n_blocks` unset, so the branch takes the fewest blocks whose receptive field
# covers its 342 rows: seven blocks, which see 509 rows. The shallow arm sets
# `rf.Conv(n_blocks=4)`, which sees 61 rows and cannot reach the opening rows from
# the forecast. Predicting the training mean needs no model.
#
# ## Result
#
# The default depth must recover the opening level, and the shallow Conv must stay
# near the error of the mean forecast.
#
# ## Method
#
# Draw 1,024 training, 128 validation and 256 test series per seed. Train each arm
# for 300 AdamW updates at learning rate 0.002 and batch size 32 on each of three
# seeds.
#
# %%
# /// script
# requires-python = ">=3.12"
# dependencies = ["lightning", "matplotlib>=3.10", "numpy", "polars", "pyyaml>=6", "relflow>=0.7.0", "torch"]
#
# [tool.relflow.evidence]
# capability = "structure"
# types = ["Number"]
# conditions = ["limited-information", "noise"]
# ///

"""Compare the default Conv depth with a shallow Conv on a forecast that needs the start of the history."""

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

LENGTH = 336
HORIZON = 6
OPENING = 48
LEVEL = 1.5
STEPS = 300
ARMS = {"default": rf.Conv, "shallow": lambda: rf.Conv(n_blocks=4)}


class Series(rf.Branch):
    y = rf.Number


def records(seed: int, count: int) -> Iterator[np.ndarray]:
    """Yield series with an opening level, zero-mean noise, then future rows at the opening level."""
    rng = np.random.default_rng(seed)
    level = LEVEL * rng.choice((-1.0, 1.0), size=(count, 1))
    values = rng.normal(size=(count, LENGTH + HORIZON))
    values[:, :OPENING] = level + rng.normal(scale=0.2, size=(count, OPENING))
    values[:, LENGTH:] = level + rng.normal(scale=0.2, size=(count, HORIZON))
    yield from values


def series(*, seed: int, count: int) -> np.ndarray:
    return np.stack(list(records(seed, count)))


def frame(values: np.ndarray, *, hidden: int) -> pl.DataFrame:
    future = values.shape[1] - hidden
    return pl.DataFrame(
        {"series": [[{"y": None if i >= future else float(v)} for i, v in enumerate(record)] for record in values]}
    )


def trial(seed: int, steps: int | None, accelerator: str) -> dict:
    train = series(seed=seed + 1, count=1024)
    val = series(seed=seed + 2, count=128)
    test = series(seed=seed + 3, count=256)
    scale = float(train.std())
    truth = test[:, LENGTH:]
    predicted = {"mean": np.full_like(truth, float(train[:, LENGTH:].mean()))}
    blocks = {}
    for name, mixer in ARMS.items():
        lit.seed_everything(seed, workers=True)

        class Forecaster(rf.Model):
            series = Series.chronological(length=LENGTH, task=rf.forecast(horizon=HORIZON, targets="y"), mixer=mixer())

        model = Forecaster(preset=CONTROL.name, d_model=32)
        blocks[name] = model.schema.branches["/series"].mixer.n_blocks
        model.fit(
            rf.PolarsDataModule(
                train=frame(train, hidden=0),
                validate=frame(val, hidden=0),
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
        output = model.eval().predict(frame(test, hidden=HORIZON), batch_size=64)
        rows = output["predictions"].struct.field("series").to_list()
        predicted[name] = np.array([[row["y"]["content"] for row in record[-HORIZON:]] for record in rows])
    return {
        "seed": seed,
        "blocks": blocks,
        "finite": all(bool(np.isfinite(value).all()) for value in predicted.values()),
        "error": {name: float(np.abs(value - truth).mean() / scale) for name, value in predicted.items()},
    }


@experiment("P137", seed=13701)
def run(seed, steps, accelerator):
    trials = [trial(seed=seed + 10 * i, steps=steps, accelerator=accelerator) for i in range(3)]
    mean = {name: float(np.mean([t["error"][name] for t in trials])) for name in trials[0]["error"]}
    metrics = {"trials": trials, **{f"{name}_error": value for name, value in mean.items()}}
    return metrics, {
        "The default depth covers the whole history": all(
            t["blocks"] == {"default": 7, "shallow": 4} and t["finite"] for t in trials
        ),
        "The default depth recovers the opening level": mean["default"] < 0.5 * mean["mean"],
        "Four blocks stay near the mean forecast": mean["shallow"] > 0.8 * mean["mean"],
    }


def plot(bundle, spec):
    """Show the error of both arms and the mean forecast on every seed."""
    import matplotlib.pyplot as plt

    from evidence.diagnostics.plots import dots

    trials = bundle.record["metrics"]["trials"]
    names = {"default": "Default depth (7 blocks)", "shallow": "Four blocks", "mean": "Mean forecast"}
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    dots(
        ax,
        [f"Seed {t['seed']}" for t in trials],
        {label: [t["error"][key] for t in trials] for key, label in names.items()},
        xlabel="Normalized mean absolute error",
    )
    return fig, "Every arm scores the same held-out origins.", {}


if __name__ == "__main__":
    report(run)
