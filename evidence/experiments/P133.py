# %% [markdown]
# ---
# title: Which branch design forecasts the next rows of a seasonal series?
# description: Forecast six future rows from identical origins with a convolutional step branch, an attention step branch, an indexed leaf branch, an unmixed control and two naive baselines.
# evidence-group: Time series
# evidence-readout:
# - {label: Conv steps, metric: [conv_error], format: error}
# - {label: Seasonal naive, metric: [seasonal_error], format: error}
# evidence-review:
#   question: Does a chronological branch with one token per row forecast better than naive baselines, and how do attention and indexed leaf tokens compare on the same origins?
#   modeling: Each series adds a level, a linear trend, a seasonal cycle of twelve rows with a random phase, and noise. Every arm reads 48 rows and predicts the next six values of the same leaf. The target rows are hidden from the model and never supplied.
#   comparison:
#     kind: Controlled comparison
#     metric: Normalized mean absolute error
#     conditions:
#     - {label: Conv steps, path: [conv_error], format: number}
#     - {label: Attention steps, path: [attention_error], format: number}
#     - {label: Indexed leaves, path: [indexed_error], format: number}
#     - {label: Unmixed rows, path: [unmixed_error], format: number}
#     - {label: Seasonal naive, path: [seasonal_error], format: number}
#     - {label: Last value, path: [last_error], format: number}
#     definition: Mean absolute error over the six forecast rows of every held-out origin, divided by the training standard deviation of the series. The summary is the mean over seeds.
#     direction: Lower error indicates a more accurate forecast.
#   note: All six methods score the same origins, targets, horizon and metric.
# evidence-plot:
#   renderer: plot
#   focus: How does the error of each method grow with the forecast step?
#   comparison: Score every method on the same held-out origins and report the error at each of the six steps.
#   limit: The synthetic seasons repeat exactly and the trend is linear.
# ---
#
# ## Example
#
# A series with a seasonal cycle of twelve rows and a rising trend. The six
# values after the last visible row are the answers.
#
# ```yaml
# history: [0.8, 1.3, 1.6, 1.5, 1.1, ...]   # 48 rows
# future: [null, null, null, null, null, null]
# ```
#
# ## Comparison
#
# Six methods forecast the same origins. A chronological branch with a dilated
# convolution mixes one token per row. A second branch keeps one token per row
# and mixes with step attention. A third is an ordinary branch with an index and
# one token per leaf. A fourth keeps one token per row with `mixer=None`, so each
# future row sees only itself: the control removes the history. The last value
# and the value one season earlier need no training.
#
# ## Result
#
# The convolutional branch must beat the seasonal naive forecast, the stronger baseline on a seasonal series, and
# every learned arm with a history must beat the last value. Mixing rows must at least halve the error of the
# unmixed control. Every learned arm must return finite forecasts for exactly the hidden rows. The attention branch
# is compared with seasonal naive without a gate.
#
# ## Method
#
# Draw 2,048 training, 256 validation and 512 test series per seed. Train each
# arm for 400 AdamW updates at learning rate 0.002 and batch size 32 on each of
# three seeds. Use the same forecast task and the same held-out origins for every arm.
#
# %%
# /// script
# requires-python = ">=3.12"
# dependencies = ["lightning", "matplotlib>=3.10", "numpy", "polars", "pyyaml>=6", "relflow>=0.7.0", "torch"]
#
# [tool.relflow.evidence]
# capability = "training"
# types = ["Number"]
# conditions = ["limited-information", "objectives"]
# ///

"""Compare branch designs and naive baselines on identical forecast origins."""

import sys
from collections.abc import Callable, Iterator
from enum import StrEnum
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


class Arm(StrEnum):
    conv = "conv"
    attention = "attention"
    indexed = "indexed"
    unmixed = "unmixed"


class Series(rf.Branch):
    y = rf.Number


class Indexed(rf.Branch):
    t = rf.Index
    y = rf.Number


def branch(arm: Arm) -> rf.Branch:
    """Declare the branch of one arm; every arm forecasts the same leaf."""
    task = rf.forecast(horizon=HORIZON, targets="y")
    designs: dict[Arm, Callable[[], rf.Branch]] = {
        Arm.conv: lambda: Series.chronological(length=LENGTH, task=task, mixer=rf.Conv(n_blocks=4)),
        Arm.attention: lambda: Series.chronological(length=LENGTH, task=task, mixer=rf.Transformer()),
        Arm.indexed: lambda: Indexed(length=LENGTH, overflow="tail", task=task),
        Arm.unmixed: lambda: Series.chronological(length=LENGTH, task=task, mixer=None),
    }
    return designs[arm]()


def records(seed: int, count: int) -> Iterator[np.ndarray]:
    """Yield ``count`` series of ``LENGTH + HORIZON`` rows."""
    rng = np.random.default_rng(seed)
    t = np.arange(LENGTH + HORIZON)
    for _ in range(count):
        level, slope, amplitude = rng.normal(), rng.uniform(-0.03, 0.03), rng.uniform(0.5, 1.5)
        cycle = amplitude * np.sin(2 * np.pi * t / SEASON + rng.uniform(0, 2 * np.pi))
        yield level + slope * t + cycle + rng.normal(scale=0.1, size=t.size)


def series(*, seed: int, count: int) -> np.ndarray:
    return np.stack(list(records(seed, count)))


def frame(values: np.ndarray, *, hidden: int) -> pl.DataFrame:
    """Build records whose final ``hidden`` rows are future rows without a target."""
    t = np.arange(values.shape[1])
    rows = [
        [{"t": int(i), "y": None if i >= len(record) - hidden else float(v)} for i, v in zip(t, record, strict=True)]
        for record in values
    ]
    return pl.DataFrame({"series": rows})


def forecasts(model: rf.Model, source: pl.DataFrame) -> np.ndarray:
    rows = model.predict(source, batch_size=64)["predictions"].struct.field("series").to_list()
    return np.array([[row["y"]["content"] for row in record[-HORIZON:]] for record in rows], dtype=float)


def trial(seed: int, steps: int | None, accelerator: str) -> dict:
    train = series(seed=seed + 1, count=2048)
    val = series(seed=seed + 2, count=256)
    test = series(seed=seed + 3, count=512)
    scale = float(train.std())
    truth = test[:, LENGTH:]
    history = test[:, :LENGTH]
    origins = frame(test, hidden=HORIZON)
    predicted = {
        "last": np.repeat(history[:, -1:], HORIZON, axis=1),
        "seasonal": history[:, LENGTH - SEASON : LENGTH - SEASON + HORIZON],
    }
    for arm in Arm:
        lit.seed_everything(seed, workers=True)

        class Forecaster(rf.Model):
            series = branch(arm)

        model = Forecaster(preset=CONTROL.name, d_model=32)
        data = rf.PolarsDataModule(
            train=frame(train, hidden=0),
            validate=frame(val, hidden=0),
            seed=seed,
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
        )
        model.fit(
            data,
            max_steps=400 if steps is None else min(steps, 400),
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
        predicted[str(arm)] = forecasts(model.eval(), origins)
    steps_error = {name: (np.abs(value - truth).mean(axis=0) / scale).tolist() for name, value in predicted.items()}
    return {
        "seed": seed,
        "origins": len(truth),
        "shapes": sorted({value.shape for value in predicted.values()}),
        "finite": all(bool(np.isfinite(value).all()) for value in predicted.values()),
        "error": {name: float(np.mean(value)) for name, value in steps_error.items()},
        "step_error": steps_error,
    }


@experiment("P133", seed=13301)
def run(seed, steps, accelerator):
    trials = [trial(seed=seed + 10 * i, steps=steps, accelerator=accelerator) for i in range(3)]
    mean = {name: float(np.mean([t["error"][name] for t in trials])) for name in trials[0]["error"]}
    metrics = {
        "trials": trials,
        **{f"{name}_error": value for name, value in mean.items()},
    }
    return metrics, {
        "Every method forecasts the same origins and rows": all(
            t["shapes"] == [(t["origins"], HORIZON)] and t["finite"] for t in trials
        ),
        "The convolutional step branch beats the seasonal naive forecast": mean["conv"] < mean["seasonal"],
        "Every learned arm with a history beats the last value": all(
            mean[arm] < mean["last"] for arm in ("conv", "attention", "indexed")
        ),
        "Mixing rows at least halves the error of the unmixed control": max(mean["conv"], mean["attention"])
        < 0.5 * mean["unmixed"],
    }


def plot(bundle, spec):
    """Show the error of every method at each forecast step."""
    import matplotlib.pyplot as plt
    import numpy as np

    trials = bundle.record["metrics"]["trials"]
    names = {
        "conv": "Conv steps",
        "attention": "Attention steps",
        "indexed": "Indexed leaves",
        "unmixed": "Unmixed rows",
        "seasonal": "Seasonal naive",
        "last": "Last value",
    }
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for key, label in names.items():
        curve = np.mean([t["step_error"][key] for t in trials], axis=0)
        ax.plot(range(1, len(curve) + 1), curve, marker="o", label=label)
    ax.set(xlabel="Forecast step", ylabel="Normalized mean absolute error")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8)
    return fig, "Each curve averages the same held-out origins over every seed.", {}


if __name__ == "__main__":
    report(run)
