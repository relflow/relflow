# %% [markdown]
# ---
# title: Can a causal branch learn from the next row?
# description: Store the answer of each row in the input of the following row and check that a causal chronological branch cannot read it while a bidirectional one can, and that the causal branch still reads the previous row.
# evidence-group: Time series
# evidence-readout:
# - {label: Bidirectional, next row, metric: [bidirectional_next_error], format: error}
# - {label: Causal Conv, next row, metric: [causal_conv_next_error], format: error}
# - {label: Causal Conv, previous row, metric: [causal_conv_previous_error], format: error}
# evidence-review:
#   question: Does a causal chronological branch keep every row from reading the rows after it, while still learning from the rows before it?
#   modeling: Each record holds 32 rows with a noise input x and a hidden target y. In the next-row data y is the x of the following row, so only a model that reads later rows can recover it. In the previous-row data y is the x of the preceding row. The y of every row is hidden from the inputs and supervised.
#   comparison:
#     kind: Controlled comparison
#     metric: Normalized root mean squared error
#     conditions:
#     - {label: Bidirectional Conv, next row, path: [bidirectional_next_error], format: number}
#     - {label: Causal Conv, next row, path: [causal_conv_next_error], format: number}
#     - {label: Causal Transformer, next row, path: [causal_transformer_next_error], format: number}
#     - {label: Causal Conv, previous row, path: [causal_conv_previous_error], format: number}
#     definition: Root mean squared error of every scored row of 512 held-out records, divided by the standard deviation of the training targets, averaged over seeds. A model that predicts the mean scores about 1.
#     direction: Lower error means the model recovered the stored value; about 1 means it had no access to it.
#   note: Every arm uses the same branch class, budget and held-out records; only the direction, the mixer and the stored offset change.
# evidence-plot:
#   renderer: plot
#   focus: Which arms recover a value stored one row later or one row earlier?
#   comparison: Score every arm on the same held-out records for each seed.
#   limit: The stored value sits exactly one row away and the inputs are independent noise.
# evidence-cost:
#   candidate: 150
# ---
#
# ## Example
#
# A record of 32 rows. In the next-row data each answer is the input of the row
# after it, so the answer of the first row is the second row's `x`.
#
# ```yaml
# series: [{x: 0.4, y: -1.2}, {x: -1.2, y: 0.7}, {x: 0.7, y: 0.1}, ...]   # 32 rows
# ```
#
# ## Comparison
#
# Four arms train the same branch class. Bidirectional and causal Conv branches
# and a causal Transformer branch learn the next-row data. A causal Conv branch
# learns the previous-row data, which a causal branch may read. Every input is
# independent noise, so nothing in the rows before a row predicts the next row's
# input.
#
# ## Result
#
# The bidirectional branch must recover the next-row answers, both causal
# branches must stay near the error of predicting the mean on them, and the
# causal branch must recover the previous-row answers.
#
# ## Method
#
# Draw 1,024 training, 128 validation and 512 test records per seed and dataset.
# Train each arm for 300 AdamW updates at learning rate 0.002 and batch size 32 on
# each of three seeds. Score every row whose stored value lies inside the record.
#
# %%
# /// script
# requires-python = ">=3.12"
# dependencies = ["lightning", "matplotlib>=3.10", "numpy", "polars", "pyyaml>=6", "relflow>=0.7.0", "torch"]
#
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Number"]
# conditions = ["hidden-values", "limited-information"]
# ///

"""Check that a causal chronological branch cannot read the row after each row."""

import sys
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightning.pytorch as lit
import numpy as np
import polars as pl
import relflow as rf
from policies import CONTROL
from reporting import experiment, report

LENGTH = 32
NOISE = 0.1
STEPS = 300


class Offset(StrEnum):
    next = "next"
    previous = "previous"


ARMS = {
    "bidirectional_next": (Offset.next, rf.Direction.bidirectional, rf.Conv),
    "causal_conv_next": (Offset.next, rf.Direction.causal, rf.Conv),
    "causal_transformer_next": (Offset.next, rf.Direction.causal, rf.Transformer),
    "causal_conv_previous": (Offset.previous, rf.Direction.causal, rf.Conv),
}


class Rows(rf.Branch):
    x = rf.Number
    y = rf.Number(predict=True)


def records(seed: int, count: int, offset: Offset) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield noise inputs and targets stored one row later or one row earlier."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, LENGTH + 2))
    shift = 2 if offset is Offset.next else 0
    y = x[:, shift : shift + LENGTH] + rng.normal(scale=NOISE, size=(count, LENGTH))
    yield from zip(x[:, 1 : LENGTH + 1], y, strict=True)


def split(seed: int, count: int, offset: Offset) -> tuple[np.ndarray, np.ndarray]:
    x, y = zip(*records(seed, count, offset), strict=True)
    return np.stack(x), np.stack(y)


def scored(offset: Offset) -> slice:
    """Rows whose stored value lies inside the record."""
    return slice(0, LENGTH - 1) if offset is Offset.next else slice(1, LENGTH)


def frame(x: np.ndarray, y: np.ndarray | None) -> pl.DataFrame:
    rows = [
        [{"x": float(xv), "y": None if y is None else float(y[i, j])} for j, xv in enumerate(record)]
        for i, record in enumerate(x)
    ]
    return pl.DataFrame({"series": rows})


def trial(seed: int, steps: int | None, accelerator: str) -> dict:
    data = {
        offset: {
            name: split(seed + 10 * index + part, count, offset)
            for part, (name, count) in enumerate((("train", 1024), ("validate", 128), ("test", 512)), start=1)
        }
        for index, offset in enumerate(Offset)
    }
    errors = {}
    for name, (offset, direction, mixer) in ARMS.items():
        lit.seed_everything(seed, workers=True)

        class Model(rf.Model):
            series = Rows.chronological(length=LENGTH, direction=direction, mixer=mixer())

        model = Model(preset=CONTROL.name, d_model=32)
        splits = data[offset]
        model.fit(
            rf.PolarsDataModule(
                train=frame(*splits["train"]),
                validate=frame(*splits["validate"]),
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
        x, y = splits["test"]
        output = model.eval().predict(frame(x, None), batch_size=64)["predictions"].struct.field("series").to_list()
        predicted = np.array([[row["y"]["content"] for row in record] for record in output], dtype=float)
        rows = scored(offset)
        scale = float(splits["train"][1].std())
        errors[name] = float(np.sqrt(np.mean((predicted[:, rows] - y[:, rows]) ** 2)) / scale)
    return {"seed": seed, "error": errors}


@experiment("P135", seed=13501)
def run(seed, steps, accelerator):
    trials = [trial(seed=seed + 100 * i, steps=steps, accelerator=accelerator) for i in range(3)]
    mean = {name: float(np.mean([t["error"][name] for t in trials])) for name in ARMS}
    metrics = {"trials": trials, **{f"{name}_error": value for name, value in mean.items()}}
    return metrics, {
        "A bidirectional branch recovers answers stored in the next row": mean["bidirectional_next"] < 0.35,
        "A causal Conv branch cannot read the next row": mean["causal_conv_next"] > 0.9,
        "A causal Transformer branch cannot read the next row": mean["causal_transformer_next"] > 0.9,
        "A causal branch recovers answers stored in the previous row": mean["causal_conv_previous"] < 0.35,
    }


def plot(bundle, spec):
    """Show the error of every arm on every seed."""
    import matplotlib.pyplot as plt

    from evidence.diagnostics.plots import dots

    trials = bundle.record["metrics"]["trials"]
    names = {
        "bidirectional_next": "Bidirectional Conv, next row",
        "causal_conv_next": "Causal Conv, next row",
        "causal_transformer_next": "Causal Transformer, next row",
        "causal_conv_previous": "Causal Conv, previous row",
    }
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    dots(
        ax,
        [f"Seed {t['seed']}" for t in trials],
        {label: [t["error"][key] for t in trials] for key, label in names.items()},
        xlabel="Normalized RMSE",
        reference=(1.0, "Mean forecast"),
    )
    return fig, "Every arm scores the same held-out records; about 1 means no access to the stored value.", {}


if __name__ == "__main__":
    report(run)
