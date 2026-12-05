# %% [markdown]
# ---
# title: Does contrastive pretraining of a chronological branch help a small labeled task?
# description: Pretrain one encoder with contrast or span reconstruction on unlabeled series, then classify the regime of a series from few labels, against scratch arms with the same and the total budget.
# evidence-group: Time series
# evidence-readout:
# - {label: Contrast, metric: [contrast_accuracy], format: percent}
# - {label: Reconstruction, metric: [reconstruct_accuracy], format: percent}
# - {label: From scratch, metric: [scratch_accuracy], format: percent}
# evidence-review:
#   question: Given the same encoder and pretraining budget, does contrast or span reconstruction transfer better to a small labeled classification task than training from scratch?
#   modeling: Each series is a noisy cycle whose length of 10, 12 or 14 rows names its regime. The same bidirectional chronological branch is pretrained without labels, then a regime label is added and the model is fine-tuned on 48 labeled series.
#   comparison:
#     kind: Controlled comparison
#     metric: Test accuracy
#     conditions:
#     - {label: Contrast, path: [contrast_accuracy], format: percent}
#     - {label: Reconstruction, path: [reconstruct_accuracy], format: percent}
#     - {label: From scratch, path: [scratch_accuracy], format: percent}
#     definition: Fraction of 600 held-out series whose regime is predicted correctly, averaged over seeds.
#     direction: Higher accuracy indicates a more useful encoder.
#   note: All arms share the encoder, the fine-tuning data, the fine-tuning budget and the test series.
# evidence-plot:
#   renderer: plot
#   focus: Does either pretraining objective beat the same budget of fine-tuning from scratch?
#   comparison: Score every arm on the same held-out series for each seed.
#   limit: The regimes differ only in cycle length and the noise is Gaussian.
# ---
#
# ## Example
#
# A series of 48 rows following a cycle of 12 rows plus noise belongs to the
# middle regime.
#
# ```yaml
# series: [{y: 0.7}, {y: 1.1}, {y: 0.9}, ...]   # 48 rows
# regime: "12"
# ```
#
# ## Comparison
#
# Four arms share one encoder. The first is pretrained with a contrastive
# objective on crops of each series. The second is pretrained by reconstructing
# runs of rows. The third starts untrained and fine-tunes for the same number of
# updates as the first two. The fourth starts untrained and fine-tunes for the
# pretraining and fine-tuning updates together, so no arm has a larger budget
# than the scratch control. Pretraining uses the same unlabeled series and update
# count for both objectives. The cycles of 10, 12 and 14 rows are close and the
# noise is as large as the cycle, so the task is not solved by every arm.
#
# ## Result
#
# The best arm must classify above chance, and a pretrained arm must beat the
# scratch arm of the same fine-tuning budget by at least ten points. The other
# measurements are reported without a gate, because the question is a comparison.
#
# ## Method
#
# Draw 2,048 unlabeled series, 48 labeled training series, 96 validation series
# and 600 test series per seed. Pretrain for 300 AdamW updates, then fine-tune
# for 100 updates at batch size 32 and learning rate 0.002 on each of three seeds.
#
# %%
# /// script
# requires-python = ">=3.12"
# dependencies = ["lightning", "matplotlib>=3.10", "numpy", "polars", "pyyaml>=6", "relflow>=0.7.0", "torch"]
#
# [tool.relflow.evidence]
# capability = "training"
# types = ["Number", "Category"]
# conditions = ["transfer", "objectives", "limited-information"]
# ///

"""Compare contrastive and reconstruction pretraining against training from scratch."""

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
PERIODS = (10, 12, 14)
PRETRAIN_STEPS = 300
TUNE_STEPS = 100
LABELED = 48
NOISE = 1.0


class Arm(StrEnum):
    contrast = "contrast"
    reconstruct = "reconstruct"
    scratch = "scratch"
    scratch_long = "scratch_long"


PRETEXT: dict[Arm, Callable[[], rf.Task]] = {
    Arm.contrast: lambda: rf.contrast(width=32, overlap=0.5, mask=0.3),
    Arm.reconstruct: lambda: rf.reconstruct(rate=0.3, span=4),
}


class Series(rf.Branch):
    y = rf.Number


def build(*, task: rf.Task | None) -> rf.Model:
    """Declare the shared encoder: a bidirectional Conv branch of ordered rows, so a whole record can be classified.

    A plain branch is bidirectional and keeps its latest rows, and the Conv mixer reads one token per row.
    """

    class Encoder(rf.Model):
        series = Series(length=LENGTH, mixer=rf.Conv(n_blocks=4), task=task)

    return Encoder(preset=CONTROL.name, d_model=32)


def records(seed: int, count: int) -> Iterator[tuple[np.ndarray, int]]:
    """Yield ``count`` noisy cycles and the index of their period, cycling through the regimes."""
    rng = np.random.default_rng(seed)
    t = np.arange(LENGTH)
    for i in range(count):
        regime = i % len(PERIODS)
        phase = rng.uniform(0, 2 * np.pi)
        yield np.sin(2 * np.pi * t / PERIODS[regime] + phase) + rng.normal(scale=NOISE, size=LENGTH), regime


def series(*, seed: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    values, regime = zip(*records(seed, count), strict=True)
    return np.stack(values), np.array(regime)


def frame(values: np.ndarray, regime: np.ndarray | None = None) -> pl.DataFrame:
    columns = {"series": [[{"y": float(v)} for v in record] for record in values]}
    if regime is not None:
        columns["regime"] = [str(PERIODS[r]) for r in regime]
    return pl.DataFrame(columns)


def fit(
    model: rf.Model, *, train: pl.DataFrame, validate: pl.DataFrame, seed: int, steps: int, accelerator: str
) -> None:
    data = rf.PolarsDataModule(
        train=train,
        validate=validate,
        seed=seed,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    model.fit(
        data,
        max_steps=steps,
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


def accuracy(model: rf.Model, test: pl.DataFrame) -> float:
    result = model.eval().predict(test, batch_size=128)["predictions"].struct.field("regime")
    return float(np.mean(result.struct.field("content").struct.field("value").to_numpy() == test["regime"].to_numpy()))


def trial(seed: int, steps: int | None, accelerator: str) -> dict:
    unlabeled, _ = series(seed=seed + 1, count=2048)
    tune, tune_regime = series(seed=seed + 2, count=LABELED)
    val, val_regime = series(seed=seed + 3, count=96)
    test, test_regime = series(seed=seed + 4, count=600)
    pretrain_steps = PRETRAIN_STEPS if steps is None else min(steps, PRETRAIN_STEPS)
    tune_steps = TUNE_STEPS if steps is None else min(steps, TUNE_STEPS)
    # The long scratch arm spends the pretraining and fine-tuning updates of the other arms on the labels alone.
    budgets = {arm: tune_steps for arm in Arm} | {Arm.scratch_long: pretrain_steps + tune_steps}
    scores = {}
    for arm in Arm:
        lit.seed_everything(seed, workers=True)
        model = build(task=PRETEXT[arm]() if arm in PRETEXT else None)
        if arm in PRETEXT:
            fit(
                model,
                train=frame(unlabeled),
                validate=frame(val),
                seed=seed,
                steps=pretrain_steps,
                accelerator=accelerator,
            )
            model.update(rf.where("address") == rf.Address("series"), task=None)
        model.extend(rf.where("address") == rf.Address(), regime=rf.Category(predict=True))
        fit(
            model,
            train=frame(tune, tune_regime),
            validate=frame(val, val_regime),
            seed=seed,
            steps=budgets[arm],
            accelerator=accelerator,
        )
        scores[str(arm)] = accuracy(model, frame(test, test_regime))
    return {"seed": seed, "test": len(test_regime), "accuracy": scores}


@experiment("P134", seed=13401)
def run(seed, steps, accelerator):
    trials = [trial(seed=seed + 10 * i, steps=steps, accelerator=accelerator) for i in range(3)]
    mean = {arm: float(np.mean([t["accuracy"][arm] for t in trials])) for arm in trials[0]["accuracy"]}
    metrics = {"trials": trials, **{f"{arm}_accuracy": value for arm, value in mean.items()}}
    return metrics, {
        "The best arm classifies above chance": max(mean.values()) > 1 / len(PERIODS) + 0.1,
        "A pretrained arm matches the scratch arm of the same fine-tuning budget": max(
            mean["contrast"], mean["reconstruct"]
        )
        >= mean["scratch"],
        "A pretrained arm beats the scratch arm of the same fine-tuning budget by ten points": max(
            mean["contrast"], mean["reconstruct"]
        )
        >= mean["scratch"] + 0.1,
    }


def plot(bundle, spec):
    """Show the test accuracy of every arm on every seed."""
    import matplotlib.pyplot as plt

    from evidence.diagnostics.plots import dots

    trials = bundle.record["metrics"]["trials"]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    dots(
        ax,
        [f"Seed {t['seed']}" for t in trials],
        {arm.replace("_", " ").capitalize(): [t["accuracy"][arm] for t in trials] for arm in trials[0]["accuracy"]},
        xlabel="Test accuracy",
        reference=(1 / 3, "Chance"),
        percent=True,
    )
    return fig, "Every arm fine-tunes on the same labeled series and scores the same held-out series.", {}


if __name__ == "__main__":
    report(run)
