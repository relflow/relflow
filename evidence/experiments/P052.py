# %% [markdown]
# ---
# title: Can each item choose which value to hide?
# description: Use an item’s selected flag to hide its value and predict it from x.
# evidence-readout:
# - label: Correct visible x
#   metric:
#   - nrmse
#   format: error
# - label: Shuffled visible x
#   metric:
#   - corrupted_context_nrmse
#   format: error
# evidence-group: Masking
# evidence-review:
#   question: Can each item choose which value to hide?
#   modeling: Generate bags of items with x and value = 2x + 0.3. An item-level Boolean selector hides some values
#     and requests their reconstruction. Score only selected real items, comparing their original x values with independently
#     shuffled context.
#   comparison:
#     kind: Controlled comparison
#     metric: Normalized RMSE
#     conditions:
#     - label: Shuffled visible x
#       path:
#       - corrupted_context_nrmse
#       format: number
#     - label: Correct visible x
#       path:
#       - nrmse
#       format: number
#     definition: Root mean squared error divided by the reference scale defined in this experiment. Zero is exact;
#       one equals that reference scale.
#     direction: Lower error is better
#   note: Selectors must also match training objectives and output flags exactly, including unselected and padded
#     positions.
# evidence-plot:
#   target: items/value
#   focus: Does query masking hide exactly the selected target coordinates?
#   comparison: Compare selected coordinates with context corruption and hidden-value poisoning.
#   limit: The inferred flags and coordinate positions remain part of the evidence.
#   renderer: plot
# evidence-cost:
#   baseline: 24
#   candidate: 23
# ---
#
# ## Example
#
# Each real item has its own visible `x` and a Boolean `selected` flag. The target formula is `value = 2x +
# 0.3`, so the first illustrated item needs `1.1`; the second already contains `-0.1` and is not selected
# for reconstruction. The flag applies at the item's coordinate, not to every value in the list. Generated
# lists contain one to four items and always select at least one real item.
#
# ```yaml
# items:
#   - {x: 0.4, value: 1.1, selected: true}
#   - {x: -0.2, value: -0.1, selected: false}
# ```
#
# value is hidden and scored only where selected is true; the other item remains visible.
#
# ## Comparison
#
# Only selected coordinates contribute to the reconstruction score. The intervention replaces their hidden
# stored values with a large constant; predictions should stay unchanged if those values were truly excluded
# from the encoder. Independently redrawing visible `x` breaks its relationship with the retained target
# values and should increase error. Additional audits compare prediction and training-selection flags with
# the item selectors, including absent positions in the bounded representation.
#
# Score only selected real items. Change their hidden values to check they cannot leak into predictions, and replace visible x with independent draws to remove its signal.
#
# ## Result
#
# Normalized RMSE is calculated over selected real items against their training-mean reference, rather than
# averaging visible values and padding into the score. The public prediction output contains real collection
# items without cap padding; internal selection checks ensure nonexistent items are not treated as targets.
# A good result supports aligned reconstruction from local context. It does not show that the model can find
# the relevant value in an unrelated collection or infer the selection policy itself.
#
# The selected run reconstructs the chosen real items and excludes absent positions from selection. This tests aligned local reconstruction, rather than retrieval across unrelated lists.
#
# ## Method
#
# ### Data and model
#
# Each independent bag contains one to four items. Item-local `x` is uniform on
# `[-1, 1]`, and `value = 2*x + 0.3`. Independent Boolean selectors hide roughly
# half the values, with at least one selected per bag. Entire bags are split
# into 2,048 training, 256 validation, and 1,024 test observations.
#
# ### Training and controls
#
# The frozen `evidence-control-v1` policy supplies the
# architecture defaults; the items branch keeps `reduction=None` to retain
# its coordinate slots. The preprocessor puts each value in visible context or
# in a supervised answer slot according to the selector. Both retain the item position.
#
# Fit for 400 AdamW updates at learning rate 0.002. The primary gate is selected
# coordinate nRMSE below 0.25, relative to the selected training-label mean.
# Replacing visible `x` with independent samples must push nRMSE above 0.85.
# Replacing only hidden `value` inputs must change predictions by less than
# 1e-5. Encoded training masks and output `inferred` flags must exactly match
# the selectors, including unselected and padded positions.
#

# %%
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.10",
#     "lightning",
#     "numpy",
#     "polars",
#     "pyarrow",
#     "pyyaml>=6",
#     "relflow>=0.6.0",
#     "torch",
# ]
#
# [tool.relflow.evidence]
# capability = "training"
# types = []
# conditions = ["changed-associations", "hidden-values", "objectives"]
# ///

"""P052: query-selected reconstruction over variable-length repeated records."""

import sys
from collections.abc import Iterator
from functools import partial
from pathlib import Path

# Shared reporting and frozen policies travel with the evidence checkout.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightning.pytorch as lit
import numpy as np
import polars as pl
import pyarrow as pa
import relflow as rf
from policies import CONTROL
from reporting import experiment, report

LENGTH = 4
BUDGET = 400


def records(*, rows: int, seed: int) -> Iterator[dict]:
    rng = np.random.default_rng(seed)
    for _ in range(rows):
        length = int(rng.integers(1, LENGTH + 1))
        values = rng.uniform(-1.0, 1.0, length)
        selected = rng.random(length) < 0.5
        selected[int(rng.integers(length))] = True
        yield {
            "items": [
                {"x": float(value), "value": float(2 * value + 0.3), "selected": bool(chosen)}
                for value, chosen in zip(values, selected, strict=True)
            ]
        }


@rf.preprocess
def prepare(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep observed values and requested answers in their original row slots."""
    row = pl.element()
    value = pl.struct(value=row.struct.field("value"))
    context = pl.when(~row.struct.field("selected")).then(value)
    answer = pl.when(row.struct.field("selected")).then(value)
    slots = pl.struct(x=row.struct.field("x"), context=context, answers=pl.concat_list(answer))
    return frame.with_columns(pl.col("items").list.eval(slots))


class Item(rf.Branch):
    x = rf.Number
    value = rf.Number(query="context.value")
    answers = rf.Branch(length=1, overflow="head", reduction=None, value=rf.Number(objective="mse", predict=True))


class Model(rf.Model):
    items = Item(length=LENGTH, overflow="head", reduction=None)


def build() -> rf.Model:

    model = Model(preset=CONTROL.name)
    return model


def prediction(model: rf.Model, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    output = pl.DataFrame(model.predict(pa.Table.from_pylist(rows), preprocess=prepare))["predictions"].to_list()
    # Evaluation compares real coordinates against fixed-width selector matrices.
    # Public output has no cap padding; absent coordinates receive no score.
    content = np.zeros((len(rows), LENGTH), dtype=np.float64)
    inferred = np.zeros((len(rows), LENGTH), dtype=bool)
    for index, row in enumerate(output):
        values = [item["answers"][0] for item in row["items"]]
        content[index, : len(values)] = [value["value"]["content"] if value else 0.0 for value in values]
        inferred[index, : len(values)] = [bool(value and value["value"]["inferred"]) for value in values]
    return content, inferred


@experiment("P052", seed=5201)
def run(seed: int, steps: int | None, accelerator: str) -> tuple[dict, dict]:
    lit.seed_everything(seed, workers=True)
    model = build()
    data = rf.SyntheticDataModule(
        preprocessor=prepare,
        train=partial(records, rows=2048, seed=seed + 1),
        validate=partial(records, rows=256, seed=seed + 2),
        seed=seed,
    )
    model.fit(
        data,
        batch_size=64,
        learning_rate=0.002,
        early_stopping=False,
        rollback=False,
        precision="32-true",
        strategy="auto",
        accelerator=accelerator,
        devices=1,
        max_epochs=-1,
        max_steps=BUDGET if steps is None else min(steps, BUDGET),
        deterministic=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer = model.trainer
    model.eval()
    train = list(records(rows=2048, seed=seed + 1))
    test = list(records(rows=1024, seed=seed + 3))
    expected = np.asarray(
        [[item["selected"] for item in row["items"]] + [False] * (LENGTH - len(row["items"])) for row in test]
    )
    actual = np.asarray([item["value"] for row in test for item in row["items"] if item["selected"]])
    mean = float(np.mean([item["value"] for row in train for item in row["items"] if item["selected"]]))
    baseline = float(np.sqrt(np.mean((actual - mean) ** 2)))
    content, inferred = prediction(model, test)
    rng = np.random.default_rng(seed + 4)
    corrupted = [{"items": [{**item, "x": float(rng.uniform(-1, 1))} for item in row["items"]]} for row in test]
    poisoned = [
        {"items": [{**item, "value": 1000.0 if item["selected"] else item["value"]} for item in row["items"]]}
        for row in test
    ]
    broken, _ = prediction(model, corrupted)
    replaced, _ = prediction(model, poisoned)
    # Audit labels on an independent model, leaving fitted normalizers frozen.
    fields = build().encode(pa.Table.from_pylist(test), preprocess=prepare, strata="train")
    measured = float(np.sqrt(np.mean((content[expected] - actual) ** 2)))
    metrics = {
        "steps": trainer.global_step,
        "selected_coordinates": int(expected.sum()),
        "rmse": measured,
        "baseline_rmse": baseline,
        "nrmse": measured / baseline,
        "corrupted_context_nrmse": float(np.sqrt(np.mean((broken[expected] - actual) ** 2))) / baseline,
        "hidden_value_drift": float(np.max(np.abs(content[expected] - replaced[expected]))),
    }
    return metrics, {
        "Selected held-out nRMSE below 0.25": metrics["nrmse"] < 0.25,
        "Corrupted context nRMSE above 0.85": metrics["corrupted_context_nrmse"] > 0.85,
        "Hidden values cannot affect predictions": metrics["hidden_value_drift"] < 1e-5,
        "Prediction flags match selectors including padding": bool(np.array_equal(inferred, expected)),
        "Training objectives match selectors including padding": bool(
            np.array_equal(fields["/items/answers/value"].trainable.cpu().numpy().reshape(expected.shape), expected)
        ),
        "Selected coordinates are absent from encoder input": not bool(
            fields["/items/value"].present.cpu().numpy().reshape(expected.shape)[expected].any()
            or fields["/items/answers/value"].present.any()
        ),
    }


def plot(bundle, spec):
    """Render the captured observations for this experiment."""
    from evidence.diagnostics.plots import axes_pair, dots

    m = bundle.record["metrics"]
    fig, axes = axes_pair(width=10, height=4.5)
    dots(
        axes[0],
        ["Visible context intact", "Visible context corrupted"],
        {"Normalized RMSE": [m["nrmse"], m["corrupted_context_nrmse"]]},
        xlabel="Error on the selected hidden coordinates",
        reference=(1, "Constant-guess error"),
    )
    dots(
        axes[1],
        ["Hidden values poisoned"],
        {"Maximum output drift": [m["hidden_value_drift"]]},
        xlabel="Largest change to a selected prediction",
    )
    axes[1].set_title(f"{m['selected_coordinates']:,} selected coordinates")
    return (
        fig,
        "Only the query-selected coordinates are evaluated. Corrupting visible context removes information; changing hidden values tests exclusion from input. Neither control is combined with unselected coordinates.",
        {},
    )


if __name__ == "__main__":
    report(run)
