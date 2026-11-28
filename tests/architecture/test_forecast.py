"""Forecasting trains and predicts the most recent rows of a branch without reading them."""

import numpy as np
import polars as pl
import pytest
from lightning.pytorch import seed_everything

import relflow as rf

LENGTH = 8
HORIZON = 2
SCHEMA = {"h": pl.List(pl.Struct({"t": pl.Int64, "y": pl.Float64, "x": pl.Float64, "k": pl.Float64}))}

BRANCHES = {
    "chronological": lambda task: rf.Branch.chronological(
        length=LENGTH, task=task, y=rf.Number, x=rf.Number, k=rf.Number, t=rf.Index
    ),
    "indexed": lambda task: rf.Branch(
        length=LENGTH, overflow="tail", task=task, y=rf.Number, x=rf.Number, k=rf.Number, t=rf.Index
    ),
}


def frame(count: int = LENGTH + HORIZON, *, future: int = 0, x: float = 0.0, k: float = 1.0) -> pl.DataFrame:
    rows = [
        {
            "t": index,
            "y": None if index >= count - future else float(index % 3),
            "x": float(index) + x,
            "k": k + (index >= count - future) * x,
        }
        for index in range(count)
    ]
    return pl.DataFrame({"h": [rows, rows]}, schema=SCHEMA)


def build(kind: str) -> rf.Model:
    seed_everything(0, workers=True)
    task = rf.forecast(horizon=HORIZON, targets="y", known="k")
    return rf.Model(d_model=16, n_layers=1, n_heads=4, h=BRANCHES[kind](task)).eval()


def readout(model: rf.Model, source: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    rows = model.predict(source)["predictions"].struct.field("h").to_list()
    content = np.array([[row["y"]["content"] for row in record] for record in rows], dtype=float)
    inferred = np.array([[row["y"]["inferred"] for row in record] for record in rows], dtype=bool)
    return content, inferred


@pytest.mark.integration
@pytest.mark.parametrize("kind", list(BRANCHES))
def test_fit_then_predict_marks_only_the_future_rows(kind):
    model = build(kind)
    datamodule = rf.PolarsDataModule(
        model=model,
        train=frame(),
        validate=frame(),
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    model.fit(
        datamodule,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        accelerator="cpu",
        enable_progress_bar=False,
        logger=False,
        rollback=False,
        early_stopping=False,
    )
    content, inferred = readout(model.eval(), frame(future=HORIZON))
    assert content.shape == inferred.shape == (2, LENGTH + HORIZON)
    assert inferred.tolist() == [[False] * LENGTH + [True] * HORIZON] * 2
    assert np.isfinite(content).all()


@pytest.mark.parametrize("kind", list(BRANCHES))
def test_hidden_covariates_of_the_future_rows_never_reach_a_prediction(kind):
    model = build(kind)
    base, _ = readout(model, frame(future=HORIZON))
    changed = frame(future=HORIZON)
    rows = changed["h"].to_list()
    for record in rows:
        record[-1]["x"] = 1e6
    shifted, _ = readout(model, pl.DataFrame({"h": rows}, schema=SCHEMA))
    np.testing.assert_allclose(shifted, base)


@pytest.mark.parametrize("kind", list(BRANCHES))
def test_known_covariates_of_the_future_rows_are_visible(kind):
    model = build(kind)
    base, _ = readout(model, frame(future=HORIZON))
    rows = frame(future=HORIZON)["h"].to_list()
    for record in rows:
        record[-1]["k"] = 50.0
    shifted, _ = readout(model, pl.DataFrame({"h": rows}, schema=SCHEMA))
    assert not np.allclose(shifted[:, -1], base[:, -1])


@pytest.mark.parametrize("kind", list(BRANCHES))
def test_encoding_a_history_without_future_rows_succeeds(kind):
    build(kind).encode(frame())


def test_prediction_without_future_rows_forecasts_nothing():
    _, inferred = readout(build("chronological"), frame())
    assert not inferred.any()
