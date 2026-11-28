"""Steps grain, Conv mixer and causal direction on a branch of ordered rows."""

import datetime as dt
import hashlib

import numpy as np
import polars as pl
import pytest
import torch
from lightning.pytorch import seed_everything

import relflow as rf

LENGTH = 6
START = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
BASE = [[0.1, 0.5, -0.3, 0.8, 0.2, -0.6], [1.0, 0.2, 0.4, -0.1, 0.3, 0.9]]
CHANGED = [[0.1, 0.5, -0.3, 0.8, 9.0, -7.0], [1.0, 0.2, 0.4, -0.1, 9.0, -7.0]]


def frame(values: list[list[float]]) -> pl.DataFrame:
    rows = [[{"a": value, "y": None} for value in row] for row in values]
    return pl.DataFrame({"ett": rows}, schema={"ett": pl.List(pl.Struct({"a": pl.Float64, "y": pl.Float64}))})


def build(**options) -> rf.Model:
    seed_everything(0, workers=True)
    branch = rf.Branch(
        length=LENGTH,
        a=rf.Number,
        y=rf.Number(predict=True),
        **{"grain": rf.Steps(), "reduction": rf.Mean(), **options},
    )
    return rf.Model(d_model=16, n_layers=1, n_heads=4, ett=branch).eval()


def readout(model: rf.Model, values: list[list[float]]) -> np.ndarray:
    rows = model.predict(frame(values))["predictions"].struct.field("ett").to_list()
    return np.array([[row["y"]["content"] for row in record] for record in rows], dtype=float)


@pytest.mark.parametrize("mixer", [rf.Transformer(), rf.Conv(n_blocks=2)], ids=["transformer", "conv"])
def test_causal_rows_ignore_later_rows(mixer):
    model = build(mixer=mixer, direction=rf.Direction.causal)
    first, second = readout(model, BASE), readout(model, CHANGED)
    assert np.array_equal(first[:, :4], second[:, :4])
    assert not np.array_equal(first[:, 4:], second[:, 4:])


@pytest.mark.parametrize("mixer", [rf.Transformer(), rf.Conv(n_blocks=2)], ids=["transformer", "conv"])
def test_bidirectional_rows_see_later_rows(mixer):
    model = build(mixer=mixer, direction=rf.Direction.bidirectional)
    assert not np.array_equal(readout(model, BASE)[:, 0], readout(model, CHANGED)[:, 0])


def test_causal_leaves_grain_ignores_later_rows():
    seed_everything(0, workers=True)
    wide = rf.Branch(length=LENGTH, reduction=None, embed=True, direction=rf.Direction.causal, a=rf.Number, b=rf.Number)
    model = rf.Model(d_model=16, n_layers=1, n_heads=4, ett=wide).eval()
    reps = [
        model.predict(pl.DataFrame({"ett": [[{"a": v, "b": 0.5 * v} for v in row]]}))["representations"].to_list()[0]
        for row in (BASE[0], CHANGED[0])
    ]
    # Tokens are numbered row by row, so the first four rows hold the first eight tokens.
    assert [r["embedding"] for r in reps[0][:8]] == [r["embedding"] for r in reps[1][:8]]
    assert [r["embedding"] for r in reps[0][8:]] != [r["embedding"] for r in reps[1][8:]]


def test_decoder_under_steps_reads_only_its_own_row():
    model = build(attention=None, reduction=None)
    first = readout(model, BASE)
    changed = [list(row) for row in BASE]
    for row in changed:
        row[3] = 5.0
    second = readout(model, changed)
    assert not np.array_equal(first[:, 3], second[:, 3])
    assert np.array_equal(np.delete(first, 3, axis=1), np.delete(second, 3, axis=1))


def test_steps_branch_without_reduction_writes_one_representation_per_row():
    model = rf.Model(
        d_model=8,
        n_layers=1,
        n_heads=2,
        ett=rf.Branch.chronological(length=4, reduction=None, embed=True, x=rf.Number, y=rf.Number),
    )
    rows = [
        {"ett": [{"x": 1.0, "y": 2.0}, {"x": 2.0, "y": 1.0}, {"x": 3.0, "y": 0.0}]},
        {"ett": [{"x": 4.0, "y": 4.0}]},
    ]
    records = model.predict(pl.DataFrame(rows))["representations"].to_list()
    assert [[r["parents"] for r in record] for record in records] == [[[0], [1], [2]], [[0]]]
    assert all(r["output_index"] == 0 and r["path"] == ["ett"] for record in records for r in record)


def test_leaves_branch_without_reduction_keeps_one_representation_per_token():
    model = rf.Model(
        d_model=8, n_layers=1, n_heads=2, ett=rf.Branch(length=4, reduction=None, embed=True, x=rf.Number, y=rf.Number)
    )
    rows = [{"ett": [{"x": 1.0, "y": 2.0}, {"x": 2.0, "y": 1.0}, {"x": 3.0, "y": 0.0}]}]
    first = model.predict(pl.DataFrame(rows))["representations"].to_list()[0]
    assert [r["parents"] for r in first] == [[]] * 6
    assert [r["output_index"] for r in first] == [0, 1, 2, 3, 4, 5]


def test_nested_steps_rows_carry_parent_and_row_ordinals():
    model = rf.Model(
        d_model=8,
        n_layers=1,
        n_heads=2,
        visits=rf.Branch(
            length=2,
            reduction=rf.Mean(),
            ett=rf.Branch.chronological(length=3, reduction=None, embed=True, x=rf.Number),
        ),
    )
    rows = [{"visits": [{"ett": [{"x": 1.0}, {"x": 2.0}]}, {"ett": [{"x": 3.0}]}]}]
    first = model.predict(pl.DataFrame(rows))["representations"].to_list()[0]
    assert [r["parents"] for r in first] == [[0, 0], [0, 1], [1, 0]]


def test_conv_ignores_index_positions_but_the_pool_reads_them():
    def scores(*, hours: list[int]) -> np.ndarray:
        seed_everything(0, workers=True)
        model = rf.Model(
            d_model=16,
            n_layers=1,
            n_heads=2,
            events=rf.Branch.chronological(
                length=4, direction=rf.Direction.bidirectional, at=rf.Index(granularity="hours"), amount=rf.Number
            ),
            score=rf.Number(predict=True),
        ).eval()
        rows = [{"at": START + dt.timedelta(hours=hour), "amount": float(i)} for i, hour in enumerate(hours)]
        data = pl.DataFrame(
            {"events": [rows], "score": [None]},
            schema={
                "events": pl.List(pl.Struct({"at": pl.Datetime("us", "UTC"), "amount": pl.Float64})),
                "score": pl.Float64,
            },
        )
        return model.predict(data)["predictions"].struct.field("score").struct.field("content").to_numpy()

    np.testing.assert_array_equal(scores(hours=[0, 1, 2, 3]), scores(hours=[100, 101, 102, 103]))
    assert not np.allclose(scores(hours=[0, 1, 2, 3]), scores(hours=[0, 1, 2, 30]), atol=1e-6)


def test_index_rotates_row_tokens_of_a_steps_transformer():
    def scores(*, hours: list[int]) -> np.ndarray:
        seed_everything(0, workers=True)
        model = rf.Model(
            d_model=16,
            n_layers=1,
            n_heads=2,
            events=rf.Branch(
                length=4,
                grain=rf.Steps(),
                reduction=rf.Mean(),
                at=rf.Index(granularity="hours"),
                amount=rf.Number,
            ),
            score=rf.Number(predict=True),
        ).eval()
        rows = [{"at": START + dt.timedelta(hours=hour), "amount": float(i)} for i, hour in enumerate(hours)]
        data = pl.DataFrame(
            {"events": [rows], "score": [None]},
            schema={
                "events": pl.List(pl.Struct({"at": pl.Datetime("us", "UTC"), "amount": pl.Float64})),
                "score": pl.Float64,
            },
        )
        return model.predict(data)["predictions"].struct.field("score").struct.field("content").to_numpy()

    np.testing.assert_array_equal(scores(hours=[0, 1, 2, 3]), scores(hours=[100, 101, 102, 103]))
    assert not np.allclose(scores(hours=[0, 1, 2, 3]), scores(hours=[0, 1, 2, 30]), atol=1e-6)


def test_ordinary_branch_state_dict_keys_are_unchanged():
    seed_everything(0, workers=True)
    model = rf.Model(
        d_model=8, n_layers=1, n_heads=2, items=rf.Branch(length=3, x=rf.Number, y=rf.Number(predict=True))
    )
    keys = list(model.state_dict())
    assert len(keys) == 150
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == (
        "2e62cb2babacec1002eeca1b815e0c25d0de5640c00bca917b1042c871e7d50d"
    )


def test_steps_and_conv_add_only_their_own_state():
    keys = rf.Model(
        d_model=8, n_layers=1, n_heads=2, ett=rf.Branch.chronological(length=3, x=rf.Number, y=rf.Number)
    ).state_dict()
    assert any(key.startswith("nodes./ett.encoder.grain.") for key in keys)
    assert any(key.startswith("nodes./ett.encoder.encoder.blocks.5.") for key in keys)
    assert not any(key.startswith("nodes./ett.encoder.encoder.0.") for key in keys)


@pytest.mark.integration
def test_chronological_model_trains_and_predicts(tmp_path):
    seed_everything(0, workers=True)
    model = rf.Model(
        d_model=16,
        n_layers=1,
        n_heads=4,
        ett=rf.Branch.chronological(length=LENGTH, reduction=rf.Mean(), a=rf.Number, y=rf.Number(predict=True)),
    )
    train = pl.DataFrame(
        {"ett": [[{"a": v, "y": 2.0 * v} for v in row] for row in BASE * 2]},
        schema={"ett": pl.List(pl.Struct({"a": pl.Float64, "y": pl.Float64}))},
    )
    datamodule = rf.PolarsDataModule(
        model=model, train=train, validate=train, num_workers=0, persistent_workers=False, pin_memory=False
    )
    model.fit(
        datamodule,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        accelerator="cpu",
        devices=1,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    model.eval()
    rows = model.predict(frame(BASE))["predictions"].struct.field("ett").to_list()
    assert [len(record) for record in rows] == [LENGTH, LENGTH]
    assert torch.isfinite(torch.tensor([[row["y"]["content"] for row in record] for record in rows])).all()


@pytest.mark.parametrize("mixer", [rf.Transformer(), rf.Conv(n_blocks=2)], ids=["transformer", "conv"])
def test_causal_rows_stay_causal_when_records_have_different_lengths(mixer):
    model = build(mixer=mixer, direction=rf.Direction.causal)
    short = [0.3, -0.2, 0.7]

    def rows(values: list[list[float]]) -> list[list[float]]:
        records = model.predict(frame(values))["predictions"].struct.field("ett").to_list()
        return [[row["y"]["content"] for row in record] for record in records]

    first, second = rows([BASE[0], short]), rows([CHANGED[0], short])
    assert first[0][:4] == second[0][:4] and first[0][4:] != second[0][4:]
    assert first[1] == second[1]


def test_row_readout_keeps_each_row_token_when_the_batch_is_narrower_than_the_cap():
    seed_everything(0, workers=True)
    branch = rf.Branch(
        length=8,
        reduction=None,
        grain=rf.Steps(),
        direction=rf.Direction.causal,
        a=rf.Number,
        y=rf.Number(predict=True),
    )
    model = rf.Model(d_model=16, n_layers=1, n_heads=2, ett=branch).eval()
    rows = [[{"a": float(i + j), "y": None} for j in range(size)] for i, size in enumerate([3, 5, 6, 2])]
    schema = pl.List(pl.Struct({"a": pl.Float64, "y": pl.Float64}))
    records = model.predict(pl.DataFrame({"ett": rows}, schema={"ett": schema}))["predictions"].struct.field("ett")
    contents = [row["y"]["content"] for row in records.to_list()[2]]
    assert len(set(contents)) == len(contents)


def test_causal_rows_ignore_later_rows_around_a_null_parent_item():
    seed_everything(0, workers=True)
    child = rf.Branch(length=2, reduction=rf.Mean(), b=rf.Number)
    parent = rf.Branch(length=3, reduction=None, embed=True, direction=rf.Direction.causal, a=rf.Number, sub=child)
    model = rf.Model(d_model=16, n_layers=1, n_heads=2, ev=parent).eval()
    schema = pl.List(pl.Struct({"a": pl.Float64, "sub": pl.List(pl.Struct({"b": pl.Float64}))}))

    def tokens(last: float) -> list[list[float]]:
        events = [{"a": 0.5, "sub": [{"b": 0.1}]}, None, {"a": last, "sub": [{"b": last}, {"b": last}]}]
        frame = pl.DataFrame({"ev": [events]}, schema={"ev": schema})
        return [row["embedding"] for row in model.predict(frame)["representations"].to_list()[0]]

    # Tokens are numbered row by row; the first row holds the first two tokens.
    assert tokens(0.2)[:2] == tokens(9.0)[:2]
    assert tokens(0.2)[2:] != tokens(9.0)[2:]


def test_stepwise_follows_the_physical_layout_not_the_declared_widths():
    from relflow.architecture.encoder import stepwise
    from relflow.structs.packages import Parcel

    def parcel(origin: str, widths: torch.Tensor | None) -> Parcel:
        return Parcel(
            payload=torch.zeros(1, 3, 4),
            present=torch.ones(1, 3, dtype=torch.bool),
            origin=origin,
            destination="/ev",
            widths=widths,
            batch_size=[1],
        )

    parcels = [parcel("/ev/a", None), parcel("/ev/sub", torch.tensor([[2, 0, 1]]))]
    assert stepwise(parcels=parcels).tolist() == [[0, 1, 2, 0, 1, 2]]
