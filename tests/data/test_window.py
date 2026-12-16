"""A task reads rows beyond the branch length and selects the final rows of each collection."""

import numpy as np
import pyarrow as pa
import pytest

import relflow as rf
from relflow.data.lists import Lists
from relflow.data.ragged import coalesce
from relflow.data.window import trailing
from relflow.schema.experiment import Schema

LENGTH = 5
HORIZON = 2


def schema(task: rf.Task | None = None, **options) -> Schema:
    history = rf.Branch(
        length=LENGTH, overflow="tail", at=rf.Index, y=rf.Number, x=rf.Number, k=rf.Number, **options
    ).model_copy(update={"task": task or rf.forecast(horizon=HORIZON, targets="y", known="k")})
    return Schema.from_tree(d_model=8, n_heads=2, history=history)


def rows(count: int, *, nulls: int = 0, **columns) -> list[dict]:
    return [
        {
            "at": index,
            "y": None if index >= count - nulls else float(index),
            "x": float(index) + 100,
            "k": None if columns.get("k") == "null" and index >= count - nulls else float(index) + 200,
        }
        for index in range(count)
    ]


def table(*collections: list[dict] | None) -> pa.Table:
    return pa.table({"history": pa.array(list(collections))})


def projection(source: pa.Table, name: str, strata: rf.Strata, **options):
    resolved = coalesce(source, schema(), strata, **options)
    return resolved.fields[f"/history/{name}"].single()


def test_trailing_counts_rows_after_the_last_observed_row_per_list():
    observed = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0, 1], dtype=bool)
    lists = Lists.from_offsets(np.array([0, 3, 3, 5, 8, 10]))
    assert trailing(observed=observed, lists=lists).tolist() == [2, 0, 0, 3, 0]
    assert trailing(observed=np.zeros(4, dtype=bool), lists=Lists.from_offsets(np.array([0, 4]))).tolist() == [4]


@pytest.mark.parametrize("strata", [rf.Strata.train, rf.Strata.validate, rf.Strata.test])
def test_learning_strata_read_length_plus_horizon_rows_and_select_the_last_horizon(strata):
    source = table(rows(12), rows(LENGTH + HORIZON))
    resolved = coalesce(source, schema(), strata)
    assert resolved.layouts["/history"].lengths.reshape(-1).tolist() == [LENGTH + HORIZON] * 2
    y = resolved.fields["/history/y"].single()
    expected = [False] * LENGTH + [True] * HORIZON
    assert y.trainable.reshape(2, -1).tolist() == [expected] * 2
    assert (~y.visible).reshape(2, -1).tolist() == [expected] * 2
    x = resolved.fields["/history/x"].single()
    assert not x.trainable.any()
    assert (~x.visible).reshape(2, -1).tolist() == [expected] * 2
    k = resolved.fields["/history/k"].single()
    assert k.visible.all() and not k.trainable.any()


def test_index_values_of_the_forecast_rows_stay_in_geometry():
    resolved = coalesce(table(rows(12)), schema(), rf.Strata.train)
    assert resolved.positions["/history"].reshape(-1).tolist() == [0, 1, 2, 3, 4, 5, 6]


def test_collections_with_no_more_rows_than_the_horizon_keep_one_context_row():
    source = table(rows(1), rows(2), rows(3))
    resolved = coalesce(source, schema(), rf.Strata.train)
    y = resolved.fields["/history/y"].single()
    rows_per = resolved.layouts["/history"].lengths.reshape(-1).tolist()
    assert rows_per == [1, 2, 3]
    assert y.trainable.reshape(3, -1).sum(axis=1).tolist() == [0, 1, 2]


def test_a_missing_collection_selects_nothing():
    resolved = coalesce(table(None, rows(4)), schema(), rf.Strata.train)
    assert resolved.fields["/history/y"].single().trainable.reshape(2, -1).sum(axis=1).tolist() == [0, 2]


def test_random_overflow_draws_a_contiguous_window_of_length_plus_horizon():
    source = table(*[rows(30)] * 64)
    history = rf.Branch(length=LENGTH, overflow="random", y=rf.Number, task=rf.forecast(horizon=HORIZON, targets="y"))
    configured = Schema.from_tree(d_model=8, n_heads=2, history=history)
    resolved = coalesce(source, configured, rf.Strata.train, seed=3, epoch=1)
    y = np.asarray(resolved.fields["/history/y"].single().pristine.values).reshape(64, LENGTH + HORIZON)
    assert np.all(np.diff(y, axis=1) == 1) and len(set(y[:, 0])) > 1
    evaluated = coalesce(source, configured, rf.Strata.validate, seed=3, epoch=1)
    last = np.asarray(evaluated.fields["/history/y"].single().pristine.values).reshape(64, -1)
    assert last[0].tolist() == [float(v) for v in range(23, 30)]


def test_selection_is_deterministic_across_epochs_and_seeds():
    source = table(rows(12), rows(9))
    first = projection(source, "y", rf.Strata.train, seed=1, epoch=0, ordinal=0)
    second = projection(source, "y", rf.Strata.train, seed=9, epoch=7, ordinal=4)
    assert first.trainable.tolist() == second.trainable.tolist()
    assert first.visible.tolist() == second.visible.tolist()


def test_prediction_selects_trailing_rows_with_null_targets_and_keeps_length_context_rows():
    source = table(rows(12, nulls=2), rows(4, nulls=1), rows(12, nulls=1))
    resolved = coalesce(source, schema(), rf.Strata.predict)
    assert resolved.layouts["/history"].lengths.reshape(-1).tolist() == [LENGTH + 2, 4, LENGTH + 1]
    y = resolved.fields["/history/y"].single()
    assert not y.trainable.any()
    marked = y.inferred.reshape(3, -1)
    assert marked[0].tolist() == [False] * LENGTH + [True] * 2
    assert marked[1].tolist() == [False] * 3 + [True] + [False] * 3
    assert marked[2].tolist() == [False] * LENGTH + [True] + [False]
    x = resolved.fields["/history/x"].single()
    assert (~x.visible).reshape(3, -1)[0].tolist() == [False] * LENGTH + [True] * 2


def test_prediction_rejects_more_future_rows_than_the_horizon():
    with pytest.raises(ValueError, match=r"branch '/history' record 1 has 3 trailing rows.*horizon 2"):
        coalesce(table(rows(8, nulls=1), rows(8, nulls=3)), schema(), rf.Strata.predict)


def test_prediction_selects_nothing_in_a_record_without_future_rows():
    resolved = coalesce(table(rows(8, nulls=1), rows(8)), schema(), rf.Strata.predict)
    assert resolved.layouts["/history"].final.reshape(-1).tolist() == [1, 0]
    assert resolved.layouts["/history"].lengths.reshape(-1).tolist() == [LENGTH + 1, LENGTH]


def test_prediction_treats_a_record_without_an_observed_target_as_all_future_rows():
    resolved = coalesce(table(rows(2, nulls=2), rows(8)), schema(), rf.Strata.predict)
    assert resolved.layouts["/history"].final.reshape(-1).tolist() == [2, 0]


def test_prediction_selects_nothing_in_an_empty_collection():
    resolved = coalesce(table([], rows(8, nulls=1)), schema(), rf.Strata.predict)
    assert resolved.layouts["/history"].final.reshape(-1).tolist() == [0, 1]


def test_prediction_rejects_a_null_known_covariate_in_a_future_row():
    with pytest.raises(ValueError, match=r"record 0 has a null known covariate 'k' in future row 6"):
        coalesce(table(rows(7, nulls=1, k="null")), schema(), rf.Strata.predict)


def test_a_missing_target_column_makes_every_row_a_future_row():
    source = pa.table({"history": pa.array([[{"at": 0, "x": 1.0, "k": 1.0}]])})
    resolved = coalesce(source, schema(), rf.Strata.predict)
    assert resolved.layouts["/history"].final.reshape(-1).tolist() == [1]


def test_other_leaves_can_still_be_reconstructed_under_the_same_branch():
    task = (rf.forecast(horizon=HORIZON, targets="y"), rf.reconstruct(ignore=("y", "at"), rate=1.0))
    history = rf.Branch(length=LENGTH, overflow="tail", at=rf.Index, y=rf.Number, x=rf.Number, task=task)
    configured = Schema.from_tree(d_model=8, n_heads=2, history=history)
    resolved = coalesce(table(rows(12)), configured, rf.Strata.train)
    assert resolved.fields["/history/y"].single().trainable.tolist() == [False] * LENGTH + [True] * HORIZON
    assert resolved.fields["/history/x"].single().trainable.all()
