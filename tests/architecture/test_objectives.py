import sys
from types import ModuleType

import polars as pl
import torch

import relflow as rf
from relflow.architecture import runtime
from relflow.architecture.runtime import execution
from relflow.structs.enums import Strata
from relflow.tensorfields.base import TENSORFIELDS

SCHEMA = {"history": pl.List(pl.Struct({"second": pl.Boolean, "x": pl.Float64}))}


def model(*, contrast: bool = False) -> rf.Model:
    history = rf.Branch(length=4, second=rf.Boolean(predict=True, weight=0.5), x=rf.Number)
    if contrast:
        history = rf.Branch(
            length=4,
            grain=rf.Steps(),
            task=rf.contrast(width=2, weight=2.0),
            second=rf.Boolean(predict=True, weight=0.5),
            x=rf.Number,
        )
    return rf.Model(
        d_model=8, n_layers=1, n_heads=2, dropout=0.0, first=rf.Boolean(predict=True, weight=3.0), history=history
    )


def source() -> pl.DataFrame:
    row = {"second": True, "x": 1.0}
    other = {"second": False, "x": 2.0}
    return pl.DataFrame(
        {"first": [True, False], "history": [[row, other, row], [other, row]]},
        schema={"first": pl.Boolean, **SCHEMA},
    )


def test_execution_plan_lists_leaf_objectives_as_weighted_entries():
    candidate = model()
    entries = execution(candidate).objectives
    assert [entry.address for entry in entries] == candidate.schema.objectives == ["/first", "/history/second"]
    assert [entry.weight for entry in entries] == [3.0, 0.5]


def test_a_contrast_branch_is_an_entry_keyed_by_its_address_in_schema_order():
    entries = execution(model(contrast=True)).objectives
    assert [entry.address for entry in entries] == ["/first", "/history", "/history/second"]
    assert [entry.weight for entry in entries] == [3.0, 2.0, 0.5]


def test_training_loss_is_the_exact_weighted_sum_of_leaf_losses(monkeypatch):
    candidate = model()
    monkeypatch.setattr(candidate, "track", lambda names, value, **kwargs: value)
    inputs = candidate.encode(source(), strata=Strata.train)
    expected = torch.stack(
        [
            TENSORFIELDS[candidate.schema.requests[p.address].type].loss(
                module=candidate, prediction=p, batch=inputs[p.address], strata=Strata.train
            )
            * torch.tensor(candidate.schema.requests[p.address].weight)
            for p in candidate(inputs, strata=Strata.train)
        ]
    ).sum()
    actual = runtime.step(candidate, inputs, 0, strata=Strata.train)["loss"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_jacobian_receives_one_weighted_scalar_per_address_in_schema_order(monkeypatch):
    candidate = model(contrast=True)
    candidate.jacobian = True
    monkeypatch.setattr(candidate, "track", lambda names, value, **kwargs: value)
    seen: list[torch.Tensor] = []

    def combine(module, losses, anchor):
        seen.extend(losses)
        return torch.stack(tuple(losses)).sum() + anchor

    stub = ModuleType("relflow.architecture.jacobian")
    stub.combine = combine  # pyrefly: ignore [missing-attribute]
    monkeypatch.setitem(sys.modules, "relflow.architecture.jacobian", stub)
    inputs = candidate.encode(source(), strata=Strata.train)
    runtime.step(candidate, inputs, 0, strata=Strata.train)
    assert len(seen) == 3 and all(loss.ndim == 0 for loss in seen)
    assert [entry.address for entry in execution(candidate).objectives] == ["/first", "/history", "/history/second"]
