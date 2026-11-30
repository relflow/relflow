"""Contrast trains the rows of a chronological branch from two crops of one history."""

from logging.handlers import BufferingHandler

import polars as pl
import pytest
import torch
from lightning.pytorch import seed_everything

import relflow as rf
from relflow.architecture import runtime
from relflow.logging import logger
from relflow.structs.enums import Strata, TensorKey

LENGTH = 12
WEIGHT = 2.0
SCHEMA = {"h": pl.List(pl.Struct({"t": pl.Int64, "y": pl.Float64, "x": pl.Float64}))}


def frame() -> pl.DataFrame:
    rows = [{"t": index, "y": float(index % 3), "x": float(index)} for index in range(LENGTH)]
    return pl.DataFrame({"h": [rows, rows[:7], rows, rows[:3]]}, schema=SCHEMA)


def build(**options) -> rf.Model:
    seed_everything(0, workers=True)
    task = rf.contrast(width=6, mask=0.2, weight=WEIGHT)
    branch = rf.Branch.chronological(length=LENGTH, task=task, y=rf.Number, x=rf.Number, t=rf.Index, **options)
    return rf.Model(d_model=16, n_layers=1, n_heads=4, h=branch)


def shares(model: rf.Model, strata: Strata, *, ordinal: int = 0) -> torch.Tensor | None:
    inputs = model.encode(frame(), strata=strata)
    found = [p for p in model(inputs, strata=strata, ordinal=ordinal) if TensorKey.objective in p.payload.keys()]
    return found[0].payload[TensorKey.objective] if found else None


@pytest.mark.parametrize("direction", [rf.Direction.causal, rf.Direction.bidirectional])
def test_training_shares_are_finite_per_record_and_carry_gradients(direction):
    model = build(direction=direction).train()
    value = shares(model, Strata.train)
    assert value is not None and value.shape == (4, 1) and torch.isfinite(value).all() and value.requires_grad
    value.sum().backward()
    assert any(parameter.grad is not None and parameter.grad.any() for parameter in model.parameters())


def test_crops_replay_for_a_batch_ordinal_and_differ_between_ordinals():
    model = build().train()
    first, again = shares(model, Strata.train), shares(model, Strata.train)
    other = shares(model, Strata.train, ordinal=1)
    assert first is not None and again is not None and other is not None
    torch.testing.assert_close(first, again)
    assert not torch.allclose(first, other)


@pytest.mark.parametrize("strata", [Strata.validate, Strata.test, Strata.predict])
def test_no_loss_outside_training(strata):
    model = build().eval()
    assert shares(model, strata) is None


def test_an_eval_mode_model_still_trains_its_crops_on_the_train_stratum():
    model = build().eval()
    inputs = model.encode(frame(), strata=Strata.train)
    loss = runtime.step(model, inputs, 0, strata=Strata.train)["loss"]
    assert torch.isfinite(loss) and loss.requires_grad and loss.item() > 0


def test_a_contrast_only_model_logs_no_validation_loss_and_does_not_crash(monkeypatch):
    model = build().eval()
    logged: list[tuple] = []
    monkeypatch.setattr(model, "track", lambda names, value, **kwargs: logged.append(names) or value)
    inputs = model.encode(frame(), strata=Strata.validate)
    result = runtime.step(model, inputs, 0, strata=Strata.validate)
    assert result["loss"].item() == 0.0 and logged == []


def test_the_objective_is_the_weighted_sum_of_shares_logged_at_the_branch_address(monkeypatch):
    model = build().train()
    logged: dict[tuple, torch.Tensor] = {}

    def track(names, value, **kwargs):
        logged[tuple(map(str, names))] = value
        return value

    monkeypatch.setattr(model, "track", track)
    inputs = model.encode(frame(), strata=Strata.train)
    loss = runtime.step(model, inputs, 0, strata=Strata.train)["loss"]
    expected = [p for p in model(inputs, strata=Strata.train) if TensorKey.objective in p.payload.keys()]
    unweighted = expected[0].payload[TensorKey.objective].sum()
    torch.testing.assert_close(logged[("/h", "train", "loss")], unweighted)
    torch.testing.assert_close(loss, unweighted * WEIGHT)


@pytest.mark.integration
def test_fit_on_a_chronological_branch_trains_without_a_validation_loss():
    model = build()
    datamodule = rf.PolarsDataModule(
        model=model, train=frame(), validate=frame(), num_workers=0, persistent_workers=False, pin_memory=False
    )
    seed_everything(0, workers=True)
    model.fit(
        datamodule,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        early_stopping=False,
        rollback=False,
        logger=False,
        enable_checkpointing=False,
    )
    assert "loss/validate" not in model.trainer.callback_metrics
    assert "loss/train_epoch" in model.trainer.callback_metrics


def test_transformer_mixer_crops_are_contrasted_with_the_same_loss_shape():
    value = shares(build(mixer=rf.Transformer()).train(), Strata.train)
    assert value is not None and value.shape == (4, 1) and torch.isfinite(value).all()


def test_crops_run_through_the_compute_method_that_compilation_replaces(monkeypatch):
    model = build().train()
    encoder = model.nodes["/h"].encoder
    calls = []
    original = encoder.compute
    monkeypatch.setattr(encoder, "compute", lambda *args, **kwargs: calls.append(1) or original(*args, **kwargs))
    shares(model, Strata.train)
    assert len(calls) == 2  # the full record, then the two crops together


@pytest.mark.integration
def test_a_contrast_only_fit_rejects_the_default_validation_monitors():
    model = build()
    datamodule = rf.PolarsDataModule(
        model=model, train=frame(), validate=frame(), num_workers=0, persistent_workers=False, pin_memory=False
    )
    with pytest.raises(ValueError, match="early_stopping=False and rollback=False"):
        model.fit(
            datamodule,
            max_epochs=1,
            limit_train_batches=1,
            limit_val_batches=1,
            logger=False,
            enable_checkpointing=True,
        )


def skipped_batches(model: rf.Model, data: pl.DataFrame, strata: Strata) -> list[str]:
    records = BufferingHandler(capacity=100)
    records.addFilter(lambda record: "no rank selected" in record.getMessage())
    logger.logger.addHandler(records)
    try:
        runtime.step(model, model.encode(data, strata=strata), 0, strata=strata)
    finally:
        logger.logger.removeHandler(records)
    return [record.getMessage() for record in records.buffer]


def test_a_contrast_only_validation_step_does_not_warn_about_missing_targets():
    assert skipped_batches(build().eval(), frame(), Strata.validate) == []


def test_a_model_without_targets_still_warns_about_the_batch():
    model = rf.Model(d_model=16, n_layers=1, n_heads=4, x=rf.Number)
    data = pl.DataFrame({"x": [1.0, 2.0]})
    assert len(skipped_batches(model.eval(), data, Strata.validate)) == 1
