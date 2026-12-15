"""Ordered labels and open integer ranks share one numeric modeling path."""

import json
import math
from logging.handlers import BufferingHandler
from pathlib import Path

import lightning.pytorch as lit
import polars as pl
import pyarrow as pa
import pydantic
import pytest
import torch
import yaml
from tensordict import TensorDict

import relflow as rf
from relflow.data.iterables import encode
from relflow.leaves import number, ordinal
from relflow.logging import logger
from relflow.model.binding import bind
from relflow.schema.experiment import Schema
from relflow.schema.packages import Prediction

ADDRESS = rf.Address("level")
VALUES = ("low", "medium", "high")


def model(values=None, **options):
    return rf.Model(preset="small", d_model=8, level=rf.Ordinal(values=values, **options))


def prediction(values):
    ranks = torch.tensor(values, dtype=torch.float64)
    return Prediction(address=ADDRESS, payload=TensorDict({rf.TensorKey.content: ranks}, batch_size=[len(ranks)]))


def test_ordinal_reuses_numeric_learning_without_a_class_vocabulary():
    assert rf.LEAF_TYPES["ordinal"].Request is rf.Ordinal
    assert issubclass(ordinal.Embedder, number.Embedder)
    assert issubclass(ordinal.Decoder, number.Decoder)
    assert issubclass(ordinal.Encoding, number.Encoding)
    for role in (rf.Component.observe, rf.Component.learn, rf.Component.loss):
        assert ordinal.ordinal.component(role) is number.number.component(role)
    configured = model(VALUES, predict=True)
    assert configured.nodes[ADDRESS].decoder.regression.out_features == 1
    assert ordinal.ordinal.callback_factories == number.number.callback_factories


@pytest.mark.parametrize("values", [(), ("a", "a"), (True, 1), (1, 2.0), (None,), (float("nan"),), (float("inf"),)])
def test_ordinal_rejects_ambiguous_or_invalid_label_declarations(values):
    with pytest.raises(ValueError, match="Ordinal"):
        rf.Ordinal(values=values)


@pytest.mark.parametrize("query", [("one", "two"), (), "broken[", "a..b"])
def test_ordinal_keeps_structural_query_validation(query):
    with pytest.raises(ValueError, match="quer|Ordinal"):
        rf.Model(preset="small", level=rf.Ordinal(query=query))


@pytest.mark.parametrize("mask", [False, True])
def test_declared_order_becomes_numeric_rank_before_statistics_and_masking(mask):
    configured = model(VALUES, predict=mask)
    field = configured.encode(pa.table({"level": ["high", "low", None, "medium"]}), strata="train")[ADDRESS]
    content = field.targets[rf.TensorKey.content] if mask else field.content
    assert content.flatten().tolist() == [2.0, 0.0, 0.0, 1.0]
    assert rf.Ordinal.normalization(configured, ADDRESS)["mean"] == 1.0
    assert rf.Ordinal.normalization(configured, ADDRESS)["count"] == 3
    if not mask:
        assert field.state.flatten().tolist() == [rf.State.valued, rf.State.valued, rf.State.null, rf.State.valued]


@pytest.mark.parametrize("strata", ["train", "validate", "test", "predict"])
def test_implicit_integer_ranks_accept_unseen_values_without_admission(strata):
    configured = model()
    configured.encode(pa.table({"level": [-10, 0, 10]}), strata="train")
    previous = rf.Ordinal.normalization(configured, ADDRESS)
    field = configured.encode(pa.table({"level": [-9, 7, 100]}), strata=strata)[ADDRESS]
    assert field.content.flatten().tolist() == [-9.0, 7.0, 100.0]
    if strata != "train":
        assert rf.Ordinal.normalization(configured, ADDRESS) == previous


@pytest.mark.parametrize("values", [[1.0], [True], ["1"]])
def test_implicit_ranks_require_integer_arrow_atoms(values):
    with pytest.raises(ValueError, match="level.*integer ranks"):
        model().encode(pa.table({"level": values}))


@pytest.mark.parametrize(
    "values", [pa.array([2**53 + 1]), pa.array([-(2**53) - 1]), pa.array([2**64 - 1], type=pa.uint64())]
)
def test_implicit_ranks_reject_inexact_or_unsigned_overflow(values):
    with pytest.raises(ValueError, match="level.*2\\*\\*53"):
        model().encode(pa.table({"level": values}))


def test_unsigned_supported_boundary_and_all_null_sources_preserve_states():
    configured = model()
    field = configured.encode(pa.table({"level": pa.array([0, 2**53, None], type=pa.uint64())}))[ADDRESS]
    assert field.content.flatten().tolist() == [0.0, float(2**53), 0.0]
    assert field.state.flatten().tolist() == [rf.State.valued, rf.State.valued, rf.State.null]
    for values in (pa.nulls(2), pa.array([None, None], type=pa.int64())):
        field = configured.encode(pa.table({"level": values}))[ADDRESS]
        assert field.state.eq(rf.State.null).all()


def test_declared_large_integer_labels_keep_exact_identity_through_rank_conversion():
    labels = (2**53 + 1, 2**53 + 2)
    configured = model(labels)
    field = configured.encode(pa.table({"level": list(reversed(labels))}))[ADDRESS]
    assert field.content.flatten().tolist() == [1.0, 0.0]
    written = ordinal.write(configured, prediction([1, 0]), ordinal.output(configured, ADDRESS))
    assert written.field("content").to_pylist() == list(reversed(labels))


def test_declared_dictionary_values_and_nulls_have_the_same_rank_encoding():
    labels = pa.array(["high", "low", None]).dictionary_encode()
    field = model(VALUES).encode(pa.table({"level": labels}))[ADDRESS]
    assert field.content.flatten().tolist() == [2.0, 0.0, 0.0]
    assert field.state.flatten().tolist() == [rf.State.valued, rf.State.valued, rf.State.null]


@pytest.mark.parametrize("labels", [["unknown"], [1]])
@pytest.mark.parametrize("mask", [False, True])
def test_declared_labels_are_checked_before_masking(labels, mask):
    with pytest.raises(ValueError, match="Ordinal.*level"):
        model(VALUES, predict=mask).encode(pa.table({"level": labels}), strata="train")


def test_query_and_branch_cropping_preserve_record_holes_and_rank_values():
    records = pa.Table.from_pylist(
        [
            {"events": [{"rating": "low"}, None, {"rating": "high"}]},
            {"events": []},
            {"events": None},
            {"events": [{"rating": None}]},
        ]
    )
    configured = rf.Model(
        preset="small",
        d_model=8,
        events=rf.Branch(length=2, overflow="tail", level=rf.Ordinal(values=VALUES, query="rating", embed=True)),
    )
    field = configured.encode(records)["/events/level"]
    assert field.content.reshape(4, 2).tolist() == [[0, 2], [0, 0], [0, 0], [0, 0]]
    assert field.state.reshape(4, 2).tolist() == [
        [rf.State.padded, rf.State.valued],
        [rf.State.padded, rf.State.padded],
        [rf.State.padded, rf.State.padded],
        [rf.State.null, rf.State.padded],
    ]
    assert len(configured.predict(records)) == 4


def test_explicit_missing_target_source_is_allowed_during_prediction():
    configured = rf.Model(
        preset="small",
        d_model=8,
        amount=rf.Number,
        level=rf.Ordinal(values=VALUES, query="rating", predict=True),
    )

    output = configured.predict(pa.table({"amount": [1.0, 2.0]}))

    assert output.height == 2
    assert "level" in output["predictions"].struct.fields


@pytest.mark.parametrize("labels", [(False, True), (100, 20, -1), (1.25, -3.5), (b"low", b"high"), VALUES])
def test_native_declared_labels_survive_json_yaml_and_checkpoint_roundtrips(labels, tmp_path):
    configured = model(labels, predict=True)
    declaration = configured.schema.requests[ADDRESS].model_dump(mode="json", exclude={"name"})
    assert rf.Ordinal.model_validate({"values": json.loads(json.dumps(declaration))["values"]}).values == labels
    assert rf.Schema.model_validate_json(configured.schema.model_dump_json()).requests[ADDRESS].values == labels
    declaration["predict"] = True
    path = tmp_path / "ordinal.yaml"
    path.write_text(yaml.safe_dump({"preset": "small", "d_model": 8, "fields": {"level": declaration}}))
    restored = rf.Model.from_yaml(path)
    assert restored.schema.requests[ADDRESS].values == labels
    configured.encode(pa.table({"level": list(labels)}), strata="train")
    path = tmp_path / "ordinal.pt"
    configured.save(path)
    restored = rf.Model.load(path)
    assert restored.schema.requests[ADDRESS].values == labels
    assert rf.Ordinal.normalization(restored, ADDRESS) == rf.Ordinal.normalization(configured, ADDRESS)
    written = ordinal.write(restored, prediction([0, len(labels) - 1]), ordinal.output(restored, ADDRESS))
    assert written.field("content").type == pa.array(labels).type
    assert written.field("content").to_pylist() == [labels[0], labels[-1]]


@pytest.mark.parametrize("labels", [VALUES[::-1], (0, 1, 2), None])
def test_checkpoint_rejects_changed_rank_meanings(labels):
    with pytest.raises(ValueError, match="Ordinal.*level.*declaration"):
        model(labels, predict=True).load_state_dict(model(VALUES, predict=True).state_dict())


def test_stale_prefetched_batch_is_rejected_after_reordering():
    configured = model(VALUES, predict=True)
    pending = encode(
        pa.table({"level": ["low", "high"]}),
        configured.schema,
        rf.Strata.train,
        configured.interprocess_encoding_context,
    )
    configured.update(rf.where("address") == ADDRESS, values=VALUES[::-1])
    with pytest.raises(ValueError, match="Ordinal batch.*level.*declaration"):
        bind(configured, pending, rf.Strata.train)
    assert rf.Ordinal.normalization(configured, ADDRESS)["count"] == 0


def test_updating_a_declaration_resets_rank_model_weights_and_statistics():
    configured = model(VALUES, predict=True)
    configured.encode(pa.table({"level": ["high"]}), strata="train")
    with torch.no_grad():
        configured.nodes[ADDRESS].decoder.regression.weight.fill_(100)
    configured.update(rf.where("address") == ADDRESS, values=VALUES[::-1])
    assert not configured.nodes[ADDRESS].decoder.regression.weight.eq(100).all()
    assert rf.Ordinal.normalization(configured, ADDRESS)["count"] == 0


def test_unrelated_leaf_type_preserves_pending_counter_state_and_rank_statistics():
    configured = model(VALUES, predict=True)
    configured.encode(pa.table({"level": ["high", "low"]}), strata="train")
    counter = configured.nodes[ADDRESS].embedder.counter
    counter.is_full = True
    pending = counter._pending_counts.clone()
    counts = counter.counts.clone()
    statistics = rf.Ordinal.normalization(configured, ADDRESS)
    configured.extend(rf.where("address") == "/", other=rf.Number)
    retained = configured.nodes[ADDRESS].embedder.counter
    assert retained.is_full
    torch.testing.assert_close(retained._pending_counts, pending)
    torch.testing.assert_close(retained.counts, counts)
    assert rf.Ordinal.normalization(configured, ADDRESS) == statistics


@pytest.mark.parametrize("source", [None, (True, False), (1.0, 0.0)])
def test_checkpoint_distinguishes_implicit_mode_and_label_scalar_types(source):
    with pytest.raises(ValueError, match="Ordinal.*declaration"):
        model((1, 0), predict=True).load_state_dict(model(source, predict=True).state_dict())


def test_writer_rounds_ties_to_even_and_clamps_declared_labels():
    configured = model(VALUES, predict=True)
    written = ordinal.write(configured, prediction([-10, 0.49, 0.5, 1.5, 20]), ordinal.output(configured, ADDRESS))
    assert written.field("content").to_pylist() == ["low", "low", "low", "high", "high"]


def test_writer_emits_open_integer_ranks_and_saturates_before_integer_cast():
    configured = model(predict=True)
    written = ordinal.write(configured, prediction([-1e30, -2.5, -1.5, 6.8, 1e30]), ordinal.output(configured, ADDRESS))
    assert written.field("content").type == pa.int64()
    assert written.field("content").to_pylist() == [-(2**53), -2, -2, 7, 2**53]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_writer_rejects_nonfinite_ranks_before_rounding(value):
    configured = model(predict=True)
    with pytest.raises(ValueError, match="Ordinal prediction.*level.*nonfinite"):
        ordinal.write(configured, prediction([value]), ordinal.output(configured, ADDRESS))


def test_numeric_objective_penalizes_larger_rank_errors_and_propagates_gradient(monkeypatch):
    configured = model(VALUES, predict=True, objective="mse")
    field = configured.encode(pa.table({"level": ["low", "medium", "high"]}), strata="train")[ADDRESS]
    monkeypatch.setattr(configured, "track", lambda *args, value, **kwargs: value)
    losses = []
    for offset in (0.0, 1.0, 2.0):
        predicted = field.targets[rf.TensorKey.content].detach().clone().add(offset).requires_grad_()
        payload = TensorDict(
            {
                rf.TensorKey.state: torch.zeros((*field.state.shape, len(rf.State)), requires_grad=True),
                rf.TensorKey.content: predicted,
                "scaled": predicted,
            },
            batch_size=field.batch_size,
        )
        losses.append(number.loss(configured, Prediction(address=ADDRESS, payload=payload), field, rf.Strata.train))
    assert losses[0] < losses[1] < losses[2]
    losses[-1].backward()
    assert predicted.grad is not None and predicted.grad.gt(0).all()


@pytest.mark.integration
@pytest.mark.parametrize("values", [None, VALUES], ids=["open-integer-ranks", "declared-labels"])
def test_one_batch_training_and_validation_keep_native_rank_or_label_output(values):
    torch.manual_seed(91)
    configured = rf.Model(preset="small", d_model=8, amount=rf.Number, level=rf.Ordinal(values=values, predict=True))
    train = pa.table(
        {"amount": [-3, -1, 1, 3], "level": [-3, -1, 1, 3] if values is None else ["low", "low", "high", "high"]}
    )
    validate = pa.table(
        {"amount": [-2, 0, 2, 4], "level": [-2, 0, 2, 4] if values is None else ["low", "medium", "medium", "high"]}
    )
    gradients = []

    class Audit(lit.Callback):
        def on_after_backward(self, trainer, pl_module):
            gradient = pl_module.nodes[ADDRESS].decoder.regression.weight.grad
            assert gradient is not None
            gradients.append(gradient.detach().clone())

    data = rf.ArrowDataModule(
        model=configured, train=train, validate=validate, num_workers=0, persistent_workers=False, pin_memory=False
    )
    configured.fit(
        data,
        batch_size=4,
        learning_rate=0.01,
        early_stopping=False,
        rollback=False,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        precision="32-true",
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[Audit()],
    )
    assert len(gradients) == 1 and torch.isfinite(gradients[0]).all() and gradients[0].abs().sum() > 0
    predicted = (
        configured.predict(validate.drop(["level"]))["predictions"].struct.field("level").struct.field("content")
    )
    assert predicted.dtype == (pl.Int64 if values is None else pl.String)
    assert len(predicted) == len(validate)
    if values is not None:
        assert set(predicted.to_list()) <= set(values)


LABELS = ("low", "mid", "high")
SENTINEL = "n/a"
State = rf.State
WARNING = (
    "leaf type 'ordinal' field 'level' reads values equal to 'n/a' as null (hurdle='n/a'); "
    "they are excluded from statistics and answers and predicted as the null state."
)


def hurdled(values=LABELS, hurdle=SENTINEL, **options) -> rf.Model:
    return model(values, hurdle=hurdle, **options)


def named(name: str):
    return lambda node: getattr(node, "name", None) == name


def logged(action) -> list[str]:
    """Return the hurdle warnings logged while ``action`` runs."""
    records = BufferingHandler(capacity=100)
    records.setLevel("WARNING")
    logger.logger.addHandler(records)
    try:
        action()
    finally:
        logger.logger.removeHandler(records)
    return [record.getMessage() for record in records.buffer if "hurdle=" in record.getMessage()]


def leaf(checkpoint: dict, name: str) -> dict:
    return next(entry for entry in checkpoint["schema"]["fields"]["fields"] if entry["name"] == name)


def encoded(configured: rf.Model, column, strata=rf.Strata.predict):
    return configured.encode(pa.table({"level": column}), strata=strata)[ADDRESS]


def states(configured: rf.Model, column, strata=rf.Strata.predict) -> list:
    return encoded(configured, column, strata).state.flatten().tolist()


@pytest.mark.parametrize("strata", [rf.Strata.train, rf.Strata.predict])
def test_ordinal_hurdle_reads_as_null_before_ranking(strata):
    field = encoded(hurdled(), ["low", SENTINEL, "mid", None, "high"], strata)

    assert field.state.flatten().tolist() == [State.valued, State.null, State.valued, State.null, State.valued]
    assert field.content.flatten().tolist() == [0.0, 0.0, 1.0, 0.0, 2.0]


def test_ordinal_hurdle_tuple_reads_every_sentinel_as_null():
    configured = hurdled(hurdle=("n/a", "?"))

    assert states(configured, ["low", "n/a", "?", "high"]) == [State.valued, State.null, State.null, State.valued]


def test_ordinal_hurdle_matches_dictionary_encoded_labels():
    column = pa.array(["low", SENTINEL, None, "high"]).dictionary_encode()

    assert states(hurdled(), column) == [State.valued, State.null, State.null, State.valued]


def test_ordinal_hurdle_keeps_the_undeclared_label_check():
    with pytest.raises(ValueError, match="undeclared value 'hgih'"):
        hurdled().encode(pa.table({"level": ["low", SENTINEL, "hgih"]}))


def test_ordinal_hurdle_screen_never_touches_ranks():
    field = encoded(hurdled(values=(3, 2, 1), hurdle=0), [3, 2, 1, 0])

    assert field.state.flatten().tolist() == [State.valued, State.valued, State.valued, State.null]
    assert field.content.flatten().tolist() == [0.0, 1.0, 2.0, 0.0]


def test_ordinal_hurdle_is_excluded_from_normalization():
    configured = hurdled()
    encoded(configured, ["low", SENTINEL, "high", SENTINEL], rf.Strata.train)

    statistics = rf.Ordinal.normalization(configured, ADDRESS)
    assert statistics["count"] == 2
    assert statistics["mean"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("values", "hurdle"),
    [(LABELS, "high"), (LABELS, ("n/a", "low")), ((100, 20, -1), -1)],
    ids=["label", "label-in-tuple", "integer-label"],
)
def test_ordinal_hurdle_that_is_a_declared_label_is_rejected(values, hurdle):
    with pytest.raises(pydantic.ValidationError, match=r"is one of the declared values .*cannot also be a label"):
        rf.Ordinal(values=values, hurdle=hurdle)


@pytest.mark.parametrize(
    ("values", "hurdle", "shown"),
    [
        ((100, 20, 5), -1.0, "-1.0 has type float, but the declared values (100, 20, 5) have type int"),
        ((1.25, -3.5), 1, "1 has type int, but the declared values (1.25, -3.5) have type float"),
        (LABELS, -1, "-1 has type int, but the declared values ('low', 'mid', 'high') have type str"),
    ],
    ids=["float-for-int", "int-for-float", "number-for-string"],
)
def test_ordinal_hurdle_must_have_the_labels_type(values, hurdle, shown):
    with pytest.raises(pydantic.ValidationError) as raised:
        rf.Ordinal(values=values, hurdle=hurdle)
    assert shown in str(raised.value)


def test_ordinal_hurdle_that_is_a_label_is_rejected_from_yaml(tmp_path: Path):
    path = tmp_path / "model.yaml"
    declaration = {"type": "ordinal", "values": list(LABELS), "hurdle": "high"}
    path.write_text(yaml.safe_dump({"preset": "small", "d_model": 8, "fields": {"level": declaration}}))

    with pytest.raises(ValueError, match="cannot also be a label"):
        rf.Model.from_yaml(path)


def test_ordinal_hurdle_that_is_a_label_is_rejected_from_a_checkpoint(tmp_path: Path):
    path = tmp_path / "model.ckpt"
    hurdled().save(path)
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    leaf(checkpoint, "level")["hurdle"] = "high"
    torch.save(checkpoint, path)

    with pytest.raises(ValueError, match="cannot also be a label"):
        rf.Model.load(path)


@pytest.mark.parametrize("validate", [True, False])
@pytest.mark.parametrize(
    "change", [{"hurdle": "high"}, {"values": ("low", "mid", "n/a")}], ids=["hurdle-a-label", "label-the-hurdle"]
)
def test_ordinal_update_cannot_make_the_hurdle_a_label(validate: bool, change: dict):
    configured = hurdled()

    with pytest.raises(ValueError, match="cannot also be a label"):
        configured.update(named("level"), validate=validate, **change)

    request = configured.schema.requests[ADDRESS]
    assert request.hurdle == SENTINEL and request.values == LABELS
    assert states(configured, [SENTINEL, "high"]) == [State.null, State.valued]


def test_ordinal_plain_ranks_reject_a_string_hurdle():
    with pytest.raises(pydantic.ValidationError, match=r"contains the string 'n/a'.*integer ranks"):
        rf.Ordinal(hurdle=SENTINEL)


@pytest.mark.parametrize("strata", [rf.Strata.train, rf.Strata.predict])
def test_ordinal_plain_ranks_hurdle_reads_as_null(strata):
    configured = model(hurdle=-1)

    assert states(configured, [5, -1, None, 7], strata) == [State.valued, State.null, State.null, State.valued]


def test_ordinal_plain_ranks_hurdle_is_removed_before_the_range_check():
    with pytest.raises(ValueError, match="outside"):
        model().encode(pa.table({"level": [5, 2**60]}))

    assert states(model(hurdle=2**60), [5, 2**60, None]) == [State.valued, State.null, State.null]


@pytest.mark.parametrize(
    "value", [math.inf, -math.inf, math.nan, True, ()], ids=["inf", "-inf", "nan", "bool", "empty"]
)
def test_ordinal_hurdle_rejects_values_that_cannot_be_sentinels(value):
    with pytest.raises(pydantic.ValidationError, match="Ordinal hurdle"):
        rf.Ordinal(hurdle=value)


def test_ordinal_hurdle_with_nullable_false_is_rejected_at_construction():
    with pytest.raises(pydantic.ValidationError, match=r"Ordinal sets hurdle='n/a' and nullable=False"):
        rf.Ordinal(values=LABELS, hurdle=SENTINEL, nullable=False)


def test_ordinal_hurdle_with_nullable_false_is_rejected_from_yaml(tmp_path: Path):
    path = tmp_path / "model.yaml"
    declaration = {"type": "ordinal", "values": list(LABELS), "hurdle": SENTINEL, "nullable": False}
    path.write_text(yaml.safe_dump({"preset": "small", "d_model": 8, "fields": {"level": declaration}}))

    with pytest.raises(ValueError, match=r"Ordinal sets hurdle='n/a' and nullable=False"):
        rf.Model.from_yaml(path)


def test_ordinal_hurdle_with_nullable_false_is_rejected_from_a_checkpoint(tmp_path: Path):
    path = tmp_path / "model.ckpt"
    hurdled().save(path)
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    leaf(checkpoint, "level")["nullable"] = False
    torch.save(checkpoint, path)

    with pytest.raises(ValueError, match=r"nullable=False"):
        rf.Model.load(path)


@pytest.mark.parametrize("validate", [True, False])
def test_ordinal_update_cannot_forbid_nulls_on_a_hurdle_field(validate: bool):
    configured = hurdled()

    with pytest.raises(ValueError, match=r"Ordinal sets hurdle='n/a' and nullable=False"):
        configured.update(named("level"), validate=validate, nullable=False)

    assert configured.schema.requests[ADDRESS].nullable is True


@pytest.mark.parametrize("validate", [True, False])
def test_ordinal_update_cannot_add_a_hurdle_to_a_field_that_forbids_nulls(validate: bool):
    configured = model(LABELS, nullable=False)

    with pytest.raises(ValueError, match=r"Ordinal sets hurdle='n/a' and nullable=False"):
        configured.update(named("level"), validate=validate, hurdle=SENTINEL)

    assert configured.schema.requests[ADDRESS].hurdle is None


def test_ordinal_override_cannot_forbid_nulls_on_a_hurdle_field():
    configured = hurdled()

    with pytest.raises(ValueError, match=r"nullable=False"):
        with configured.override(named("level"), validate=False, nullable=False):
            pytest.fail("override entered with a hurdle on a field that forbids nulls")

    assert configured.schema.requests[ADDRESS].nullable is True


def test_ordinal_extend_cannot_add_a_hurdle_field_that_forbids_nulls():
    configured = model(LABELS)

    with pytest.raises(ValueError, match=r"nullable=False"):
        configured.extend(
            lambda node: node.address == "/", risk=rf.Ordinal(values=LABELS, hurdle=SENTINEL, nullable=False)
        )

    assert rf.Address("/", "risk") not in configured.schema.requests


@pytest.mark.parametrize(
    ("values", "hurdle", "column"),
    [
        ((1.25, -3.5, 0.5), -9.5, [1.25, -9.5, 0.5]),
        ((100, 20, 5), -1, [100, -1, 20]),
        ((100, 20, 5), (-1, -9), [100, -9, 20]),
        (LABELS, SENTINEL, ["low", SENTINEL, "high"]),
    ],
    ids=["float-labels", "int-labels", "int-sentinel-tuple", "string-labels"],
)
def test_ordinal_hurdle_round_trips_through_schema_yaml_and_checkpoint(values, hurdle, column, tmp_path: Path):
    configured = hurdled(values=values, hurdle=hurdle)
    encoded(configured, column, rf.Strata.train)

    schema = Schema.model_validate_json(configured.schema.model_dump_json(round_trip=True))
    assert schema.requests[ADDRESS].hurdle == hurdle

    declaration = configured.schema.requests[ADDRESS].model_dump(mode="json", exclude={"name"})
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"preset": "small", "d_model": 8, "fields": {"level": declaration}}))
    assert rf.Model.from_yaml(path).schema.requests[ADDRESS].hurdle == hurdle

    checkpoint = tmp_path / "model.ckpt"
    configured.save(checkpoint)
    restored = rf.Model.load(checkpoint)
    assert restored.schema.requests[ADDRESS].hurdle == hurdle
    assert rf.Ordinal.normalization(restored, ADDRESS) == rf.Ordinal.normalization(configured, ADDRESS)
    assert states(restored, column) == states(configured, column)
    assert states(restored, column)[1] == State.null


def test_ordinal_checkpoint_saved_before_hurdle_existed_still_loads(tmp_path: Path):
    configured = model(LABELS)
    encoded(configured, ["low", "mid", "high"], rf.Strata.train)
    path = tmp_path / "model.ckpt"
    configured.save(path)
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    assert leaf(checkpoint, "level").pop("hurdle") is None
    torch.save(checkpoint, path)

    restored = rf.Model.load(path)

    assert restored.schema.requests[ADDRESS].hurdle is None
    assert rf.Ordinal.normalization(restored, ADDRESS) == rf.Ordinal.normalization(configured, ADDRESS)
    with pytest.raises(ValueError, match="undeclared value 'n/a'"):
        encoded(restored, [SENTINEL])


def test_ordinal_hurdle_warns_once_with_its_leaf_type_name():
    assert logged(hurdled) == [WARNING]
    assert logged(lambda: model(LABELS)) == []


def test_ordinal_hurdle_warning_follows_its_own_field_only(tmp_path: Path):
    configured = rf.Model(preset="small", d_model=8, level=rf.Ordinal(values=LABELS, hurdle=SENTINEL), plain=rf.Ordinal)

    def rejected():
        with pytest.raises(ValueError, match="cannot also be a label"):
            configured.update(named("level"), hurdle="high")

    assert logged(lambda: rf.Ordinal(values=LABELS, hurdle=SENTINEL)) == []
    assert logged(lambda: configured.update(named("plain"), n_bands=4)) == []
    assert logged(lambda: configured.extend(lambda node: node.address == "/", risk=rf.Ordinal)) == []
    assert logged(lambda: configured.delete(named("risk"))) == []
    assert logged(rejected) == []
    assert logged(lambda: configured.update(named("level"), n_bands=4)) == [WARNING]
    path = tmp_path / "model.ckpt"
    configured.save(path)
    assert logged(lambda: rf.Model.load(path)) == [WARNING]


@pytest.mark.integration
def test_ordinal_hurdle_trains_one_batch_and_predicts():
    torch.manual_seed(5)
    configured = rf.Model(
        preset="small", d_model=8, amount=rf.Number, level=rf.Ordinal(values=LABELS, hurdle=SENTINEL, predict=True)
    )
    table = pa.table({"amount": [1.0, 2.0, 3.0, 4.0], "level": ["low", SENTINEL, "high", SENTINEL]})
    data = rf.ArrowDataModule(
        model=configured, train=table, validate=table, num_workers=0, persistent_workers=False, pin_memory=False
    )

    configured.fit(
        data,
        batch_size=4,
        early_stopping=False,
        rollback=False,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        precision="32-true",
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )

    # As in Number's smoke test: one 4-row training batch is learned once, and only its two valued labels count.
    assert rf.Ordinal.normalization(configured, ADDRESS)["count"] == 2
    predicted = configured.predict(table.drop(["level"]))["predictions"].struct.field("level").struct.field("content")
    assert len(predicted) == 4 and set(predicted.to_list()) <= set(LABELS)


@pytest.mark.parametrize("values", [(True, False), (b"low", b"high")], ids=["bool", "bytes"])
def test_ordinal_hurdle_on_labels_it_cannot_match_suggests_no_rejected_type(values):
    with pytest.raises(pydantic.ValidationError) as raised:
        rf.Ordinal(values=values, hurdle=1)
    message = str(raised.value)
    assert f"cannot apply to {type(values[0]).__name__} values" in message
    assert "sentinels are int, float or str" in message and "Remove hurdle" in message
    assert "Use a sentinel of type" not in message


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (math.inf, "cannot contain an infinite value"),
        (-math.inf, "cannot contain an infinite value"),
        (math.nan, "cannot contain NaN"),
        (True, "cannot contain a boolean"),
        ((), "must list at least one sentinel"),
        (["n/a"], "must be stored as a tuple, got the list ['n/a']"),
    ],
    ids=["inf", "-inf", "nan", "bool", "empty", "list"],
)
def test_ordinal_update_without_validation_still_rejects_invalid_hurdles(value, shown, tmp_path: Path):
    configured = hurdled()

    with pytest.raises(ValueError) as raised:
        configured.update(named("level"), validate=False, hurdle=value)

    assert str(raised.value).startswith("Ordinal hurdle") and shown in str(raised.value)
    assert configured.schema.requests[ADDRESS].hurdle == SENTINEL
    assert states(configured, ["low", SENTINEL]) == [State.valued, State.null]
    path = tmp_path / "model.ckpt"
    configured.save(path)
    assert rf.Model.load(path).schema.requests[ADDRESS].hurdle == SENTINEL


@pytest.mark.parametrize("value", [SENTINEL, ("n/a", "?")], ids=["single", "tuple"])
def test_ordinal_update_without_validation_accepts_valid_hurdles(value):
    configured = model(LABELS)

    configured.update(named("level"), validate=False, hurdle=value)

    assert configured.schema.requests[ADDRESS].hurdle == value
    assert states(configured, ["low", SENTINEL]) == [State.valued, State.null]
