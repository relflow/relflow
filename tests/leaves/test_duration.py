import pickle
from datetime import datetime, timezone
from logging.handlers import BufferingHandler
from pathlib import Path

import pyarrow as pa
import pydantic
import pytest
import torch
import yaml

import relflow as rf
from relflow.leaves import number as numeric
from relflow.leaves.duration import duration
from relflow.leaves.number import number
from relflow.logging import logger


def test_duration_uses_numbers_modeling_components_without_a_second_learner():
    assert rf.LEAF_TYPES["duration"].Request is rf.Duration
    for role in (
        rf.Component.Embedder,
        rf.Component.Decoder,
        rf.Component.observe,
        rf.Component.learn,
        rf.Component.loss,
        rf.Component.output,
        rf.Component.write,
    ):
        assert duration.component(role) is number.component(role)
    assert issubclass(duration.Encoding, numeric.Encoding)
    assert duration.callback_factories == number.callback_factories


def test_numeric_field_subclasses_survive_batch_consolidation_and_pickle():
    model = rf.Model(
        preset="small",
        d_model=8,
        elapsed=rf.Duration(query=("start", "end")),
        level=rf.Ordinal(values=("low", "high")),
    )
    fields = model.encode(pa.table({"start": ["2026-01-01"], "end": ["2026-01-03"], "level": ["high"]}))
    packed = pickle.loads(pickle.dumps(fields.consolidate()))

    for address, name in (("/elapsed", "duration"), ("/level", "ordinal")):
        assert type(packed[address]) is rf.LEAF_TYPES[name].Encoding
        torch.testing.assert_close(packed[address].content, fields[address].content)


@pytest.mark.parametrize("mask", [False, True])
def test_duration_observes_computed_values_in_source_units_before_input_masking(mask):
    model = rf.Model(preset="small", d_model=8, elapsed=rf.Duration(query=("start", "end"), predict=mask))
    records = pa.table({"start": ["2026-01-01"] * 4, "end": ["2026-01-02T12:00:00", "2026-01-01", "2025-12-31", None]})

    field = model.encode(records, strata="train")["/elapsed"]
    content = field.targets[rf.TensorKey.content] if mask else field.content

    torch.testing.assert_close(content.flatten(), torch.tensor([1.5, 0, -1, 0], dtype=torch.float64))
    stats = rf.Duration.normalization(model, "/elapsed")
    assert stats["count"] == 3
    assert stats["mean"] == pytest.approx(0.5 / 3)
    if not mask:
        assert field.state.flatten().tolist() == [rf.State.valued] * 3 + [rf.State.null]


@pytest.mark.parametrize(("endpoint", "expected"), [("start", 2.5), ("end", -2.5)])
def test_duration_pairs_one_query_with_either_configured_endpoint(endpoint, expected):
    model = rf.Model(preset="small", d_model=8, elapsed=rf.Duration(query="observed_at", **{endpoint: "2026-01-01"}))

    field = model.encode(pa.table({"observed_at": ["2026-01-03T12:00:00"]}))["/elapsed"]

    assert field.content.item() == expected


def test_duration_implicit_query_reads_the_same_named_source_with_a_static_endpoint():
    model = rf.Model(preset="small", d_model=8, elapsed=rf.Duration(start="2026-01-01"))

    field = model.encode(pa.table({"elapsed": ["2026-01-02T12:00:00"]}))["/elapsed"]

    assert field.content.item() == 1.5


def test_two_static_endpoints_preserve_the_batch_size_without_source_columns():
    model = rf.Model(preset="small", d_model=8, elapsed=rf.Duration(start="2026-01-01", end="2026-01-04"))

    field = model.encode(pa.table({"unrelated": [1, 2, 3]}))["/elapsed"]

    assert field.content.shape == (3, 1)
    assert field.content.flatten().tolist() == [3.0] * 3
    assert model.schema.requests[rf.Address("elapsed")].query == ()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"query": "at"},
        {"query": ("start", "end"), "start": "2026-01-01"},
        {"query": ("a", "b", "c")},
        {"query": (), "start": "2026-01-01"},
        {"query": "at", "start": "2026-01-01", "end": "2026-01-02"},
    ],
)
def test_duration_rejects_ambiguous_endpoint_orientation(options):
    with pytest.raises(ValueError, match="Duration"):
        rf.Duration(**options)


@pytest.mark.parametrize("unit", ["months", "years", "day", "unknown"])
def test_duration_rejects_unsupported_granularity(unit):
    with pytest.raises(ValueError, match="granularity"):
        rf.Duration(query=("start", "end"), granularity=unit)


@pytest.mark.parametrize("value", [5, 0.5, True, "", "   ", []])
def test_duration_static_endpoints_are_explicit_temporal_values(value):
    with pytest.raises(ValueError, match="endpoints"):
        rf.Duration(query="at", start=value)


def test_duration_yaml_preserves_tuple_queries_units_and_configured_timestamps(tmp_path):
    model = rf.Model(
        preset="small",
        d_model=8,
        elapsed=rf.Duration(query=("start", "end"), granularity="hours"),
        since=rf.Duration(query="end", start=datetime(2026, 1, 1, tzinfo=timezone.utc)),
    )
    path = tmp_path / "duration.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "preset": "small",
                "d_model": 8,
                "fields": {
                    name: model.schema.requests[rf.Address(name)].model_dump(mode="json", exclude={"name"})
                    for name in ("elapsed", "since")
                },
            }
        )
    )
    restored = rf.Model.from_yaml(path)
    records = pa.table({"start": ["2026-01-01T00:00:00Z"], "end": ["2026-01-02T12:00:00Z"]})

    original = model.encode(records)
    reloaded = restored.encode(records)

    assert restored.schema.requests[rf.Address("elapsed")].query == ("start", "end")
    assert reloaded["/elapsed"].content.item() == 36
    for address in ("/elapsed", "/since"):
        torch.testing.assert_close(original[address].content, reloaded[address].content)


def test_duration_broadcasts_account_dates_after_transaction_cropping_without_losing_holes():
    records = pa.Table.from_pylist(
        [
            {
                "account": {"created_at": "2026-01-01"},
                "transactions": [{"posted_at": "2026-01-02"}, None, {"posted_at": "2026-01-05"}],
            },
            {"account": {"created_at": "2026-01-02"}, "transactions": []},
            {"account": {"created_at": "2026-01-02"}, "transactions": None},
            {"account": {"created_at": None}, "transactions": [{"posted_at": "2026-01-03"}]},
        ]
    )
    model = rf.Model(
        preset="small",
        d_model=8,
        embed=True,
        transactions=rf.Branch(
            length=2, overflow="tail", age=rf.Duration(query=("../account.created_at", "posted_at"), embed=True)
        ),
    )

    field = model.encode(records)["/transactions/age"]

    assert field.content.reshape(4, 2).tolist() == [[0, 4], [0, 0], [0, 0], [0, 0]]
    assert field.state.reshape(4, 2).tolist() == [
        [rf.State.padded, rf.State.valued],
        [rf.State.padded] * 2,
        [rf.State.padded] * 2,
        [rf.State.null, rf.State.padded],
    ]
    assert len(model.predict(records)) == len(records)


def test_duration_checkpoint_retains_source_configuration_and_numeric_statistics(tmp_path):
    model = rf.Model(preset="small", d_model=8, elapsed=rf.Duration(start="2026-01-01", granularity="hours"))
    records = pa.table({"elapsed": ["2026-01-02", "2026-01-04"]})
    model.encode(records, strata="train")
    checkpoint = tmp_path / "duration.ckpt"
    model.save(checkpoint)

    restored = rf.Model.load(checkpoint)

    assert restored.schema.model_dump(mode="json") == model.schema.model_dump(mode="json")
    assert rf.Duration.normalization(restored, "/elapsed") == rf.Duration.normalization(model, "/elapsed")
    torch.testing.assert_close(restored.encode(records)["/elapsed"].content, model.encode(records)["/elapsed"].content)


@pytest.mark.integration
def test_duration_can_train_and_predict_with_number_objectives(tmp_path):
    records = pa.table(
        {
            "input": [1.0, 2.0, 3.0, 4.0],
            "start": ["2026-01-01"] * 4,
            "end": ["2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"],
        }
    )
    model = rf.Model(
        preset="small", d_model=8, input=rf.Number, elapsed=rf.Duration(query=("start", "end"), predict=True)
    )
    data = rf.ArrowDataModule(
        train=records, validate=records, num_workers=0, persistent_workers=False, pin_memory=False
    )
    model.fit(
        data,
        batch_size=4,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
        rollback=False,
        early_stopping=False,
        enable_progress_bar=False,
        default_root_dir=str(tmp_path),
    )

    output = model.predict(records.drop(["end"]))
    poisoned = records.set_column(records.schema.get_field_index("end"), "end", pa.array(["2050-01-01"] * 4))

    assert len(output) == 4
    assert "elapsed" in output["predictions"].struct.fields
    assert output.equals(model.predict(poisoned))


@pytest.mark.integration
def test_absolute_ancestor_queries_and_ordinal_train_in_worker_batches(tmp_path):
    groups = [
        {
            "opened_at": "2026-01-01",
            "events": [{"at": "2026-01-02", "severity": "low"}, {"at": "2026-01-03", "severity": "high"}],
        },
        {
            "opened_at": "2026-01-05",
            "events": [{"at": "2026-01-08", "severity": "low"}, {"at": "2026-01-09", "severity": "high"}],
        },
    ]
    records = pa.Table.from_pylist([{"groups": groups} for _ in range(4)])
    model = rf.Model(
        preset="small",
        d_model=8,
        groups=rf.Branch(
            length=2,
            events=rf.Branch(
                length=2,
                level=rf.Ordinal(values=("low", "high"), query="severity"),
                age=rf.Duration(query=("/groups/opened_at", "/groups/events/at"), predict=True),
            ),
        ),
    )
    data = rf.ArrowDataModule(
        train=records, validate=records, num_workers=1, persistent_workers=False, pin_memory=False
    )
    model.fit(
        data,
        batch_size=2,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
        rollback=False,
        early_stopping=False,
        enable_progress_bar=False,
        default_root_dir=str(tmp_path),
    )

    assert rf.Duration.normalization(model, "/groups/events/age")["count"] == 8
    assert rf.Duration.normalization(model, "/groups/events/age")["mean"] == pytest.approx(2.5, rel=0, abs=1e-12)
    assert rf.Ordinal.normalization(model, "/groups/events/level")["count"] == 8
    rows = model.predict(records, batch_size=2).to_dicts()
    assert all(
        event["age"]["inferred"] for row in rows for group in row["predictions"]["groups"] for event in group["events"]
    )


ELAPSED = rf.Address("/", "elapsed")
SPANS = pa.table({"start": ["2026-01-01", "2026-01-01", None], "end": ["2026-01-03", "2026-01-08", "2026-01-02"]})


def spans(**options) -> rf.Model:
    return rf.Model(preset="small", d_model=8, elapsed=rf.Duration(query=("start", "end"), **options))


def entry(checkpoint: dict) -> dict:
    return next(field for field in checkpoint["schema"]["fields"]["fields"] if field["name"] == "elapsed")


def test_duration_pins_the_inherited_hurdle_field():
    # Registration requires Duration's Request to subclass Number's, so the field exists but only holds None.
    assert "hurdle" in rf.Duration.model_fields
    assert rf.Duration(query=("start", "end")).hurdle is None
    assert rf.Duration(query=("start", "end"), hurdle=None).hurdle is None


@pytest.mark.parametrize("value", [2, 0, -1.5, (1, 2), "n/a"], ids=["int", "zero", "float", "tuple", "string"])
def test_duration_rejects_any_hurdle_at_construction(value):
    with pytest.raises(pydantic.ValidationError, match=r"leaf type 'duration' does not support hurdle") as raised:
        rf.Duration(query=("start", "end"), hurdle=value)
    message = str(raised.value)
    assert f"got {value!r}" in message
    assert "rf.Number(hurdle=...) on a precomputed duration" in message and "preprocessor" in message


def test_duration_rejects_a_hurdle_from_yaml(tmp_path: Path):
    path = tmp_path / "model.yaml"
    declaration = {"type": "duration", "query": ["start", "end"], "hurdle": 2}
    path.write_text(yaml.safe_dump({"preset": "small", "d_model": 8, "fields": {"elapsed": declaration}}))

    with pytest.raises(ValueError, match="does not support hurdle"):
        rf.Model.from_yaml(path)


def test_duration_rejects_a_hurdle_from_a_checkpoint(tmp_path: Path):
    path = tmp_path / "model.ckpt"
    spans().save(path)
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    entry(checkpoint)["hurdle"] = 2
    torch.save(checkpoint, path)

    with pytest.raises(ValueError, match="does not support hurdle"):
        rf.Model.load(path)


@pytest.mark.parametrize("validate", [True, False])
def test_duration_update_cannot_set_a_hurdle(validate: bool):
    model = spans()

    with pytest.raises(ValueError, match="does not support hurdle"):
        model.update(lambda node: getattr(node, "name", None) == "elapsed", validate=validate, hurdle=2)

    assert model.schema.requests[ELAPSED].hurdle is None
    assert model.encode(SPANS)[ELAPSED].state.flatten().tolist() == [rf.State.valued, rf.State.valued, rf.State.null]


def test_duration_hurdle_never_appears_in_dumps(tmp_path: Path):
    model = spans()
    request = model.schema.requests[ELAPSED]

    assert "hurdle" not in request.model_dump()
    assert "hurdle" not in request.model_dump(mode="json")
    assert "hurdle" not in yaml.safe_load(yaml.safe_dump(request.model_dump(mode="json", exclude={"name"})))
    path = tmp_path / "model.ckpt"
    model.save(path)
    assert "hurdle" not in entry(torch.load(path, weights_only=False, map_location="cpu"))


@pytest.mark.parametrize("stored", [False, True], ids=["key-absent", "explicit-null"])
def test_duration_checkpoints_load_without_or_with_a_null_hurdle(stored: bool, tmp_path: Path):
    model = spans()
    model.encode(SPANS, strata="train")
    path = tmp_path / "model.ckpt"
    model.save(path)
    if stored:
        checkpoint = torch.load(path, weights_only=False, map_location="cpu")
        entry(checkpoint)["hurdle"] = None
        torch.save(checkpoint, path)

    restored = rf.Model.load(path)

    assert restored.schema.requests[ELAPSED].hurdle is None
    assert rf.Duration.normalization(restored, ELAPSED) == rf.Duration.normalization(model, ELAPSED)


def test_duration_logs_no_hurdle_warning():
    records = BufferingHandler(capacity=100)
    records.setLevel("WARNING")
    logger.logger.addHandler(records)
    try:
        spans(hurdle=None)
    finally:
        logger.logger.removeHandler(records)

    assert not any("hurdle=" in record.getMessage() for record in records.buffer)


def test_duration_encoding_with_a_null_hurdle_is_unchanged():
    plain = spans().encode(SPANS, strata="train")[ELAPSED]
    explicit = spans(hurdle=None).encode(SPANS, strata="train")[ELAPSED]

    assert plain.state.flatten().tolist() == [rf.State.valued, rf.State.valued, rf.State.null]
    assert plain.content.flatten().tolist() == [2.0, 7.0, 0.0]
    assert torch.equal(explicit.state, plain.state)
    assert torch.equal(explicit.content, plain.content)
