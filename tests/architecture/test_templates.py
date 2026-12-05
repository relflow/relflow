"""Authored YAML follows the same schema, extension, and preset contracts as Python."""

from pathlib import Path
from textwrap import dedent

import pyarrow as pa
import pytest
import torch

import relflow as rf
from relflow.tensorfields.base import TENSORFIELDS
from tests.architecture.test_extension_contract import build_extension


def template(directory: Path, content: str) -> Path:
    path = directory / "model.yaml"
    path.write_text(dedent(content), encoding="utf-8")
    return path


@pytest.mark.parametrize("preset", ["small", "medium"])
def test_yaml_and_python_resolve_the_same_preset_schema(tmp_path, preset):
    path = template(
        tmp_path,
        f"""
        preset: {preset}
        d_model: 16
        embed: true
        reduction:
          type: attention
          n_outputs: 1
        fields:
          origin:
            type: category
          booking:
            type: branch
            length: 2
            overflow: tail
            reduction:
              type: mean
            fields:
              length:
                type: number
                objective: mse
                dropout: null
              cabin:
                type: enum
                values: [economy, business]
                predict: true
                pooling: mean
        """,
    )

    loaded = rf.Model.from_yaml(path)
    expected = rf.Model(
        preset=preset,
        d_model=16,
        embed=True,
        reduction=rf.Attention(n_outputs=1),
        origin=rf.Category,
        booking=rf.Branch(
            length=2,
            overflow="tail",
            reduction=rf.Mean(),
            fields={
                "length": rf.Number(objective="mse", dropout=None),
                "cabin": rf.Enum(values=("economy", "business"), predict=True, pooling="mean"),
            },
        ),
    )

    assert loaded.schema.model_dump() == expected.schema.model_dump()
    assert loaded.preset == expected.preset
    assert rf.Enum.vocabulary(loaded, rf.Address("booking", "cabin")) == ("economy", "business")


def test_yaml_without_preset_keeps_ordinary_constructor_defaults(tmp_path):
    path = template(
        tmp_path,
        """
        d_model: 16
        mixer: {type: transformer, n_layers: 1}
        n_heads: 2
        fields:
          amount:
            type: number
          events:
            type: branch
            fields:
              kind:
                type: category
        """,
    )

    loaded = rf.Model.from_yaml(str(path))
    expected = rf.Model(
        d_model=16,
        n_heads=2,
        amount=rf.Number,
        events=rf.Branch(kind=rf.Category),
    )

    assert loaded.preset is None
    assert loaded.schema.model_dump() == expected.schema.model_dump()


def test_python_overrides_replace_root_options_and_forward_runtime_configuration(tmp_path):
    path = template(
        tmp_path,
        """
        preset: medium
        d_model: 32
        mixer: {type: transformer, n_layers: 2}
        batch_size: 3
        reduction:
          type: attention
          n_outputs: 3
          n_heads: 4
        fields:
          events:
            type: branch
            fields:
              amount:
                type: number
        """,
    )
    optimizer = rf.adamw(learning_rate=1e-3)
    scheduler = {"interval": "epoch"}

    loaded = rf.Model.from_yaml(
        path,
        d_model=16,
        mixer=rf.Transformer(n_layers=1),
        batch_size=7,
        attention=False,
        reduction=rf.Attention(n_outputs=1),
        optimizer=optimizer,
        scheduler=scheduler,
    )

    assert loaded.schema.d_model == 16
    assert loaded.schema.fields.mixer.n_layers == 1
    assert loaded.schema.fields.attention is False
    assert loaded.schema.fields.reduction == rf.Attention(n_outputs=1)
    assert loaded.schema.branches["/events"].mixer.n_layers == rf.presets.MEDIUM.branch.mixer.n_layers
    assert loaded.schema.branches["/events"].reduction == rf.presets.MEDIUM.branch.reduction
    assert loaded.batch_size == 7
    assert loaded.optimizer is optimizer
    assert loaded.scheduler is scheduler


def test_yaml_preserves_explicit_nulls_and_parses_policy_keywords(tmp_path):
    path = template(
        tmp_path,
        """
        preset: small
        d_model: 16
        batch_size: 3
        attention: false
        reduction: null
        dropout: null
        hide: [redacted, 0.2]
        ignore: [events]
        task:
          - kind: reconstruct
            query: held
            ignore: amount
          - kind: reconstruct
            rate: 0.15
            ignore: [amount]
        fields:
          amount:
            type: number
            dropout: null
            decoder_position: null
            hide: [sensitive, 0.1]
            predict: true
          events:
            type: branch
            attention: false
            reduction: null
            dropout: null
            task:
              kind: reconstruct
              rate: 0.3
            fields:
              kind:
                type: category
        """,
    )

    loaded = rf.Model.from_yaml(path)
    expected = rf.Model(
        preset="small",
        d_model=16,
        batch_size=3,
        attention=False,
        reduction=None,
        dropout=None,
        hide=("redacted", 0.2),
        ignore="events",
        task=(rf.reconstruct(query="held", ignore="amount"), rf.reconstruct(rate=0.15, ignore=("amount",))),
        amount=rf.Number(
            dropout=None,
            decoder_position=None,
            hide=("sensitive", 0.1),
            predict=True,
        ),
        events=rf.Branch(
            attention=False,
            reduction=None,
            dropout=None,
            task=rf.reconstruct(rate=0.3),
            kind=rf.Category,
        ),
    )

    assert loaded.batch_size == 3
    assert loaded.schema.model_dump() == expected.schema.model_dump()


def test_yaml_subclass_preserves_preset_through_checkpoint_and_mutation(tmp_path):
    class Specialized(rf.Model):
        pass

    path = template(
        tmp_path,
        """
        preset: small
        d_model: 16
        fields:
          amount:
            type: number
        """,
    )
    original = Specialized.from_yaml(path)
    loaded = Specialized.load(original.save(tmp_path / "model.ckpt"))

    assert type(original) is Specialized
    assert type(loaded) is Specialized
    assert loaded.preset == rf.presets.SMALL
    assert loaded.schema.model_dump() == original.schema.model_dump()
    for key, weight in original.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], weight, rtol=0, atol=0)

    loaded.extend(rf.where("address") == rf.Address(), events=rf.Branch(value=rf.Number))
    assert loaded.schema.branches["/events"].n_heads == rf.presets.SMALL.branch.n_heads
    assert loaded.schema.requests["/events/value"].n_heads == rf.presets.SMALL.leaf.n_heads


def test_yaml_resolves_late_registered_extensions_and_their_validators(tmp_path):
    rf.Model.from_yaml(template(tmp_path, "preset: small\nd_model: 16\nfields: {amount: {type: number}}"))
    extension, Request = build_extension()
    try:
        path = template(
            tmp_path,
            f"""
            preset: small
            d_model: 16
            fields:
              events:
                type: branch
                fields:
                  payload:
                    type: {extension.name}
                    family: bytes
                    predict: true
            """,
        )
        model = rf.Model.from_yaml(path)
        request = model.schema.requests["/events/payload"]

        assert isinstance(request, Request)
        assert request.family == "bytes"
        assert request.n_heads == rf.presets.SMALL.leaf.n_heads
        assert request.predict is True

        path.write_text(path.read_text().replace("family: bytes", "family: unknown"))
        with pytest.raises(ValueError) as caught:
            rf.Model.from_yaml(path)
        assert str(path) in str(caught.value)
        assert "fields.events.fields.payload" in str(caught.value)
        assert "family" in str(caught.value)
    finally:
        TENSORFIELDS.pop(extension.name, None)


def test_shared_yaml_anchors_bind_independent_names_and_mutable_nodes(tmp_path):
    path = template(
        tmp_path,
        """
        preset: small
        d_model: 16
        fields:
          outbound: &leg
            type: branch
            length: 2
            fields:
              fare:
                type: number
                dropout: null
          inbound: *leg
        """,
    )
    model = rf.Model.from_yaml(path)

    assert set(model.schema.requests) == {rf.Address("outbound", "fare"), rf.Address("inbound", "fare")}
    for leg in ("outbound", "inbound"):
        branch = model.schema.branches[rf.Address(leg)]
        request = model.schema.requests[rf.Address(leg, "fare")]
        assert branch.name == leg
        assert branch.length == 2
        assert branch.n_heads == rf.presets.SMALL.branch.n_heads
        assert request.n_heads == rf.presets.SMALL.leaf.n_heads
        assert request.dropout is None

    model.update(rf.where("address") == rf.Address("outbound", "fare"), weight=0.25)

    assert model.schema.requests["/outbound/fare"].weight == 0.25
    assert model.schema.requests["/inbound/fare"].weight == 1.0


def test_recursive_yaml_branch_alias_reports_the_source(tmp_path):
    path = template(
        tmp_path,
        """
        preset: small
        fields:
          events: &events
            type: branch
            fields:
              child: *events
        """,
    )

    with pytest.raises(ValueError) as caught:
        rf.Model.from_yaml(path)

    assert str(path) in str(caught.value)
    assert "recursive" in str(caught.value)
    assert "events" in str(caught.value)


def test_yaml_model_predicts_nested_targets_and_exports_root_embedding(tmp_path):
    path = template(
        tmp_path,
        """
        preset: small
        d_model: 16
        embed: true
        fields:
          events:
            type: branch
            length: 2
            fields:
              amount:
                type: number
              target:
                type: number
                predict: true
                pooling: mean
        """,
    )
    model = rf.Model.from_yaml(path)
    data = pa.Table.from_pylist([{"events": [{"amount": 1.0}]}, {"events": [{"amount": 2.0}, {"amount": 3.0}]}])

    result = pa.table(model.predict(data))
    predictions = result["predictions"].combine_chunks()

    representations = result["representations"].combine_chunks().values
    assert representations.field("embedding").type == pa.list_(pa.field("element", pa.float32()), 16)
    assert representations.field("path").to_pylist() == [[], []]
    assert predictions.field("events").values.field("target").field("inferred").to_pylist() == [True, True, True]


@pytest.mark.parametrize(
    "content, fragment",
    [
        ("", "mapping"),
        ("[]", "mapping"),
        ("preset: enormous\nfields: {}", "preset"),
        ("preset: 3\nfields: {}", "preset"),
        ("preset: small\nn_head: 2\nfields: {}", "n_head"),
        ("preset: small\npredict: true\nfields: {}", "Set predict on a leaf or child branch"),
        ("preset: small\nablate: 0.5\nfields: {}", "Set ablate on a leaf or child branch"),
        ("preset: small\nfields: []", "fields"),
        ("preset: small\nfields: {amount: {}}", "type"),
        ("preset: small\nfields: {amount: {type: missing}}", "missing"),
        ("preset: small\nfields: {amount: {type: number, name: other}}", "name"),
        ("preset: small\nfields: {amount: {type: number, surprise: 1}}", "surprise"),
        ("preset: small\nfields: {kind: {type: enum, values: [a, a]}}", "unique"),
        ("preset: small\noptimizer: adamw\nfields: {}", "optimizer"),
        ("preset: small\nscheduler: {}\nfields: {}", "scheduler"),
        ("fields: {amount: {type: number}}", "d_model"),
        ("preset: [xs", "line 1"),
    ],
)
def test_invalid_templates_report_the_source_and_problem(tmp_path, content, fragment):
    path = template(tmp_path, content)

    with pytest.raises(ValueError) as caught:
        rf.Model.from_yaml(path)

    assert str(path) in str(caught.value)
    assert fragment in str(caught.value)


@pytest.mark.parametrize(
    "content, key",
    [
        ("preset: small\npreset: small\nfields: {}", "preset"),
        ("preset: small\nfields:\n  amount: {type: number}\n  amount: {type: category}", "amount"),
        ("preset: small\nfields: {amount: {type: number, predict: true, predict: false}}", "predict"),
        (
            """
            preset: small
            fields:
              amount: &number
                type: number
                objective: mse
              price:
                <<: *number
                objective: huber
            """,
            "objective",
        ),
    ],
)
def test_duplicate_yaml_keys_are_rejected_before_overwriting(tmp_path, content, key):
    path = template(tmp_path, content)

    with pytest.raises(ValueError) as caught:
        rf.Model.from_yaml(path)

    assert str(path) in str(caught.value)
    assert "duplicate" in str(caught.value).lower()
    assert key in str(caught.value)


def test_yaml_python_tags_cannot_construct_objects(tmp_path):
    path = template(tmp_path, "!!python/object/apply:builtins.set [[a, b]]")

    with pytest.raises(ValueError) as caught:
        rf.Model.from_yaml(path)

    assert str(path) in str(caught.value)
    assert "python/object/apply" in str(caught.value)


@pytest.mark.parametrize("option", ["d_model", "mixer", "batch_size", "attention"])
def test_invalid_root_option_values_without_preset_report_the_source(tmp_path, option):
    options = {"d_model": 16, "n_heads": 2, option: "wrong"}
    path = template(
        tmp_path,
        "\n".join(f"{name}: {value}" for name, value in options.items()) + "\nfields: {amount: {type: number}}",
    )

    with pytest.raises(ValueError) as caught:
        rf.Model.from_yaml(path)

    assert str(path) in str(caught.value)
    assert option in str(caught.value)


@pytest.mark.parametrize(
    "overrides", [{"preset": "sm"}, {"fields": {}}, {"n_head": 2}, {"predict": True}, {"ablate": 0.5}]
)
def test_python_overrides_reject_unsupported_model_options(tmp_path, overrides):
    path = template(tmp_path, "preset: small\nfields: {amount: {type: number}}")

    with pytest.raises(TypeError, match=next(iter(overrides))):
        rf.Model.from_yaml(path, **overrides)


@pytest.mark.parametrize("override", [{"hide": ["flag"]}, {"task": {"query": "flag"}}, {"ignore": ["amount"]}])
def test_yaml_python_overrides_use_sdk_policy_types(tmp_path, override):
    path = template(tmp_path, "preset: small\nfields: {amount: {type: number}}")
    with pytest.raises(ValueError, match=next(iter(override))):
        rf.Model.from_yaml(path, **override)
