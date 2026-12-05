"""Size policies resolve once without changing reusable schema definitions."""

from typing import Literal

import pydantic
import pytest

import relflow as rf
from relflow.presets import MEDIUM, SMALL, Preset
from relflow.presets.base import resolve
from relflow.structs.experiment import bind_tree_field


@pytest.mark.parametrize(
    ("preset", "width", "heads", "root_layers", "branch_layers", "root_outputs", "branch_outputs"),
    [
        (SMALL, 128, 4, 2, 1, 1, 4),
        (MEDIUM, 64, 8, 2, 2, 1, 1),
    ],
)
def test_profiles_resolve_each_scope_at_every_depth(
    preset, width, heads, root_layers, branch_layers, root_outputs, branch_outputs
):
    schema = resolve(
        preset,
        value=rf.Number,
        target=rf.Category(predict=True),
        items=rf.Branch(length=3, records=rf.Branch(length=5, value=rf.Number)),
    )

    assert schema.d_model == width
    for address, branch in schema.branches.items():
        root = address == rf.Address()
        assert branch.mixer.n_layers == (root_layers if root else branch_layers)
        assert branch.n_heads == (heads if root else 4)
        assert branch.attention is True
        assert branch.dropout == 0.0
        assert branch.reduction == rf.Attention(n_outputs=root_outputs if root else branch_outputs)
    for leaf in schema.requests.values():
        assert (leaf.n_heads, leaf.pooling, leaf.n_linear, leaf.dropout, leaf.decoder_position) == (
            4,
            "query",
            1,
            0.0,
            None,
        )
    assert schema.fields.length == 1
    assert schema.branches[rf.Address("items")].length == 3
    assert schema.branches[rf.Address("items", "records")].length == 5
    assert rf.Schema.model_validate_json(schema.model_dump_json()).model_dump() == schema.model_dump()


@pytest.mark.parametrize("reduction", [None, rf.Mean(), rf.Attention()])
def test_explicit_defaults_and_none_remain_local_atomic_overrides(reduction):
    schema = resolve(
        MEDIUM,
        d_model=64,
        mixer=rf.Transformer(n_layers=1),
        n_heads=2,
        attention=False,
        dropout=None,
        reduction=reduction,
        items=rf.Branch(
            mixer=rf.Transformer(n_layers=1),
            n_heads=4,
            attention=False,
            dropout=None,
            reduction=reduction,
            target=rf.Number(predict=True, n_heads=4, n_linear=1, dropout=None, decoder_position=None),
            implicit=rf.Number,
        ),
        implicit=rf.Branch(value=rf.Number),
    )

    for address in (rf.Address(), rf.Address("items")):
        branch = schema.branches[address]
        assert branch.mixer.n_layers == 1
        assert branch.attention is False
        assert branch.dropout is None
        assert branch.reduction == reduction
    assert schema.fields.n_heads == 2
    assert schema.branches[rf.Address("items")].n_heads == 4
    assert schema.branches[rf.Address("implicit")].mixer.n_layers == 2
    assert schema.branches[rf.Address("implicit")].n_heads == 4
    target = schema.requests[rf.Address("items", "target")]
    assert (target.n_heads, target.n_linear, target.dropout, target.decoder_position) == (4, 1, None, None)
    assert schema.requests[rf.Address("items", "implicit")].n_heads == 4


def test_reused_nested_definitions_remain_unresolved_and_independent():
    leaf = rf.Category(topk=[2], predict=True)
    definition = rf.Branch(length=3, child=rf.Branch(target=leaf))
    before = definition.model_dump()
    supplied = definition.model_fields_set.copy()
    small = resolve(SMALL, first=definition, second=definition)
    large = resolve(MEDIUM, first=definition)

    assert definition.model_dump() == before
    assert definition.model_fields_set == supplied
    assert definition.name is None and definition.parent is None
    assert leaf.name is None and leaf.parent is None
    assert small.branches[rf.Address("first", "child")].reduction.n_outputs == 4
    assert large.branches[rf.Address("first", "child")].reduction.n_outputs == 1
    small.requests[rf.Address("first", "child", "target")].topk.append(3)
    assert small.requests[rf.Address("second", "child", "target")].topk == [2]
    assert large.requests[rf.Address("first", "child", "target")].topk == [2]
    assert leaf.topk == [2]


def test_late_extension_uses_common_profile_without_losing_extension_fields():
    extension = rf.Extension(name="preset_extension", types=(float,))
    try:

        @extension.register(rf.Component.Request)
        class Request(rf.RequestBase):
            type: Literal["preset_extension"] = "preset_extension"
            scale: float = pydantic.Field(default=1.0, gt=0)
            fields: int = 7

        schema = resolve(MEDIUM, custom=Request(scale=3, fields=9), items=rf.Branch(custom=Request))
        request = schema.requests[rf.Address("custom")]
        assert isinstance(request, Request)
        assert (request.scale, request.fields, request.n_heads) == (3, 9, 4)
        assert schema.requests[rf.Address("items", "custom")].n_heads == 4
        assert rf.Schema.model_validate_json(schema.model_dump_json()).model_dump() == schema.model_dump()
    finally:
        rf.TENSORFIELDS.pop("preset_extension", None)


def test_profile_words_remain_available_as_ordinary_child_names():
    schema = resolve(SMALL, preset=rf.Number, defaults=rf.Number, size=rf.Number, md=rf.Number)
    assert list(schema.requests) == [rf.Address("preset"), rf.Address("defaults"), rf.Address("size"), rf.Address("md")]


def test_policy_snapshot_is_frozen_and_can_default_new_nodes_after_restore():
    restored = Preset.model_validate_json(MEDIUM.model_dump_json())
    assert restored == MEDIUM
    with pytest.raises(pydantic.ValidationError, match="frozen"):
        restored.d_model = 64
    with pytest.raises(pydantic.ValidationError, match="frozen"):
        restored.branch.n_heads = 4
    with pytest.raises(pydantic.ValidationError, match="frozen"):
        restored.branch.reduction.n_outputs = 1

    definition = rf.Branch(value=rf.Number, child=rf.Branch(target=rf.Category(n_heads=4)))
    live = bind_tree_field("added", definition, defaults=MEDIUM.defaults)
    loaded = bind_tree_field("added", definition, defaults=restored.defaults)
    assert live.model_dump() == loaded.model_dump()
    assert loaded.n_heads == 4
    assert loaded.fields[0].n_heads == 4
    assert loaded.fields[1].fields[0].n_heads == 4


def test_preset_construction_and_growth_validate_each_bound_leaf_once(monkeypatch):
    visits = []
    allocations = []

    def allocate():
        allocations.append(len(allocations))
        return allocations[-1]

    class TracedNumber(rf.Number):
        generation: int = pydantic.Field(default_factory=allocate)
        scales: list[float] = pydantic.Field(default_factory=lambda: [1.0])

        @pydantic.model_validator(mode="after")
        def check_visit(self):
            visits.append((self.name, self.n_heads))
            return self

    leaf = TracedNumber(ffnx=8, dropout=None)
    definition = rf.Branch(child=rf.Branch(value=leaf))
    original = definition.model_dump()
    supplied = [(node, node.model_fields_set.copy()) for node in (definition, *definition.descendants, leaf)]
    values = SMALL.model_dump()
    values["name"] = "traced-number"
    values["root"]["ffnx"] = 4
    values["branch"]["ffnx"] = 3
    values["leaf"]["ffnx"] = 2
    profile = Preset.model_validate(values)
    monkeypatch.setattr("relflow.presets.registry.PRESETS", {})
    rf.presets.register(profile)

    visits.clear()
    model = rf.Model(preset=profile.name, d_model=16, first=definition, second=definition, bare=TracedNumber)
    assert len(visits) == 3
    assert all(heads == 4 for _, heads in visits)
    assert allocations == [0, 1]
    first = model.schema.requests["/first/child/value"]
    second = model.schema.requests["/second/child/value"]
    assert type(first) is type(second) is TracedNumber
    assert first.generation == second.generation == leaf.generation == 0
    assert first.ffnx == second.ffnx == 8
    assert first.dropout is second.dropout is None
    assert model.schema.requests["/bare"].ffnx == 2
    first.scales.append(2.0)
    assert second.scales == leaf.scales == [1.0]

    visits.clear()
    model.extend(rf.where("address") == "/", added=definition, bare_added=TracedNumber)
    assert len(visits) == 2
    assert all(heads == 4 for _, heads in visits)
    assert allocations == [0, 1, 2]
    added = model.schema.requests["/added/child/value"]
    assert type(added) is TracedNumber
    assert added.generation == 0 and added.scales == [1.0]
    assert added.parent is model.schema.branches["/added/child"]
    assert model.schema.branches["/added"].parent is model.schema.fields
    assert definition.model_dump() == original
    assert definition.parent is leaf.parent is None
    assert all(node.model_fields_set == fields for node, fields in supplied)


@pytest.mark.parametrize(
    ("options", "address"),
    [
        ({"d_model": 30, "value": rf.Number}, "/"),
        (
            {"d_model": 24, "n_heads": 4, "items": rf.Branch(n_heads=10, value=rf.Number)},
            "/items",
        ),
        ({"d_model": 24, "target": rf.Number(predict=True, n_heads=10)}, "/target"),
        ({"reduction": rf.Attention(n_heads=6), "value": rf.Number}, "/"),
    ],
)
def test_effective_attention_geometry_reports_address_and_values(options, address):
    with pytest.raises(ValueError) as error:
        resolve(MEDIUM, **options)
    message = str(error.value)
    assert repr(address) in message
    assert "d_model=" in message and "n_heads=" in message
    assert "override" in message


def test_head_geometry_only_applies_to_actual_attention_modules():
    schema = resolve(
        SMALL,
        d_model=1,
        attention=False,
        mixer=None,
        reduction=rf.Mean(),
        input=rf.Number,
        target=rf.Number(predict=True, pooling="mean"),
    )
    assert schema.d_model == 1

    scalar = resolve(
        SMALL,
        d_model=2,
        n_heads=2,
        attention=False,
        mixer=None,
        reduction=rf.Attention(position=False),
        target=rf.Number(predict=True, n_heads=2),
    )
    assert scalar.d_model == 2
    with pytest.raises(ValueError, match="leaf '/items/target'.*at least 2 dimensions"):
        resolve(
            SMALL,
            d_model=2,
            attention=False,
            mixer=None,
            reduction=rf.Mean(),
            items=rf.Branch(length=2, attention=False, mixer=None, reduction=None, target=rf.Number(predict=True)),
        )
