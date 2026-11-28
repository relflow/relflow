import pydantic
import pytest

import relflow as rf
from relflow.structs.enums import Overflow


def test_branch_defaults_keep_coordinates_transformer_and_bidirectional():
    branch = rf.Branch(length=4, value=rf.Number)
    assert branch.grain == rf.Leaves()
    assert branch.mixer == rf.Transformer()
    assert branch.direction is rf.Direction.bidirectional


def test_default_options_are_omitted_from_dumps():
    for mode in ("python", "json"):
        assert {"grain", "mixer", "direction"}.isdisjoint(rf.Branch(length=4, value=rf.Number).model_dump(mode=mode))


def test_branch_options_round_trip_through_dumps():
    branch = rf.Branch(
        length=4, grain=rf.Steps(), mixer=rf.Conv(n_blocks=2), direction=rf.Direction.causal, value=rf.Number
    )
    restored = rf.Branch.model_validate(branch.model_dump(mode="json"))
    assert restored.grain == rf.Steps()
    assert restored.mixer == rf.Conv(n_blocks=2)
    assert restored.direction is rf.Direction.causal


def test_unknown_direction_is_rejected():
    with pytest.raises(pydantic.ValidationError, match="bidirectional"):
        rf.Branch(direction="sideways", value=rf.Number)


def test_conv_requires_steps():
    with pytest.raises(ValueError, match="mixer=Conv.*requires grain=Steps"):
        rf.Branch(length=4, mixer=rf.Conv(), value=rf.Number)


def test_steps_requires_reduced_child_branches():
    with pytest.raises(ValueError, match="grain=Steps.*'parts'.*reduction"):
        rf.Branch(length=4, grain=rf.Steps(), parts=rf.Branch(length=2, reduction=None, x=rf.Number))


def test_direction_is_rejected_on_the_model_root():
    payload = rf.Model(d_model=8, n_layers=1, n_heads=2, x=rf.Number).schema.model_dump(mode="json")
    payload["fields"]["direction"] = "causal"
    with pytest.raises(ValueError, match="direction applies to child branches"):
        rf.Schema.model_validate(payload)


def test_option_named_children_go_through_fields():
    branch = rf.Branch(length=2, fields={"grain": rf.Category, "direction": rf.Number})
    assert [field.name for field in branch.fields] == ["grain", "direction"]
    assert branch.grain == rf.Leaves()


def test_chronological_fills_defaults():
    branch = rf.Branch.chronological(length=336, value=rf.Number)
    assert type(branch) is rf.Branch
    assert branch.length == 336 and branch.overflow is Overflow.tail
    assert branch.grain == rf.Steps() and branch.mixer == rf.Conv()
    assert branch.direction is rf.Direction.causal


def test_chronological_unbounded_keeps_overflow_none():
    assert rf.Branch.chronological(value=rf.Number).overflow is None


def test_chronological_explicit_options_win():
    branch = rf.Branch.chronological(
        length=8, overflow="head", mixer=rf.Transformer(), direction=rf.Direction.bidirectional, value=rf.Number
    )
    assert branch.overflow is Overflow.head and branch.mixer == rf.Transformer()
    assert branch.direction is rf.Direction.bidirectional


def test_chronological_rejects_conv_with_coordinates():
    with pytest.raises(ValueError, match="mixer=Conv.*requires grain=Steps"):
        rf.Branch.chronological(length=8, grain=rf.Leaves(), value=rf.Number)
