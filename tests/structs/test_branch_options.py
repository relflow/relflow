import pydantic
import pytest

import relflow as rf
from relflow.structs.enums import Overflow


def test_branch_defaults_keep_cells_transformer_and_bidirectional():
    branch = rf.Branch(length=4, value=rf.Number)
    assert branch.grain is rf.Grain.cells
    assert branch.mixer == rf.Transformer()
    assert branch.direction is rf.Direction.bidirectional


def test_every_option_is_dumped_like_any_other():
    dumped = rf.Branch(length=4, value=rf.Number).model_dump(mode="json")
    assert dumped["grain"] == "cells" and dumped["mixer"] == {"type": "transformer"}
    assert dumped["direction"] == "bidirectional"


def test_branch_options_round_trip_through_dumps():
    branch = rf.Branch(
        length=4, grain="steps", mixer=rf.Conv(n_blocks=2), direction=rf.Direction.causal, value=rf.Number
    )
    restored = rf.Branch.model_validate(branch.model_dump(mode="json"))
    assert restored.grain is rf.Grain.steps
    assert restored.mixer == rf.Conv(n_blocks=2)
    assert restored.direction is rf.Direction.causal


def test_unknown_direction_is_rejected():
    with pytest.raises(pydantic.ValidationError, match="bidirectional"):
        rf.Branch(direction="sideways", value=rf.Number)


def test_unknown_grain_is_rejected():
    with pytest.raises(pydantic.ValidationError, match="steps"):
        rf.Branch(grain="rows", value=rf.Number)


def test_conv_requires_steps():
    with pytest.raises(ValueError, match="mixer=Conv.*requires grain='steps'"):
        rf.Branch(length=4, mixer=rf.Conv(), value=rf.Number)


def test_causal_requires_steps():
    with pytest.raises(ValueError, match="direction='causal'.*requires grain='steps'"):
        rf.Branch(length=4, direction=rf.Direction.causal, value=rf.Number)


def test_causal_branch_rejects_a_target_in_a_child_branch():
    child = rf.Branch(length=2, y=rf.Number(predict=True))
    parent = rf.Branch(length=4, grain="steps", direction=rf.Direction.causal, x=rf.Number, parts=child)
    with pytest.raises(ValueError, match="'/ev/parts/y'.*causal branch '/ev'.*move the target"):
        rf.Model(d_model=8, n_layers=1, n_heads=2, ev=parent)


def test_causal_branch_accepts_a_target_on_itself():
    branch = rf.Branch(length=4, grain="steps", direction=rf.Direction.causal, x=rf.Number, y=rf.Number(predict=True))
    rf.Model(d_model=8, n_layers=1, n_heads=2, ev=branch)


def test_steps_requires_reduced_child_branches():
    with pytest.raises(ValueError, match="grain='steps'.*'parts'.*reduction"):
        rf.Branch(length=4, grain="steps", parts=rf.Branch(length=2, reduction=None, x=rf.Number))


def test_direction_is_rejected_on_the_model_root():
    payload = rf.Model(d_model=8, n_layers=1, n_heads=2, x=rf.Number).schema.model_dump(mode="json")
    payload["fields"].update(direction="causal", grain="steps")
    with pytest.raises(ValueError, match="direction applies to child branches"):
        rf.Schema.model_validate(payload)


def test_option_named_children_go_through_fields():
    branch = rf.Branch(length=2, fields={"grain": rf.Category, "direction": rf.Number})
    assert [field.name for field in branch.fields] == ["grain", "direction"]
    assert branch.grain is rf.Grain.cells


def test_chronological_fills_defaults():
    branch = rf.Branch.chronological(length=336, value=rf.Number)
    assert type(branch) is rf.Branch
    assert branch.length == 336 and branch.overflow is Overflow.tail
    assert branch.grain is rf.Grain.steps and branch.mixer == rf.Conv()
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
    with pytest.raises(ValueError, match="mixer=Conv.*requires grain='steps'"):
        rf.Branch.chronological(length=8, grain="cells", value=rf.Number)


class ETT(rf.Branch):
    at = rf.Index(query="date", granularity="hours")
    promotion = rf.Boolean
    HUFL = rf.Number
    OT = rf.Number


def declared(**options) -> rf.Branch:
    class Forecaster(rf.Model):
        ett = ETT.chronological(length=336, **options)

    return Forecaster(preset="small").schema.fields.fields[0]


def test_chronological_on_a_declared_branch_class_keeps_children_and_defaults():
    task = rf.forecast(horizon=24, targets=("OT",), known=("promotion",))
    branch = declared(task=task)
    assert [field.name for field in branch.fields] == ["at", "promotion", "HUFL", "OT"]
    assert branch.grain is rf.Grain.steps and branch.mixer == rf.Conv()
    assert branch.direction is rf.Direction.causal and branch.overflow is Overflow.tail
    assert branch.length == 336 and branch.task == task


def test_chronological_on_a_declared_branch_class_lets_explicit_options_win():
    assert declared(direction=rf.Direction.bidirectional).direction is rf.Direction.bidirectional
