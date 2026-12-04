import pydantic
import pytest

import relflow as rf
from relflow.structs.enums import Overflow


def test_branch_defaults_keep_cells_transformer_and_bidirectional():
    branch = rf.Branch(length=4, value=rf.Number)
    assert branch.tokens is rf.Token.cells
    assert branch.mixer == rf.Transformer()
    assert branch.direction is rf.Direction.bidirectional


def test_every_option_is_dumped_like_any_other():
    dumped = rf.Branch(length=4, value=rf.Number).model_dump(mode="json")
    assert dumped["tokens"] == "cells" and dumped["mixer"] == {
        "type": "transformer",
        "n_layers": 1,
        "n_heads": None,
        "attention": "mha",
    }
    assert dumped["direction"] == "bidirectional"


def test_branch_options_round_trip_through_dumps():
    branch = rf.Branch(
        length=4, tokens="rows", mixer=rf.Conv(n_blocks=2), direction=rf.Direction.causal, value=rf.Number
    )
    restored = rf.Branch.model_validate(branch.model_dump(mode="json"))
    assert restored.tokens is rf.Token.rows
    assert restored.mixer == rf.Conv(n_blocks=2)
    assert restored.direction is rf.Direction.causal


def test_mixer_none_round_trips_and_replaces_the_chronological_conv():
    branch = rf.Branch.chronological(length=4, mixer=None, value=rf.Number)
    assert branch.mixer is None and branch.tokens is rf.Token.rows and branch.direction is rf.Direction.causal
    dumped = branch.model_dump(mode="json")
    assert dumped["mixer"] is None and rf.Branch.model_validate(dumped).mixer is None


def test_unknown_direction_is_rejected():
    with pytest.raises(pydantic.ValidationError, match="bidirectional"):
        rf.Branch(direction="sideways", value=rf.Number)


def test_unknown_tokens_are_rejected():
    with pytest.raises(pydantic.ValidationError, match="rows"):
        rf.Branch(tokens="steps", value=rf.Number)


@pytest.mark.parametrize(
    "options",
    [{"mixer": rf.Conv()}, {"direction": "causal"}, {"task": rf.contrast()}],
    ids=["conv", "causal", "contrast"],
)
def test_options_that_read_one_token_per_row_imply_row_tokens(options):
    assert rf.Branch(length=4, value=rf.Number, **options).tokens is rf.Token.rows
    assert rf.Branch(length=4, value=rf.Number).tokens is rf.Token.cells


def test_conv_rejects_explicit_cell_tokens():
    with pytest.raises(ValueError, match="tokens='cells' and mixer=Conv"):
        rf.Branch(length=4, tokens="cells", mixer=rf.Conv(), value=rf.Number)


@pytest.mark.parametrize("length, blocks", [(4, 1), (12, 2), (253, 6), (336, 7), (None, 6)])
def test_conv_depth_defaults_to_the_fewest_blocks_that_see_the_capacity(length, blocks):
    assert rf.Branch.chronological(length=length, value=rf.Number).mixer == rf.Conv(n_blocks=blocks)
    assert rf.Branch.chronological(length=length, mixer=rf.Conv(n_blocks=3), value=rf.Number).mixer.n_blocks == 3


def test_conv_depth_covers_the_forecast_rows():
    task = rf.forecast(horizon=6, targets="value")
    assert rf.Branch.chronological(length=250, task=task, value=rf.Number).mixer.n_blocks == 7


def test_causal_rejects_explicit_cell_tokens():
    with pytest.raises(ValueError, match="tokens='cells' and direction='causal'"):
        rf.Branch(length=4, tokens="cells", direction=rf.Direction.causal, value=rf.Number)


def test_causal_branch_rejects_a_target_in_a_child_branch():
    child = rf.Branch(length=2, y=rf.Number(predict=True))
    parent = rf.Branch(length=4, tokens="rows", direction=rf.Direction.causal, x=rf.Number, parts=child)
    with pytest.raises(ValueError, match="'/ev/parts/y'.*causal branch '/ev'.*move the target"):
        rf.Model(d_model=8, n_heads=2, ev=parent)


def test_causal_branch_accepts_a_target_on_itself():
    branch = rf.Branch(length=4, tokens="rows", direction=rf.Direction.causal, x=rf.Number, y=rf.Number(predict=True))
    rf.Model(d_model=8, n_heads=2, ev=branch)


def test_row_tokens_require_reduced_child_branches():
    with pytest.raises(ValueError, match="tokens='rows'.*'parts'.*reduction"):
        rf.Branch(length=4, tokens="rows", parts=rf.Branch(length=2, reduction=None, x=rf.Number))


def test_direction_is_rejected_on_the_model_root():
    payload = rf.Model(d_model=8, n_heads=2, x=rf.Number).schema.model_dump(mode="json")
    payload["fields"].update(direction="causal", tokens="rows")
    with pytest.raises(ValueError, match="direction applies to child branches"):
        rf.Schema.model_validate(payload)


def test_option_named_children_go_through_fields():
    branch = rf.Branch(length=2, fields={"tokens": rf.Category, "direction": rf.Number})
    assert [field.name for field in branch.fields] == ["tokens", "direction"]
    assert branch.tokens is rf.Token.cells


def test_chronological_fills_defaults():
    branch = rf.Branch.chronological(length=336, value=rf.Number)
    assert type(branch) is rf.Branch
    assert branch.length == 336 and branch.overflow is Overflow.tail
    assert branch.tokens is rf.Token.rows and branch.mixer == rf.Conv(n_blocks=7)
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
    with pytest.raises(ValueError, match="tokens='cells' and mixer=Conv"):
        rf.Branch.chronological(length=8, tokens="cells", value=rf.Number)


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
    assert branch.tokens is rf.Token.rows and branch.mixer == rf.Conv(n_blocks=7)
    assert branch.direction is rf.Direction.causal and branch.overflow is Overflow.tail
    assert branch.length == 336 and branch.task == task


def test_chronological_on_a_declared_branch_class_lets_explicit_options_win():
    assert declared(direction=rf.Direction.bidirectional).direction is rf.Direction.bidirectional
