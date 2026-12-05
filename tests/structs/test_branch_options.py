import pydantic
import pytest

import relflow as rf
from relflow.structs.enums import Overflow


def test_branch_defaults_keep_cells_transformer_and_bidirectional():
    branch = rf.Branch(length=4, value=rf.Number)
    assert branch.fieldwise is True
    assert branch.mixer == rf.Transformer()
    assert branch.causal is False


def test_every_option_is_dumped_like_any_other():
    dumped = rf.Branch(length=4, value=rf.Number).model_dump(mode="json")
    assert dumped["fieldwise"] is True and dumped["mixer"] == {
        "type": "transformer",
        "n_layers": 1,
        "n_heads": None,
        "kv_heads": None,
    }
    assert dumped["causal"] is False


def test_branch_options_round_trip_through_dumps():
    branch = rf.Branch(length=4, fieldwise=False, mixer=rf.Conv(n_blocks=2), causal=True, value=rf.Number)
    restored = rf.Branch.model_validate(branch.model_dump(mode="json"))
    assert restored.fieldwise is False
    assert restored.mixer == rf.Conv(n_blocks=2)
    assert restored.causal is True


def test_mixer_none_round_trips_and_replaces_the_chronological_conv():
    branch = rf.Branch.chronological(length=4, mixer=None, value=rf.Number)
    assert branch.mixer is None and branch.fieldwise is False and branch.causal is True
    dumped = branch.model_dump(mode="json")
    assert dumped["mixer"] is None and rf.Branch.model_validate(dumped).mixer is None


def test_causal_must_be_a_boolean():
    with pytest.raises(pydantic.ValidationError, match="boolean"):
        rf.Branch(causal="sideways", value=rf.Number)


def test_fieldwise_must_be_a_boolean():
    with pytest.raises(pydantic.ValidationError, match="boolean"):
        rf.Branch(fieldwise="rows", value=rf.Number)


@pytest.mark.parametrize(
    "options",
    [{"mixer": rf.Conv()}, {"causal": True}, {"task": rf.contrast()}],
    ids=["conv", "causal", "contrast"],
)
def test_options_that_read_one_token_per_row_imply_row_tokens(options):
    assert rf.Branch(length=4, value=rf.Number, **options).fieldwise is False
    assert rf.Branch(length=4, value=rf.Number).fieldwise is True


def test_conv_rejects_explicit_cell_tokens():
    with pytest.raises(ValueError, match="fieldwise=True and mixer=Conv"):
        rf.Branch(length=4, fieldwise=True, mixer=rf.Conv(), value=rf.Number)


@pytest.mark.parametrize("length, blocks", [(4, 1), (12, 2), (253, 6), (336, 7), (None, 6)])
def test_conv_depth_defaults_to_the_fewest_blocks_that_see_the_capacity(length, blocks):
    assert rf.Branch.chronological(length=length, value=rf.Number).mixer == rf.Conv(n_blocks=blocks)
    assert rf.Branch.chronological(length=length, mixer=rf.Conv(n_blocks=3), value=rf.Number).mixer.n_blocks == 3


def test_conv_depth_covers_the_forecast_rows():
    task = rf.forecast(horizon=6, targets="value")
    assert rf.Branch.chronological(length=250, task=task, value=rf.Number).mixer.n_blocks == 7


def test_causal_rejects_explicit_cell_tokens():
    with pytest.raises(ValueError, match="fieldwise=True and causal=True"):
        rf.Branch(length=4, fieldwise=True, causal=True, value=rf.Number)


def test_causal_branch_rejects_a_target_in_a_child_branch():
    child = rf.Branch(length=2, y=rf.Number(predict=True))
    parent = rf.Branch(length=4, fieldwise=False, causal=True, x=rf.Number, parts=child)
    with pytest.raises(ValueError, match="'/ev/parts/y'.*causal branch '/ev'.*move the target"):
        rf.Model(d_model=8, n_heads=2, ev=parent)


def test_causal_branch_accepts_a_target_on_itself():
    branch = rf.Branch(length=4, fieldwise=False, causal=True, x=rf.Number, y=rf.Number(predict=True))
    rf.Model(d_model=8, n_heads=2, ev=branch)


def test_row_tokens_require_reduced_child_branches():
    with pytest.raises(ValueError, match="fieldwise=False.*'parts'.*reduction"):
        rf.Branch(length=4, fieldwise=False, parts=rf.Branch(length=2, reduction=None, x=rf.Number))


def test_causal_is_rejected_on_the_model_root():
    payload = rf.Model(d_model=8, n_heads=2, x=rf.Number).schema.model_dump(mode="json")
    payload["fields"].update(causal=True, fieldwise=False)
    with pytest.raises(ValueError, match="causal applies to child branches"):
        rf.Schema.model_validate(payload)


def test_option_named_children_go_through_fields():
    branch = rf.Branch(length=2, fields={"fieldwise": rf.Category, "causal": rf.Number})
    assert [field.name for field in branch.fields] == ["fieldwise", "causal"]
    assert branch.fieldwise is True


def test_chronological_fills_defaults():
    branch = rf.Branch.chronological(length=336, value=rf.Number)
    assert type(branch) is rf.Branch
    assert branch.length == 336 and branch.overflow is Overflow.tail
    assert branch.fieldwise is False and branch.mixer == rf.Conv(n_blocks=7)
    assert branch.causal is True


def test_chronological_unbounded_keeps_every_row():
    assert rf.Branch.chronological(value=rf.Number).length is None


def test_chronological_explicit_options_win():
    branch = rf.Branch.chronological(length=8, overflow="head", mixer=rf.Transformer(), causal=False, value=rf.Number)
    assert branch.overflow is Overflow.head and branch.mixer == rf.Transformer()
    assert branch.causal is False


def test_chronological_rejects_conv_with_coordinates():
    with pytest.raises(ValueError, match="fieldwise=True and mixer=Conv"):
        rf.Branch.chronological(length=8, fieldwise=True, value=rf.Number)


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
    assert branch.fieldwise is False and branch.mixer == rf.Conv(n_blocks=7)
    assert branch.causal is True and branch.overflow is Overflow.tail
    assert branch.length == 336 and branch.task == task


def test_chronological_on_a_declared_branch_class_lets_explicit_options_win():
    assert declared(causal=False).causal is False


def test_cross_implies_no_attention_between_fields_and_rejects_both():
    assert rf.Branch(length=4, cross=True, value=rf.Number).attention is False
    assert rf.Branch(length=4, value=rf.Number).attention is True
    with pytest.raises(ValueError, match="cross=True and attention=True"):
        rf.Branch(length=4, cross=True, attention=True, value=rf.Number)


def test_transformer_kv_heads_must_divide_the_query_heads():
    with pytest.raises(ValueError, match=r"kv_heads=3 must divide its n_heads=4"):
        rf.Schema.from_tree(d_model=16, n_heads=4, mixer=rf.Transformer(kv_heads=3), value=rf.Number)
    schema = rf.Schema.from_tree(d_model=16, n_heads=4, mixer=rf.Transformer(kv_heads=2), value=rf.Number)
    assert schema.fields.mixer == rf.Transformer(kv_heads=2)


def test_leaf_pooling_reuses_the_reduction_settings_but_not_their_output_count():
    assert rf.Number(predict=True).pooling == rf.Attention()
    assert rf.Number(predict=True, pooling=rf.Mean()).pooling == rf.Mean()
    with pytest.raises(ValueError, match="takes its outputs from its target shape"):
        rf.Number(predict=True, pooling=rf.Attention(n_outputs=2))
