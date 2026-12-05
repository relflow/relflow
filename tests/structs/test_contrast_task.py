"""The contrast task declares its crops and weight on a step branch."""

from textwrap import dedent

import pytest

import relflow as rf
from relflow.structs.tasks import restore_task


def history(**options) -> rf.Branch:
    options = {"length": 6, "fieldwise": False} | options
    return rf.Branch(y=rf.Number, x=rf.Number, **options)


def model(**options) -> rf.Model:
    return rf.Model(preset="small", d_model=16, history=history(**options))


def test_defaults_and_round_trip_through_every_serializer(tmp_path):
    task = rf.contrast(width=4, overlap=0.25, mask=0.1, weight=2.0)
    assert (task.kind, task.width, task.overlap, task.mask, task.weight) == ("contrast", 4, 0.25, 0.1, 2.0)
    assert rf.contrast() == rf.Contrast(width=None, overlap=0.5, mask=0.5, weight=1.0)
    assert restore_task(task.model_dump()) == task
    built = model(task=task)
    restored = rf.Schema.model_validate_json(built.schema.model_dump_json())
    assert restored.branches["/history"].task == task
    path = tmp_path / "model.yaml"
    path.write_text(
        dedent(
            """
            d_model: 16
            mixer: {type: transformer, n_layers: 1}
            n_heads: 2
            fields:
              history:
                type: branch
                length: 6
                fieldwise: false
                task: {kind: contrast, width: 4, overlap: 0.25, mask: 0.1, weight: 2.0}
                fields:
                  y: {type: number}
            """
        ),
        encoding="utf-8",
    )
    assert rf.Model.from_yaml(path).schema.branches["/history"].task == task


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"width": 0}, "greater than 0"),
        ({"width": 1.5}, "valid integer"),
        ({"overlap": 0.0}, "greater than 0"),
        ({"overlap": 1.0}, "less than 1"),
        ({"mask": 1.0}, "less than 1"),
        ({"mask": -0.1}, "greater than or equal to 0"),
        ({"weight": 0.0}, "greater than 0"),
    ],
)
def test_declaration_errors_name_the_option(options, match):
    with pytest.raises(ValueError, match=match):
        rf.contrast(**options)


def test_options_are_keyword_only():
    with pytest.raises(TypeError):
        rf.contrast(4)  # pyrefly: ignore [bad-argument-count]


def test_placement_rejects_a_leaf_and_the_model_root():
    task = rf.contrast()
    with pytest.raises(ValueError, match="requires a child branch.*received leaf"):
        rf.Number(task=task)
    with pytest.raises(ValueError, match="requires a child branch.*model root"):
        rf.Model(preset="small", task=task, y=rf.Number)


def test_branch_needs_row_tokens():
    with pytest.raises(ValueError, match="branch '/history'.*sets fieldwise=True"):
        model(task=rf.contrast(), fieldwise=True)


def test_a_branch_declares_one_contrast():
    with pytest.raises(ValueError, match="more than one contrast"):
        model(task=(rf.contrast(), rf.contrast(width=2)))


def test_contrast_compiles_no_field_selection_and_keeps_every_leaf_visible():
    built = model(task=rf.contrast())
    assert built.schema.branches["/history"].contrast == rf.contrast(width=4)
    assert built.schema.tasks == () and built.schema.objectives == []
    assert built.schema.branches["/history"].capacity == 6


def test_contrast_combines_with_reconstruction_and_forecast():
    built = model(
        overflow="tail",
        task=(rf.contrast(), rf.reconstruct(ignore="y"), rf.forecast(horizon=2, targets="y")),
    )
    kinds = [binding.task.kind for binding in built.schema.tasks]
    assert sorted(kinds) == ["forecast", "reconstruct"]


@pytest.mark.parametrize(
    "length, overlap, width", [(6, 0.5, 4), (12, 0.5, 8), (12, 0.25, 6), (400, 0.5, 128), (None, 0.5, 128)]
)
def test_an_unset_width_takes_the_widest_two_crops_that_fit_the_branch(length, overlap, width):
    branch = rf.Branch(length=length, task=rf.contrast(overlap=overlap), y=rf.Number)
    assert branch.contrast is not None and branch.contrast.width == width
    assert rf.Branch(length=length, task=rf.contrast(width=3), y=rf.Number).contrast == rf.contrast(width=3)
