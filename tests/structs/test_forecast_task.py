"""The forecast task declares its rows, roles and bounds on a child branch."""

from textwrap import dedent

import pytest

import relflow as rf
from relflow.structs.tasks import restore_task


def history(**options) -> rf.Branch:
    options = {"length": 6, "overflow": "tail"} | options
    return rf.Branch(y=rf.Number, x=rf.Number, k=rf.Number, at=rf.Index, **options)


def model(**options) -> rf.Model:
    return rf.Model(preset="small", d_model=16, history=history(**options))


def test_factory_accepts_one_name_and_round_trips_through_every_serializer(tmp_path):
    task = rf.forecast(horizon=2, targets="y", known=("k",))
    assert task.targets == ("y",) and task.known == ("k",) and task.kind == "forecast"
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
                overflow: tail
                task: {kind: forecast, horizon: 2, targets: [y], known: [k]}
                fields:
                  y: {type: number}
                  k: {type: number}
            """
        ),
        encoding="utf-8",
    )
    assert rf.Model.from_yaml(path).schema.branches["/history"].task == task


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"horizon": 0, "targets": "y"}, "greater than 0"),
        ({"horizon": 1.5, "targets": "y"}, "valid integer"),
        ({"horizon": 2, "targets": ()}, "at least one"),
        ({"horizon": 2, "targets": ("y", "y")}, "distinct"),
        ({"horizon": 2, "targets": 3}, "direct child name"),
        ({"horizon": 2, "targets": "y", "known": ("y",)}, "both targets and known"),
    ],
)
def test_declaration_errors_name_the_option(options, match):
    with pytest.raises(ValueError, match=match):
        rf.forecast(**options)


def test_placement_rejects_a_leaf_and_the_model_root():
    task = rf.forecast(horizon=2, targets="y")
    with pytest.raises(ValueError, match="requires a child branch.*received leaf"):
        rf.Number(task=task)
    with pytest.raises(ValueError, match="requires a child branch.*model root"):
        rf.Model(preset="small", task=task, y=rf.Number)


@pytest.mark.parametrize("options", [{"overflow": "head"}, {"overflow": "error"}, {"length": None, "overflow": None}])
def test_branch_needs_a_finite_length_and_recent_rows(options):
    with pytest.raises(ValueError, match="most recent rows.*finite length"):
        model(task=rf.forecast(horizon=2, targets="y"), **options)


@pytest.mark.parametrize("overflow", ["tail", "random"])
def test_recent_row_overflows_are_accepted(overflow):
    built = model(task=rf.forecast(horizon=2, targets="y"), overflow=overflow)
    assert built.schema.branches["/history"].capacity == 8


@pytest.mark.parametrize(
    ("task", "match"),
    [
        (rf.forecast(horizon=2, targets="missing"), "direct leaf children.*'missing'"),
        (rf.forecast(horizon=2, targets="at"), "direct leaf children.*'at'"),
        (rf.forecast(horizon=2, targets="y", known="at"), "known must be direct leaf children.*'at'"),
        (rf.forecast(horizon=2, targets="y", known="nested"), "known must be direct leaf children.*'nested'"),
    ],
)
def test_roles_are_direct_leaf_children(task, match):
    nested = rf.Branch(length=2, z=rf.Number)
    with pytest.raises(ValueError, match=match):
        rf.Model(preset="small", history=history(task=task, nested=nested))


def test_a_branch_declares_one_forecast():
    with pytest.raises(ValueError, match="more than one forecast"):
        model(task=(rf.forecast(horizon=2, targets="y"), rf.forecast(horizon=1, targets="x")))


def test_only_targets_are_answers_and_reconstruction_of_other_leaves_combines():
    built = model(task=(rf.forecast(horizon=2, targets="y", known="k"), rf.reconstruct(ignore=("y", "k", "at"))))
    forecast, reconstruction = built.schema.tasks
    assert forecast.targets == ("/history/y",) and reconstruction.targets == ("/history/x",)
    assert built.schema.decodes == ["/history/y", "/history/x"]


def test_forecast_and_reconstruction_of_the_same_target_conflict():
    with pytest.raises(ValueError, match="task conflict.*forecast.*reconstruct.*same answers at /history/y"):
        model(task=(rf.forecast(horizon=2, targets="y"), rf.reconstruct(ignore=("x", "k", "at"))))


def test_roles_cannot_be_deleted_from_the_branch():
    built = model(task=rf.forecast(horizon=2, targets="y", known="k"))
    for name in ("y", "k"):
        with pytest.raises(ValueError, match=rf"remove child '/history/{name}' that the forecast task of branch"):
            built.delete(rf.where("address") == f"/history/{name}")


@pytest.mark.parametrize("role", ["targets", "known"])
def test_roles_cannot_read_an_ancestor_row(role):
    task = rf.forecast(horizon=2, **({"targets": "y"} | {role: "k"}))
    ancestral = rf.Branch(length=6, overflow="tail", task=task, y=rf.Number, k=rf.Number(query="../k"))
    with pytest.raises(ValueError, match=r"leaf '/history/k' reads '\.\./k' from an ancestor row"):
        rf.Model(preset="small", history=ancestral)
