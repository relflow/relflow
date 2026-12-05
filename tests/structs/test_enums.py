from relflow.structs.enums import Strata


def test_strata_normalizes_strings():
    assert Strata.normalize(" TRAIN ") is Strata.train
    assert Strata.normalize(Strata.predict) is Strata.predict


def test_strata_expands_scalar_and_mapping_values():
    assert Strata.expand("all", default="default")[Strata.test] == "all"

    expanded = Strata.expand({"TRAIN": 1}, default=0)
    assert expanded[Strata.train] == 1
    assert expanded[Strata.validate] == 0
