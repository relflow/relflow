import typing

import relflow as rf
from relflow.architecture.encoder import BranchEncoder
from relflow.architecture.grain import grains
from relflow.structs.grain import GrainConfig


def test_every_grain_setting_has_a_builder():
    union = typing.get_args(typing.get_args(GrainConfig)[0])
    assert set(union) == set(grains)


def test_leaves_grain_keeps_parcels_and_adds_no_state():
    schema = rf.Schema.from_tree(d_model=16, n_layers=1, n_heads=4, a=rf.Number, b=rf.Number)
    encoder = BranchEncoder(schema=schema, address="/")
    parcels = [object()]
    assert encoder.grain(parcels, items=1) is parcels
    assert not any(name.startswith("grain") for name, _ in encoder.named_modules())
