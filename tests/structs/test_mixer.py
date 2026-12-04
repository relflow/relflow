import pydantic
import pytest

import relflow as rf


def test_mixer_settings_are_frozen_tagged_values():
    assert rf.Transformer().model_dump(mode="json") == {
        "type": "transformer",
        "n_layers": 1,
        "n_heads": None,
        "attention": "mha",
    }
    assert rf.Transformer(n_layers=2, attention="gqa").attention is rf.AttentionMode.gqa
    assert rf.Conv().model_dump() == {"type": "conv", "n_blocks": None}
    for invalid in (0, True, 1.5):
        with pytest.raises(pydantic.ValidationError):
            rf.Conv(n_blocks=invalid)
        with pytest.raises(pydantic.ValidationError):
            rf.Transformer(n_layers=invalid)
