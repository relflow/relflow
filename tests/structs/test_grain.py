import pydantic
import pytest

import relflow as rf


def test_grain_settings_are_frozen_tagged_values():
    assert rf.Cells().model_dump() == {"type": "cells"}
    assert rf.Steps().model_dump() == {"type": "steps"}
    with pytest.raises(pydantic.ValidationError):
        rf.Steps(pooling="mean")
    with pytest.raises(pydantic.ValidationError, match="frozen"):
        rf.Steps().type = "cells"
