"""Frozen schema configurations for the branch sequence mixer."""

from __future__ import annotations

from typing import Annotated, Literal, TypeAlias

import pydantic

from relflow.structs.reduction import StrictPositiveInt

__all__ = ["Conv", "MixerConfig", "Transformer"]


class Transformer(pydantic.BaseModel):
    """Mix the sequence tokens of a branch with rotary self-attention layers.

    This is the standard mixer and the default of ``Branch(mixer=...)``.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["transformer"] = "transformer"


class Conv(pydantic.BaseModel):
    """Mix the sequence tokens of a branch with ``n_blocks`` dilated convolution blocks.

    The dilation doubles with depth, so ``n_blocks`` blocks see
    ``1 + 4 * (2**n_blocks - 1)`` rows. Blocks pad only the past when the
    branch ``direction`` is causal. The mixer requires ``grain=Steps()``, so
    every token stands for one row, and it reads row order, not ``Index``
    positions.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["conv"] = "conv"
    n_blocks: StrictPositiveInt = 6


MixerConfig: TypeAlias = Annotated[Transformer | Conv, pydantic.Field(discriminator="type")]
