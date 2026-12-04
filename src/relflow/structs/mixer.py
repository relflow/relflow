"""Frozen schema configurations for the branch sequence mixer."""

from __future__ import annotations

from typing import Annotated, Literal, TypeAlias

import pydantic

from relflow.structs.enums import AttentionMode
from relflow.structs.reduction import StrictPositiveInt

__all__ = ["Conv", "MixerConfig", "Transformer"]


class Transformer(pydantic.BaseModel):
    """Mix the sequence tokens of a branch with ``n_layers`` rotary self-attention layers.

    ``attention`` shares key and value heads across query heads: ``"mha"``
    keeps one per query head, ``"gqa"`` one per pair and ``"mqa"`` a single
    one. This is the standard mixer and the default of ``Branch(mixer=...)``.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["transformer"] = "transformer"
    n_layers: StrictPositiveInt = 1
    attention: AttentionMode = AttentionMode.mha


class Conv(pydantic.BaseModel):
    """Mix the sequence tokens of a branch with ``n_blocks`` dilated convolution blocks.

    The dilation doubles with depth, so ``n_blocks`` blocks see
    ``1 + 4 * (2**n_blocks - 1)`` rows. Blocks pad only the past when the
    branch ``direction`` is causal. The mixer requires ``tokens="rows"``, so
    every token stands for one row, and it reads row order, not ``Index``
    positions.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["conv"] = "conv"
    n_blocks: StrictPositiveInt = 6


MixerConfig: TypeAlias = Annotated[Transformer | Conv, pydantic.Field(discriminator="type")]
