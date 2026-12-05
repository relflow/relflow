"""Frozen schema configurations for the branch sequence mixer."""

from __future__ import annotations

import math
from typing import Annotated, Literal, TypeAlias

import pydantic

from relflow.structs.reduction import StrictPositiveInt

__all__ = ["Conv", "MixerConfig", "Transformer", "merge"]


class Transformer(pydantic.BaseModel):
    """Mix the sequence tokens of a branch with ``n_layers`` rotary self-attention layers.

    ``n_heads`` sets the query heads of every layer and, left unset, takes the
    ``n_heads`` of the branch, as ``rf.Attention`` does for the reduction.
    ``kv_heads`` shares key and value heads across query heads and must divide
    them; left unset, every query head keeps its own. This is the standard mixer and the default of ``Branch(mixer=...)``.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["transformer"] = "transformer"
    n_layers: StrictPositiveInt = 1
    n_heads: StrictPositiveInt | None = None
    kv_heads: StrictPositiveInt | None = None

    @pydantic.field_validator("n_heads")
    @classmethod
    def check_n_heads(cls, value: int | None) -> int | None:
        """Require an even head count, as on every node, so grouped heads divide it."""
        if value is not None and value % 2:
            raise ValueError(f"Transformer n_heads must be even, got {value}")
        return value


class Conv(pydantic.BaseModel):
    """Mix the sequence tokens of a branch with ``n_blocks`` dilated convolution blocks.

    The dilation doubles with depth, so ``n_blocks`` blocks see
    ``1 + 4 * (2**n_blocks - 1)`` rows. Left unset, the branch takes the fewest
    blocks that see its whole capacity, or six when it is unbounded. Blocks pad
    only the past when the branch is causal. The mixer requires ``fieldwise=False``, so
    every token stands for one row, and it reads row order, not ``Index``
    positions.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["conv"] = "conv"
    n_blocks: StrictPositiveInt | None = None

    @staticmethod
    def covering(rows: int | None) -> int:
        """Return the fewest blocks whose receptive field holds ``rows`` rows, or six when ``rows`` is unbounded."""
        if rows is None:
            return 6
        return max(1, math.ceil(math.log2((rows + 3) / 4)))


MixerConfig: TypeAlias = Annotated[Transformer | Conv, pydantic.Field(discriminator="type")]


def merge(explicit: MixerConfig | None, default: MixerConfig | None) -> MixerConfig | None:
    """Fill the options an explicit mixer leaves unset from a default mixer of the same kind.

    A preset mixer of ``Transformer(n_layers=2)`` and an explicit ``Transformer(kv_heads=2)`` give
    ``Transformer(n_layers=2, kv_heads=2)``. A mixer of another kind, or ``None``, replaces the default.
    """
    if explicit is None or default is None or type(explicit) is not type(default):
        return explicit
    return default.model_copy(update={name: getattr(explicit, name) for name in explicit.model_fields_set})
