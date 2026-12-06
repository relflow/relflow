"""Frozen schema configurations for branch reductions and leaf decoder pooling."""

from __future__ import annotations

from typing import Annotated, Literal, TypeAlias

import pydantic

StrictPositiveInt: TypeAlias = Annotated[pydantic.StrictInt, pydantic.Field(gt=0)]
ReductionDropout: TypeAlias = Annotated[float, pydantic.Field(strict=True, ge=0.0, lt=1.0)]


class Mean(pydantic.BaseModel):
    """Average the present coordinates into one vector.

    Padding and other absent coordinates do not contribute to the mean; an
    empty selection yields zero. This frozen configuration adds no learned
    parameters and is passed as ``Branch(reduction=rf.Mean())`` or as a leaf's
    ``pooling=rf.Mean()``.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["mean"] = "mean"


class Attention(pydantic.BaseModel):
    """Pool with learned queries that attend to the present coordinates.

    As ``Branch(reduction=rf.Attention(...))``, ``n_outputs`` sets the number of
    vectors passed to the parent. As a leaf's ``pooling=rf.Attention(...)``, the
    target shape sets them and ``n_outputs`` stays 1. ``n_layers`` sets the depth
    of the output projection. ``n_heads`` and ``dropout`` inherit the node's
    configuration when omitted. ``position`` adds rotary position information;
    left unset it is on for branch reductions and, for leaf decoders, on when
    the target has more than one slot. Absent coordinates are excluded.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["attention"] = "attention"
    n_outputs: StrictPositiveInt = 1
    n_heads: StrictPositiveInt | None = None
    n_layers: StrictPositiveInt = 1
    dropout: ReductionDropout | None = None
    position: pydantic.StrictBool | None = None


ReductionConfig: TypeAlias = Annotated[
    Mean | Attention,
    pydantic.Field(discriminator="type"),
]


__all__ = [
    "Attention",
    "Mean",
    "ReductionConfig",
]
