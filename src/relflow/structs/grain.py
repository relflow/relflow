"""Frozen schema configurations for what one branch sequence token stands for."""

from __future__ import annotations

from typing import Annotated, Literal, TypeAlias

import pydantic

__all__ = ["Leaves", "GrainConfig", "Steps"]


class Leaves(pydantic.BaseModel):
    """Keep one sequence token for every leaf of every row.

    This is the standard grain and the default of ``Branch(grain=...)``.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["leaves"] = "leaves"


class Steps(pydantic.BaseModel):
    """Pool every row of a branch into one sequence token.

    A learned query pools the tokens of each row, so a branch of ``length``
    rows with ``reduction=None`` is ``length`` tokens wide however many
    leaves it has. Every leaf decoder under the branch reads the token of its
    own row.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    type: Literal["steps"] = "steps"


GrainConfig: TypeAlias = Annotated[Leaves | Steps, pydantic.Field(discriminator="type")]
