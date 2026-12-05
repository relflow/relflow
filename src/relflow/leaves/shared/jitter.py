"""Training jitter: one nonnegative amount per leaf, applied as triangular noise."""

from typing import Annotated

import pydantic
import torch


def check_amount(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("jitter must be a number, not a boolean")
    return value


Amount = Annotated[
    float,
    pydantic.BeforeValidator(check_amount),
    pydantic.Field(
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Training-only noise. Number, Duration, and Ordinal move each value by up to this many "
            "standard-normal units of rank through the field's training distribution; other leaf types add "
            "up to this much to their continuous representation. Zero disables it."
        ),
    ),
]


def perturb(inputs: torch.Tensor, mask: torch.Tensor, amount: float) -> torch.Tensor:
    """Add independent triangular noise in ``[-amount, amount]`` to the selected values.

    The caller owns training-mode gating and the space the noise applies in.
    """
    if not amount:
        return inputs
    values = inputs.masked_select(mask)
    offset = torch.rand_like(values).sub(torch.rand_like(values)).mul(amount)
    return inputs.masked_scatter(mask, values.add(offset))


__all__ = ["Amount", "check_amount", "perturb"]
