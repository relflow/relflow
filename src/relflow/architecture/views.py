"""Fixed-width crops of the row tokens of a step branch for the contrastive objective."""

import hashlib
import math
from dataclasses import dataclass
from typing import cast

import torch

from relflow.structs.enums import Strata
from relflow.structs.tasks import Contrast
from relflow.structs.tree import Address

__all__ = ["Views", "crops", "draws", "pairs"]


@dataclass(frozen=True, kw_only=True)
class Views:
    """Two crops of every record, stacked along the record axis.

    Attributes:
        tokens: Crop one rows, then crop two rows, `(2 * rows, width, d_model)`.
        present: Slots holding a real row, `(2 * rows, width)`.
        positions: Positions of the gathered rows, or `None` when the branch has none.
        shift: Rows between the start of the first crop and the second, `(rows,)`.
    """

    tokens: torch.Tensor
    present: torch.Tensor
    positions: torch.Tensor | None
    shift: torch.Tensor


def draws(
    *, seed: int, strata: Strata, epoch: int, ordinal: int, address: Address, device: torch.device
) -> torch.Generator:
    """Seed the crop draws of one branch in one batch.

    The stream depends only on the run seed, stratum, epoch, batch ordinal and branch address, so a seeded run
    repeats its crops without consuming the process-wide generator that dropout and other layers share.

    Args:
        seed: Run seed.
        strata: Stratum of the batch.
        epoch: Training epoch; ``0`` outside training, so evaluation crops repeat every epoch.
        ordinal: Batch ordinal within the epoch.
        address: Address of the branch that owns the crops.
        device: Device of the row tokens.

    Returns:
        A generator on ``device``.
    """
    payload = f"relflow-contrast:{seed}:{strata}:{epoch}:{ordinal}:{address}".encode()
    return torch.Generator(device=device).manual_seed(int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") >> 1)


def crops(
    *,
    tokens: torch.Tensor,
    present: torch.Tensor,
    positions: torch.Tensor | None,
    task: Contrast,
    generator: torch.Generator,
) -> Views:
    """Cut two windows of ``task.width`` rows from every record.

    The second window starts ``width - ceil(overlap * width)`` rows after the first, unless the record is too
    short, in which case the windows overlap more. A record shorter than the width keeps its rows and marks the
    remaining slots absent. Each crop hides a step with probability ``task.mask`` by zeroing its token; the step
    stays present, so it still pairs with the other crop.

    Args:
        tokens: Row tokens before the mixer, `(rows, L, d_model)`.
        present: Real rows, `(rows, L)`.
        positions: Row positions, `(rows, L)`, or `None`.
        task: Crop width, overlap and mask rate.
        generator: Source of the crop offsets and hidden steps.

    Returns:
        The stacked crops.
    """
    rows, size, _ = tokens.shape
    device = tokens.device
    length = (present * torch.arange(1, size + 1, device=device)).amax(dim=1)
    # Branch validation resolves an unset width from the branch capacity.
    width = cast(int, task.width)
    gap = width - math.ceil(task.overlap * width)
    room = (length - width - gap).clamp_min(0) + 1
    first = (torch.rand(rows, generator=generator, device=device) * room).long().clamp_max(size - 1)
    shift = (length - width).clamp_min(0).clamp_max(gap)
    starts = torch.cat((first, first + shift)).unsqueeze(1)
    index = starts + torch.arange(width, device=device)
    inside = index < size
    index = index.clamp_max(size - 1)

    source = torch.arange(rows, device=device).repeat(2).unsqueeze(1)

    def take(*, values: torch.Tensor) -> torch.Tensor:
        return values[source, index]

    hidden = torch.rand(index.shape, generator=generator, device=device) < task.mask
    return Views(
        tokens=take(values=tokens).masked_fill(hidden.unsqueeze(-1), 0.0),
        present=take(values=present) & inside,
        positions=None if positions is None else take(values=positions),
        shift=shift,
    )


def pairs(*, mixed: torch.Tensor, views: Views) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align the two crops on the same source row.

    Args:
        mixed: Mixed tokens of the crops, `(2 * rows, width, d_model)`.
        views: The crops that produced `mixed`.

    Returns:
        Both crops as `(rows, width, d_model)`, shifted so that equal indices hold the same source row, and a
        `(rows, width)` mask that is true where both crops hold it.
    """
    rows, width, depth = mixed.shape[0] // 2, mixed.shape[1], mixed.shape[2]
    ahead = torch.arange(width, device=mixed.device) + views.shift.unsqueeze(1)
    inside = ahead < width
    ahead = ahead.clamp_max(width - 1)
    first = mixed[:rows].gather(1, ahead.unsqueeze(-1).expand(-1, -1, depth))
    both = inside & views.present[:rows].gather(1, ahead) & views.present[rows:]
    return first, mixed[rows:], both
