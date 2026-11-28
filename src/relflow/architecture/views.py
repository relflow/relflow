"""Fixed-width crops of the row tokens of a step branch for the contrastive objective."""

import math
from dataclasses import dataclass

import torch

from relflow.structs.tasks import Contrast

__all__ = ["Views", "crops", "pairs"]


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


def crops(tokens: torch.Tensor, *, present: torch.Tensor, positions: torch.Tensor | None, task: Contrast) -> Views:
    """Cut two windows of ``task.width`` rows from every record.

    The second window starts ``width - ceil(overlap * width)`` rows after the first, unless the record is too
    short, in which case the windows overlap more. A record shorter than the width keeps its rows and marks the
    remaining slots absent. Each crop hides a step with probability ``task.mask`` by zeroing its token; the step
    stays present, so it still pairs with the other crop.

    Offsets and hidden steps come from the global torch generator, so ``lightning.seed_everything`` replays them for
    a fixed batching.

    Args:
        tokens: Row tokens before the mixer, `(rows, L, d_model)`.
        present: Real rows, `(rows, L)`.
        positions: Row positions, `(rows, L)`, or `None`.
        task: Crop width, overlap and mask rate.

    Returns:
        The stacked crops.
    """
    rows, size, _ = tokens.shape
    device = tokens.device
    length = (present * torch.arange(1, size + 1, device=device)).amax(dim=1)
    gap = task.width - math.ceil(task.overlap * task.width)
    room = (length - task.width - gap).clamp_min(0) + 1
    first = (torch.rand(rows, device=device) * room).long().clamp_max(size - 1)
    shift = (length - task.width).clamp_min(0).clamp_max(gap)
    starts = torch.cat((first, first + shift)).unsqueeze(1)
    index = starts + torch.arange(task.width, device=device)
    inside = index < size
    index = index.clamp_max(size - 1)

    source = torch.arange(rows, device=device).repeat(2).unsqueeze(1)

    def take(values: torch.Tensor) -> torch.Tensor:
        return values[source, index]

    hidden = torch.rand(index.shape, device=device) < task.mask
    return Views(
        tokens=take(tokens).masked_fill(hidden.unsqueeze(-1), 0.0),
        present=take(present) & inside,
        positions=None if positions is None else take(positions),
        shift=shift,
    )


def pairs(mixed: torch.Tensor, *, views: Views) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
