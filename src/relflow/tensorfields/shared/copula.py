"""Gaussian-copula jitter: perturb a value as if its field were standard normal.

``x' = F⁻¹(Φ(Φ⁻¹(F(x)) + ε))``, with ``F`` the field's training distribution (a quantile table read from
a t-digest) and ``ε`` the configured :class:`Jitter` noise. On a normal field ``F⁻¹(Φ(z)) = μ + σz``, so
this reduces to ``x + εσ``, the affine jitter. On any other field a value moves through its distribution
by the same amount, so one ``add`` means the same thing for every field, however skewed, heavy-tailed or
outlier-ridden it is. Point masses (a spike of zeros) stay put unless the noise crosses the spike's edge,
and values never leave the observed training range.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import torch
from tensordict import TensorDict

from relflow.distributed import all_gather_object, is_distributed
from relflow.tensorfields.shared.digest import Digest
from relflow.tensorfields.shared.jitter import Jitter

KNOTS = 1024  # quantile table resolution
COMPRESSION = 200  # t-digest compression for batch summaries and the running distribution
MIN_COUNT = 64  # values seen before the table is used; until then the affine jitter applies
EPSILON = 1e-6  # keeps Φ⁻¹ finite at the table's ends
REFRESH = 1.1  # rebuild the table whenever the digest has grown by this factor


def enabled(jitter: Jitter) -> bool:
    """Whether a number field with this jitter perturbs through its copula."""
    return jitter.method == "copula" and bool(jitter.add or jitter.multiply)


def summarize(values: torch.Tensor) -> TensorDict:
    """Compress one batch's values to t-digest centroids that travel as tensors."""
    digest = Digest(COMPRESSION)
    digest.update(pa.array(values.detach().reshape(-1).cpu().numpy().astype(np.float64, copy=False)))
    centroids = digest.centroids
    return TensorDict(
        {
            "mean": torch.from_numpy(centroids["mean"].to_numpy().astype(np.float64, copy=True)),
            "weight": torch.from_numpy(centroids["weight"].to_numpy().astype(np.int64, copy=True)),
            "point": torch.from_numpy(centroids["point"].to_numpy(zero_copy_only=False).astype(bool, copy=True)),
        },
        batch_size=[],
    )


class Distribution:
    """A field's running training distribution and the quantile table read from it."""

    def __init__(self) -> None:
        self.digest = Digest(COMPRESSION)
        self.refreshed = 0
        self.knots: torch.Tensor | None = None
        self.placed: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def learn(self, summary: TensorDict) -> None:
        """Merge one batch summary (from every rank) and refresh the table as the digest grows."""
        local = tuple(summary[key].detach().cpu().numpy() for key in ("mean", "weight", "point"))
        for means, weights, points in all_gather_object(local) if is_distributed() else [local]:
            if len(means):
                self.digest.compress(
                    np.asarray(means, dtype=np.float64),
                    np.asarray(weights, dtype=np.int64),
                    np.asarray(points, dtype=bool),
                )
        count = self.digest.count
        if count >= MIN_COUNT and (not self.refreshed or count >= REFRESH * self.refreshed):
            table = self.digest.quantile(pa.array(np.linspace(0.0, 1.0, KNOTS))).to_numpy(zero_copy_only=False)
            self.knots = torch.from_numpy(np.array(table, dtype=np.float64))
            self.placed.clear()
            self.refreshed = count

    def table(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        """The quantile table on ``device``, or None before enough values have been seen."""
        if self.knots is None:
            return None
        key = (device, dtype)
        if key not in self.placed:
            self.placed[key] = self.knots.to(device=device, dtype=dtype)
        return self.placed[key]


def perturb(content: torch.Tensor, eligible: torch.Tensor, knots: torch.Tensor, jitter: Jitter) -> torch.Tensor:
    """Jitter ``content`` through the copula defined by the quantile table ``knots`` (``KNOTS`` even ranks).

    Values outside the table's range, and ineligible ones, are returned unchanged.
    """
    count = knots.numel()
    inside = eligible & (content >= knots[0]) & (content <= knots[-1])

    # F(x): interpolate the rank between the bracketing knots; a value equal to a run of knots is a point
    # mass and takes the run's middle rank.
    left = torch.searchsorted(knots, content, right=False)
    right = torch.searchsorted(knots, content, right=True)
    upper = right.clamp(1, count - 1)
    low, high = knots[upper - 1], knots[upper]
    width = high - low
    fraction = torch.where(width > 0, (content - low) / torch.where(width > 0, width, 1.0), 0.5).clamp(0.0, 1.0)
    position = (upper - 1).to(content.dtype) + fraction
    position = torch.where(right - left >= 2, (left + right - 1).to(content.dtype) / 2, position)
    ranks = (position / (count - 1)).clamp(EPSILON, 1.0 - EPSILON)

    # Standard-normal space: the configured jitter, exactly as it would apply to a standardized normal field.
    normal = jitter.apply(torch.special.ndtri(ranks), inside)

    # F⁻¹: the table holds even ranks, so the inverse is a direct index and interpolation.
    scaled = torch.special.ndtr(normal) * (count - 1)
    index = scaled.floor().long().clamp(0, count - 2)
    moved = knots[index] + (scaled - index) * (knots[index + 1] - knots[index])
    return torch.where(inside, moved, content)


__all__ = ["Distribution", "enabled", "perturb", "summarize"]
