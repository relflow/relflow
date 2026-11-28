"""Grain stages of a branch, picked once from a table by grain setting."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, override

import torch

from relflow.architecture.pool import LearnedQueryCrossAttention
from relflow.structs.grain import Cells, Steps
from relflow.structs.packages import Parcel

if TYPE_CHECKING:
    from relflow.structs.experiment import Schema
    from relflow.structs.structure import Branch


class Grain(Protocol):
    """Decide what one sequence token of a branch stands for."""

    def __call__(self, parcels: list[Parcel], *, items: int) -> list[Parcel]:
        """Return the parcels whose tokens form the branch sequence; ``items`` is their item count."""
        ...


class GrainBuilder[S](Protocol):
    """Build the grain stage of one branch from its grain setting."""

    def __call__(self, grain: S, *, branch: Branch, schema: Schema, dropout: float) -> Grain: ...


def keep(parcels: list[Parcel], *, items: int) -> list[Parcel]:
    """Keep one token for every leaf of every row.

    Args:
        parcels: Contextualized child parcels.
        items: Item count of the branch instance; unused.

    Returns:
        The same parcels.
    """
    return parcels


def cells(grain: Cells, *, branch: Branch, schema: Schema, dropout: float) -> Grain:
    """Build the cells grain, which has no weights and so is a plain function.

    Args:
        grain: The cells setting.
        branch: Branch that owns the sequence.
        schema: Schema that owns the branch.
        dropout: Unused; the stage has no weights.

    Returns:
        The stage that keeps every leaf token.
    """
    return keep


def extents(*, parcels: list[Parcel]) -> tuple[int, list[torch.Tensor]]:
    """Return the item count of a branch instance and the tokens each parcel holds per item.

    Args:
        parcels: Parcels of one branch instance grid.

    Returns:
        The item count and, for every parcel, an int64 tensor of per-item token counts.

    Raises:
        ValueError: If a parcel holds a token count that is not a multiple of the items.
    """
    first = parcels[0]
    shape = tuple(first.payload.shape[:-2])
    declared = next((parcel.widths for parcel in parcels if parcel.widths is not None), None)
    # Cells hold one token per item, so the narrowest undeclared parcel sets the item count.
    items = declared.shape[-1] if declared is not None else min(parcel.payload.shape[-2] for parcel in parcels)
    widths: list[torch.Tensor] = []
    for parcel in parcels:
        count = parcel.payload.shape[-2]
        if parcel.widths is not None:
            widths.append(parcel.widths)
        elif items and count % items:
            message = (
                f"parcel from '{parcel.origin}' holds {count} tokens per instance of '{parcel.destination}', "
                f"which is not a multiple of its {items} items"
            )
            raise ValueError(message)
        else:
            widths.append(
                torch.full(
                    (*shape, items), count // items if items else 0, dtype=torch.int64, device=first.payload.device
                )
            )
    return items, widths


def rows(*, parcels: list[Parcel], items: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Number the rows of a branch instance, one position per row.

    Args:
        parcels: Parcels holding the same rows, with any number of tokens per row.
        items: Item count of the parcels, as ``extents`` reports it.

    Returns:
        Row positions, instance spans and row slots, read from the first parcel with
        its tokens per row divided out.
    """
    first = parcels[0]
    device = first.payload.device
    shape = tuple(first.payload.shape[:-2])
    per_row = first.payload.shape[-2] // items if items else 1
    positions = torch.arange(items, device=device).expand(*shape, items)
    spans = (
        torch.full(shape, items, device=device, dtype=torch.int64) if first.spans is None else first.spans // per_row
    )
    slots = (
        torch.ones((*shape, items), device=device, dtype=torch.bool)
        if first.slots is None
        else first.slots.reshape(*shape, items, per_row).any(dim=-1)
    )
    return positions, spans, slots


class StepStage(torch.nn.Module):
    """Pool the tokens of every row of a branch into one token.

    The parcels are already contextualized, so this stage only pools: it never
    runs coordinate attention again.
    """

    def __init__(self, grain: Steps, *, branch: Branch, schema: Schema, dropout: float) -> None:
        super().__init__()
        self.origin = branch.address
        self.pool = LearnedQueryCrossAttention(
            n_context=1,
            d_model=schema.d_model,
            nhead=branch.n_heads,
            dropout=dropout,
            position=False,
            ffnx=branch.ffnx,
        )

    @override
    def forward(self, parcels: list[Parcel], *, items: int) -> list[Parcel]:
        """Pool each row to one token.

        Args:
            parcels: Contextualized child parcels of one branch instance grid.
            items: Item count of the parcels, as ``extents`` reports it.

        Returns:
            One parcel of shape ``(N, *dims, L, d_model)`` whose row is present when any of
            its tokens is present and its slot exists.
        """
        first = parcels[0]
        shape = tuple(first.payload.shape[:-2])
        channels = first.payload.shape[-1]
        payloads, presence = [], []
        for parcel in parcels:
            per_row = parcel.payload.shape[-2] // items if items else 0
            payloads.append(parcel.payload.reshape(*shape, items, per_row, channels))
            presence.append(parcel.present.reshape(*shape, items, per_row))
        tokens = torch.cat(payloads, dim=-2)
        present = torch.cat(presence, dim=-1)
        count = math.prod(shape) * items
        width = tokens.shape[-2]
        pooled = self.pool(tokens.reshape(count, width, channels), present=present.reshape(count, width))
        positions, spans, slots = rows(parcels=parcels, items=items)
        live = present.any(dim=-1) & slots
        return [
            Parcel(
                payload=pooled.reshape(*shape, items, channels).masked_fill(~live.unsqueeze(-1), 0.0),
                present=live,
                origin=self.origin,
                destination=self.origin,
                positions=positions,
                spans=spans,
                slots=slots,
                batch_size=first.payload.shape[0],
            )
        ]

    if TYPE_CHECKING:
        __call__ = forward


def steps(grain: Steps, *, branch: Branch, schema: Schema, dropout: float) -> Grain:
    """Build the stage that pools every row of a branch to one token.

    Args:
        grain: The steps setting.
        branch: Branch that owns the sequence.
        schema: Schema that owns the branch.
        dropout: Dropout inherited from the branch.

    Returns:
        The pooling stage.
    """
    return StepStage(grain, branch=branch, schema=schema, dropout=dropout)


class RowReadout(torch.nn.Module):
    """Hand each target coordinate the mixed token of its own row.

    It has no parameters. Reading only that token, never a summary of the
    branch, keeps a causal branch free of future leakage.
    """

    @override
    def forward(self, memory: torch.Tensor, present: torch.Tensor | None = None) -> torch.Tensor:
        """Return the row tokens unchanged.

        Args:
            memory: Row tokens of shape ``(N, rows, d_model)``.
            present: Row presence, ignored: absent rows are zero.

        Returns:
            ``memory`` itself.
        """
        return memory

    if TYPE_CHECKING:
        __call__ = forward


# The decoder pool of a leaf by the grain of its parent branch; ``None`` keeps the leaf pooling.
readouts: Mapping[type, type[RowReadout] | None] = MappingProxyType({Cells: None, Steps: RowReadout})

grains: Mapping[type, GrainBuilder[Any]] = MappingProxyType({Cells: cells, Steps: steps})

__all__ = [
    "Grain",
    "GrainBuilder",
    "RowReadout",
    "StepStage",
    "cells",
    "extents",
    "grains",
    "keep",
    "readouts",
    "rows",
    "steps",
]
