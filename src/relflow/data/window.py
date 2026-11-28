"""Rows a branch reads beyond its length, and the final rows of each collection that a task selects."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from relflow.data.query import MissingFieldError, origin, query
from relflow.structs.enums import Strata
from relflow.structs.tasks import Selection
from relflow.structs.tree import Leaf

if TYPE_CHECKING:
    from relflow.structs.structure import Branch

# A selection with no final rows: its collections keep the plain bounded window.
NO_WINDOW = Selection(action="reconstruct")

__all__ = ["NO_WINDOW", "reach", "trailing"]


def trailing(*, observed: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Count the rows after the last observed row of each list.

    Args:
        observed: Boolean per flat child row that holds an observation.
        offsets: List boundaries into the flat child rows.

    Returns:
        One count per list; a list without an observed row counts all its rows, an empty list none.
    """
    lengths = np.diff(offsets)
    seen = np.flatnonzero(observed)
    if not len(seen):
        return lengths.astype(np.int64)
    index = np.searchsorted(seen, offsets[1:]) - 1
    latest = seen[np.maximum(index, 0)]
    return np.where((index >= 0) & (latest >= offsets[:-1]), offsets[1:] - 1 - latest, lengths)


def present(children: pa.Array, *, leaf: Leaf) -> np.ndarray:
    """Mark the rows in which a direct leaf child holds a value in any of its sources.

    Args:
        children: Flat child rows of one Arrow chunk.
        leaf: Direct leaf child to read.

    Returns:
        Boolean per child row.

    Raises:
        ValueError: A source query reads an ancestor row.
    """
    found = np.zeros(len(children), dtype=bool)
    for expression in leaf.queries():
        depth, path = origin(expression, address=str(leaf.address))
        if depth:
            message = (
                f"leaf '{leaf.address}' reads {expression!r} from an ancestor row; a forecast target or known "
                "covariate must read its own row, so derive the value in a Preprocessor"
            )
            raise ValueError(message)
        try:
            values = query(children, path, address=str(leaf.address)).values
        except MissingFieldError:
            continue
        found |= np.asarray(pc.is_valid(values), dtype=bool)
    return found


def future(
    children: pa.Array,
    offsets: np.ndarray,
    *,
    branch: Branch,
    rule: Selection,
    available: np.ndarray,
    owners: np.ndarray,
) -> np.ndarray:
    """Count the future rows of each collection: the trailing rows in which every target is null.

    A collection without future rows forecasts nothing. A collection without an observed target is all future rows.

    Args:
        children: Flat child rows of one Arrow chunk.
        offsets: List boundaries into ``children``.
        branch: The bounded branch that owns the collections.
        rule: The forecast selection.
        available: Boolean per collection that is structurally present and valid.
        owners: Dense parent position of each collection.

    Returns:
        Future rows per collection.

    Raises:
        ValueError: A collection has more future rows than ``rule.last`` or a null known covariate in one.
    """
    leaves = {leaf.name: leaf for leaf in branch.fields if isinstance(leaf, Leaf)}
    observed = np.zeros(len(children), dtype=bool)
    for name in rule.only:
        observed |= present(children, leaf=leaves[name])
    counts = np.where(available, trailing(observed=observed, offsets=offsets), 0)

    excess = counts > rule.last
    if excess.any():
        index = int(np.flatnonzero(excess)[0])
        message = (
            f"branch '{branch.address}' record {owners[index]} has {counts[index]} trailing rows with every "
            f"target {list(rule.only)} null, more than the horizon {rule.last}; supply at most {rule.last} "
            "future rows or raise the horizon"
        )
        raise ValueError(message)

    starts = np.zeros(len(children) + 1, dtype=np.int64)
    np.add.at(starts, offsets[1:] - counts, 1)
    np.add.at(starts, offsets[1:], -1)
    rows = np.cumsum(starts[:-1]) > 0
    for name in rule.known:
        missing = rows & ~present(children, leaf=leaves[name])
        if missing.any():
            row = int(np.flatnonzero(missing)[0])
            index = int(np.searchsorted(offsets[1:], row, side="right"))
            message = (
                f"branch '{branch.address}' record {owners[index]} has a null known covariate '{name}' in future "
                f"row {row - int(offsets[index])}; supply its value"
            )
            raise ValueError(message)
    return counts


def reach(
    children: pa.Array,
    offsets: np.ndarray,
    *,
    branch: Branch,
    rule: Selection,
    strata: Strata,
    available: np.ndarray,
    owners: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve how many rows each collection retains and how many of its final rows the rule selects.

    Without a window (``rule.last == 0``) a collection keeps its first or last ``length`` rows and selects none. Learning strata read
    ``length + last`` rows and select the last ``last`` of them, keeping at least one context row. Prediction selects
    the future rows and keeps at most ``length`` context rows before them.

    Args:
        children: Flat child rows of one Arrow chunk.
        offsets: List boundaries into ``children``.
        branch: The bounded branch that owns the collections.
        rule: The selection whose ``last`` rows are final; ``NO_WINDOW`` for a plain bounded branch.
        strata: Learning stratum.
        available: Boolean per collection that is structurally present and valid.
        owners: Dense parent position of each collection.

    Returns:
        Retained rows and selected final rows per collection.
    """
    lengths = np.diff(offsets).astype(np.int64)
    limit = int(lengths.max(initial=0)) if branch.length is None else branch.length
    last = rule.last
    if strata != Strata.predict or not last:
        counts = np.where(available, np.minimum(lengths, limit + last), 0)
        return counts, np.minimum(last, np.maximum(counts - 1, 0))
    rows = future(children, offsets, branch=branch, rule=rule, available=available, owners=owners)
    return np.where(available, np.minimum(lengths, limit + rows), 0), rows
