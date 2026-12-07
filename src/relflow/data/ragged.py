"""Lay out a batch of nested records on the grids the model reads, and decide what each value is for.

Every branch has a grid. The root's is ``(rows, 1)``: one cell per
observation. Each child branch adds an axis as wide as its longest kept
collection in the batch, so ``events`` below the root has the grid
``(rows, 1, width)``. A leaf shares its branch's grid.

Terms used throughout:

- **record**: one element of a branch. At the root that is an observation;
  below it, one struct of a collection. A leaf reads one value per record.
- **slot**: one cell of a grid, numbered in row-major order.
- **placement**: the slot each record fills. Placements increase strictly;
  a slot without a record is padding.
- **owner**: the record a value belongs to. A leaf's owners are its
  branch's records.
- **present**: the path to a value exists: the parent is not null and has
  the member. A present value can still be null.
- **valid**: not null.

``coalesce`` walks the schema from the root. It lays out each branch below
its parent (``descend``), reads each leaf's columns on its branch's grid
(``gather_sources``), and resolves the schema's selection rules (hide,
reconstruct, predict) into ``Decision`` masks. Leaf types then turn each
leaf's ``Sources`` into tensors, routing every slot to the model input, the
training answers, or the predictions (``route``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Any, TypeGuard, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from relflow.data.arrays import (
    Values,
    chunks,
    compact,
    enumerate_runs,
    is_list_type,
    keep,
    seeded,
    struct_rows,
    to_bools,
    unpack_list,
    validity,
)
from relflow.data.positions import place
from relflow.data.query import Column, Literal, Member, MissingFieldError, Query, gather, locate, parse, query, quote
from relflow.data.window import NO_WINDOW, reach
from relflow.logging.config import logger
from relflow.schema.enums import Overflow, State, Strata
from relflow.schema.tree import Address, Leaf, selections
from relflow.schema.twigs import Twig, indexed

if TYPE_CHECKING:
    from relflow.schema.experiment import Schema
    from relflow.schema.structure import Branch
    from relflow.schema.tasks import Selection
    from relflow.schema.tree import Field


@dataclass(frozen=True, slots=True)
class Batch:
    """Where one batch sits in its run. Random draws depend on exactly these, so a seeded run repeats them."""

    seed: int
    strata: Strata
    epoch: int
    ordinal: int  # the batch's number within its epoch


@dataclass(frozen=True, slots=True)
class CollectionChunk:
    """One Arrow chunk of a branch's collections, including the rows outside their windows.

    Duration's ``delta`` reads each record's predecessor here, which may lie
    before the window. Row indices count from the start of the chunk's whole
    child array.
    """

    rows: pa.Array  # every row of these collections, the first at index `offset`
    offset: int
    starts: np.ndarray  # first row of each collection
    window_starts: np.ndarray  # first kept row of each collection
    window_lengths: np.ndarray  # kept rows per collection
    recorded: np.ndarray | None  # which kept rows became records; None when all did


@dataclass(frozen=True, slots=True)
class Layout:
    """A branch's records and where they sit on its grid.

    ``lengths``, ``present``, ``valid``, and ``final`` describe one collection
    per slot of the parent's grid. The root has one collection, holding one
    record, per observation.
    """

    records: Values
    placement: np.ndarray  # the slot of each record
    shape: tuple[int, ...]  # the branch's grid
    lengths: np.ndarray  # rows each collection keeps, null records included
    present: np.ndarray  # the parent record has the collection
    valid: np.ndarray  # the collection is not null
    final: np.ndarray  # final rows of each collection that a forecast horizon selects
    collections: tuple[CollectionChunk, ...] = ()

    def subset(self, kept: np.ndarray) -> Layout:
        """Keep only some records, such as those in which a leaf survives ablation, without moving any slot."""

        if kept.all():
            return self
        collections = []
        offset = 0
        for collection in self.collections:
            recorded = collection.recorded
            count = int(collection.window_lengths.sum() if recorded is None else recorded.sum())
            chosen = kept[offset : offset + count]
            offset += count
            if not chosen.any():
                continue
            if recorded is not None:
                within = recorded.copy()
                within[recorded] = chosen
                chosen = within
            collections.append(replace(collection, recorded=chosen))
        return replace(
            self,
            records=keep(self.records, kept),
            placement=self.placement[kept],
            collections=tuple(collections),
        )


@dataclass(frozen=True, slots=True)
class RaggedField:
    """One leaf's values on its branch's grid.

    ``state`` holds one ``State`` per slot. ``values`` holds the values of the
    valued slots in slot order and ``placement`` their slots, so ``values[i]``
    fills slot ``placement[i]``.
    """

    values: pa.Array | pa.ChunkedArray
    state: pa.Array | pa.ChunkedArray
    placement: pa.Array | pa.ChunkedArray
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.values, (pa.Array, pa.ChunkedArray)):
            raise TypeError(f"RaggedField.values must be an Arrow array, got {type(self.values).__name__}")
        if not isinstance(self.state, (pa.Array, pa.ChunkedArray)) or self.state.type != pa.int8():
            datatype = getattr(self.state, "type", type(self.state).__name__)
            raise TypeError(f"RaggedField.state must be an int8 Arrow array, got {datatype}")
        if not isinstance(self.placement, (pa.Array, pa.ChunkedArray)) or self.placement.type != pa.int64():
            datatype = getattr(self.placement, "type", type(self.placement).__name__)
            raise TypeError(f"RaggedField.placement must be an int64 Arrow array, got {datatype}")
        if self.state.null_count or self.placement.null_count:
            raise ValueError("RaggedField state and placement cannot contain nulls")
        if not validity(self.values).all():
            raise ValueError("RaggedField values cannot contain nulls")
        if not self.shape or not all(is_size(size) for size in self.shape):
            raise ValueError("RaggedField.shape must contain non-negative integer dimensions")
        if len(self.state) != math.prod(self.shape):
            raise ValueError(
                f"RaggedField state length must equal shape product {math.prod(self.shape)}, got {len(self.state)}"
            )
        if len(self.values) != len(self.placement):
            raise ValueError(
                f"RaggedField values/placement length mismatch: {len(self.values)} values, "
                f"{len(self.placement)} placements"
            )
        states = self.state.to_numpy(zero_copy_only=False)
        if len(states) and (states.min() < State.valued.value or states.max() > State.other.value):
            raise ValueError("RaggedField state contains an unknown token")

        slots = self.placement.to_numpy(zero_copy_only=False)
        if len(slots) and (np.any(slots < 0) or np.any(slots >= len(self.state))):
            raise ValueError("RaggedField placement contains an out-of-range dense position")
        if len(slots) > 1 and np.any(slots[1:] <= slots[:-1]):
            raise ValueError("RaggedField placement must be strictly increasing")
        valued = states == State.valued.value
        if len(slots) != np.count_nonzero(valued) or not valued[slots].all():
            raise ValueError("RaggedField placement must contain every valued state position exactly once")

    @property
    def batch_size(self) -> int:
        return self.shape[0]

    @property
    def dense(self) -> np.ndarray:
        """Return the state of every slot as an int64 array shaped like the grid."""

        return self.state.to_numpy(zero_copy_only=False).astype(np.int64, copy=False).reshape(self.shape)

    def place(self, encoded: np.ndarray, *, fill: Any, value_shape: tuple[int, ...] = ()) -> np.ndarray:
        """Spread encoded values, one row per value, onto the grid; slots without a value hold ``fill``."""

        if not all(is_size(size) for size in value_shape):
            raise ValueError("value_shape entries must be non-negative integers")
        array = np.asarray(encoded)
        expected = (len(self.values), *value_shape)
        if array.shape != expected:
            raise ValueError(f"encoded values must have shape {expected}, got {array.shape}")

        placed = np.full((*self.shape, *value_shape), fill, dtype=array.dtype)
        placed.reshape(len(self.state), *value_shape)[self.placement.to_numpy(zero_copy_only=False)] = array
        return placed


def is_size(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True, slots=True)
class Decision:
    """The slots one selection rule chose on its owner's grid."""

    rule: Selection
    selected: np.ndarray  # one Boolean per slot of `shape`
    shape: tuple[int, ...]
    fields: frozenset[Address] | None = None  # for a rule with `fields=`, the leaves drawn for this batch


@dataclass(frozen=True, slots=True)
class RoutedField:
    """A leaf's untouched values, and what each slot is for.

    Every mask has one Boolean per slot:

    - ``visible``: the model reads the slot's value, or its null, as input.
    - ``present``: the slot takes part in the model at all. A hidden value is
      present but not visible; a prediction request is present without a value.
    - ``trainable``: the slot's value is a training answer.
    - ``inferred``: the model predicts the slot.
    """

    pristine: RaggedField
    visible: np.ndarray
    present: np.ndarray
    trainable: np.ndarray
    inferred: np.ndarray
    vacant: bool = False  # the batch has no column for the leaf, only prediction requests

    def __post_init__(self) -> None:
        if not isinstance(self.vacant, bool):
            raise TypeError(f"RoutedField.vacant must be a boolean, got {type(self.vacant).__name__}")
        if self.vacant and (len(self.pristine.values) or not pa.types.is_null(self.pristine.values.type)):
            raise ValueError("a vacant RoutedField must carry one zero-length Arrow NullArray")

        size = math.prod(self.pristine.shape)
        for name in ("visible", "present", "trainable", "inferred"):
            mask = getattr(self, name)
            if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
                datatype = getattr(mask, "dtype", type(mask).__name__)
                raise TypeError(f"RoutedField.{name} must be a Boolean NumPy array, got {datatype}")
            if mask.shape != (size,):
                raise ValueError(f"RoutedField.{name} shape must be ({size},), got {mask.shape}")

    def split(self) -> tuple[RaggedField, RaggedField]:
        """Return the model input, with hidden slots marked masked, and the training answers."""

        values = self.pristine.values
        state = self.pristine.state.to_numpy(zero_copy_only=False).astype(np.int8, copy=True)
        placement = self.pristine.placement.to_numpy(zero_copy_only=False)

        input_state = state.copy()
        input_state[~self.present] = State.padded.value
        input_state[self.present & ~self.visible] = State.masked.value
        input_values = self.visible[placement]

        target_state = np.full(len(state), State.padded.value, dtype=np.int8)
        target_state[self.trainable] = state[self.trainable]
        target_values = self.trainable[placement]

        if self.vacant and (input_values.any() or target_values.any()):
            raise ValueError("vacant projection values cannot satisfy visible input or target positions")

        return (
            RaggedField(
                values=keep(values, input_values),
                state=pa.array(input_state, type=pa.int8()),
                placement=pa.array(placement[input_values], type=pa.int64()),
                shape=self.pristine.shape,
            ),
            RaggedField(
                values=keep(values, target_values),
                state=pa.array(target_state, type=pa.int8()),
                placement=pa.array(placement[target_values], type=pa.int64()),
                shape=self.pristine.shape,
            ),
        )


@dataclass(frozen=True, slots=True)
class Sources:
    """The columns a leaf's queries read, with the leaf's grid and the rules that apply to it.

    ``inputs`` holds one ``Column`` per query, in the request's query order,
    with one value per owner record. Leaf types build their encoding from this:
    ``single`` lays out the leaf's one column, and ``select`` lays out any
    column with one value per owner record.
    """

    inputs: tuple[Column[Values], ...]
    placement: np.ndarray  # the slot of each owner record
    shape: tuple[int, ...]
    decisions: tuple[Decision, ...]
    strata: Strata
    address: Address
    vacant: bool = False  # the batch has no column for the leaf, only prediction requests
    collections: tuple[CollectionChunk, ...] = ()

    @property
    def rows(self) -> int:
        """The number of owner records."""

        return len(self.placement)

    def needs_targets(self, schema: Schema) -> bool:
        """Whether to build training answers: the leaf is a fixed target, or a ``fields=`` rule drew it."""

        return self.address in schema.roles.fixed_targets or any(d.fields is not None for d in self.decisions)

    def single(self) -> RoutedField:
        """Lay out the leaf's one column and route its slots."""

        if self.vacant:
            return route(self.placement, empty_field(self.shape), self.decisions, strata=self.strata, vacant=True)
        if len(self.inputs) != 1:
            raise ValueError(f"field '{self.address}' expects one source, got {len(self.inputs)}")
        (column,) = self.inputs
        if not isinstance(column, Column):
            raise TypeError(f"field '{self.address}' expects a query Column, got {type(column).__name__}")
        return self.select(column.values, column.present)

    def select(self, values: Values, present: Values) -> RoutedField:
        """Lay out one value per owner record and route its slots."""

        column = check_column(values, present, rows=self.rows, address=self.address)
        field = pristine_field(self.placement, self.shape, column)
        return route(self.placement, field, self.decisions, strata=self.strata, vacant=False)


@dataclass(frozen=True, slots=True)
class Coalesced:
    """One batch, laid out: each leaf's sources, each branch's layout, and the positions of indexed branches."""

    fields: dict[Address, Sources]
    layouts: dict[Address, Layout]
    positions: dict[Address, np.ndarray]


def is_branch(node: object) -> TypeGuard[Branch]:
    return getattr(node, "type", None) == "branch"


@cache
def warn_absent_collection(address: Address, expression: str, datatype: pa.DataType) -> None:
    """Warn once per branch and record type that a learning split lacks a branch's collection."""

    logger.bind(component="data", address=str(address)).warning(
        f"branch '{address}' reads collection {expression!r}, which is absent from the processed records "
        f"{datatype}; every slot counts as an absent collection. Rename the branch, set query=, or add the "
        "column in a preprocessor."
    )


def first_member(expression: Query) -> str:
    """Return the member a query reads first."""

    first = expression.steps[0]
    if isinstance(first, Member):
        return first.name
    if isinstance(first, Literal) and isinstance(first.value, str):
        return first.value
    raise ValueError(f"query {expression.text!r} must begin with a field name")


def read_members(branch: Branch) -> set[str]:
    """Return the top-level record members a branch reads.

    That covers the branch's query and selection rules, its children's queries
    and rules, and the queries of leaves further down that climb back to it
    with ``../``.
    """

    names = {first_member(parse(rule.query)) for rule in selections(branch) if rule.query is not None}
    if branch.query is not None:
        # The branch reads one member, and its children read inside it.
        return names | {first_member(parse(branch.query))}
    for child in branch.fields:
        if is_branch(child):
            names.add(first_member(parse(child.query)) if child.query is not None else cast(str, child.name))
            continue
        child = cast(Leaf | Twig, child)
        for expression in child.queries():
            depth, path = locate(expression, address=str(child.address))
            if depth == 0:
                names.add(first_member(path))
        if not isinstance(child, Twig):
            names.update(first_member(parse(rule.query)) for rule in selections(child) if rule.query is not None)
    for leaf in branch.descendants:
        if not isinstance(leaf, Leaf):
            continue
        owners = [node for node in leaf.path if node.type == "branch"]
        for expression in leaf.queries():
            depth, path = locate(expression, address=str(leaf.address))
            if 0 < depth < len(owners) and owners[-1 - depth] is branch:
                names.add(first_member(path))
    return names


def root_layout(table: pa.Table, branch: Branch) -> Layout:
    """Lay out the root: one record per observation, packed from only the columns the schema reads."""

    rows = table.num_rows if table.num_columns else 0
    names = read_members(branch)
    read = table.select([index for index, name in enumerate(table.column_names) if name in names])
    records: Values
    if read.num_columns:
        records = compact(struct_rows(read))
    else:
        records = pa.StructArray.from_buffers(pa.struct([]), rows, [None])
    placement = np.arange(rows, dtype=np.int64)

    if branch.query is not None:
        # The root query picks one object out of each observation; an observation without one has no record.
        column = query(records, branch.query, address=str(branch.address))
        if column.present.type != pa.bool_():
            raise ValueError(f"root query {branch.query!r} must select one object per observation")
        kept = to_bools(column.present) & validity(column.values)
        records = keep(column.values, kept)
        placement = np.flatnonzero(kept).astype(np.int64, copy=False)

    return Layout(
        records=records,
        placement=placement,
        shape=(rows, 1),
        lengths=np.ones(rows, dtype=np.int64),
        present=np.ones(rows, dtype=bool),
        valid=np.ones(rows, dtype=bool),
        final=np.zeros(rows, dtype=np.int64),
    )


def ablation(layout: Layout, node: Field, batch: Batch) -> np.ndarray | None:
    """Draw which owner records keep ``node`` under training ablation; None keeps them all."""

    if batch.strata != Strata.train or not node.ablate or not len(layout.placement):
        return None
    random = seeded(f"relflow-ablate-v1:{batch.seed}:{batch.epoch}:{batch.ordinal}:{node.address}")
    return random.random(len(layout.placement)) >= node.ablate


def read_collections(records: Values, expression: str, *, kept: np.ndarray | None, address: Address) -> Column[Values]:
    """Read the collection of each kept parent record, one Arrow chunk at a time so dictionaries stay apart."""

    if kept is None or kept.all():
        return query(records, expression, address=str(address))
    read = []
    offset = 0
    for chunk in chunks(records):
        rows = np.flatnonzero(kept[offset : offset + len(chunk)])
        offset += len(chunk)
        if len(rows):
            read.append(gather(chunk, expression, pa.array(rows, type=pa.int64()), address=str(address)))
    if len(read) == 1:
        return read[0]
    return Column(
        values=pa.chunked_array([column.values for column in read]),
        present=pa.chunked_array([column.present for column in read]),
    )


@dataclass(frozen=True, slots=True)
class Window:
    """The rows one Arrow chunk of collections keeps."""

    offsets: np.ndarray  # list offsets into `children`
    starts: np.ndarray  # first kept row of each collection
    lengths: np.ndarray  # kept rows per collection
    children: pa.Array  # the rows of every collection in the chunk
    owners: np.ndarray  # the parent slot of each collection


def descend(parent: Layout, branch: Branch, batch: Batch) -> Layout:
    """Lay out a child branch below its parent's records.

    Each collection is cut to a window: the rows ``length`` and ``overflow``
    keep, plus the final rows a forecast reads. The branch's grid is as wide
    as the longest window in the batch.
    """

    parent_slots = math.prod(parent.shape)
    present = np.zeros(parent_slots, dtype=bool)
    valid = np.zeros(parent_slots, dtype=bool)
    lengths = np.zeros(parent_slots, dtype=np.int64)
    final = np.zeros(parent_slots, dtype=np.int64)

    kept = ablation(parent, branch, batch)
    owners = parent.placement if kept is None else parent.placement[kept]
    expression = branch.query or quote(cast(str, branch.name))
    read = None
    if len(owners):
        try:
            read = read_collections(parent.records, expression, kept=kept, address=branch.address)
        except MissingFieldError:
            if batch.strata != Strata.predict:
                warn_absent_collection(branch.address, expression, parent.records.type)

    if read is None or pa.types.is_null(read.values.type):
        # No collections in this batch: the branch's grid has zero width.
        if read is not None:
            present[owners] = to_bools(read.present)
        return Layout(
            records=pa.array([], type=pa.struct([])),
            placement=np.empty(0, dtype=np.int64),
            shape=(*parent.shape, 0),
            lengths=lengths.reshape(parent.shape),
            present=present.reshape(parent.shape),
            valid=valid.reshape(parent.shape),
            final=final.reshape(parent.shape),
        )
    if read.present.type != pa.bool_():
        raise ValueError(f"branch query {expression!r} must select one list per parent")
    if not is_list_type(read.values.type):
        raise ValueError(f"branch query {expression!r} expected a list, got {read.values.type}")

    forecast = next((rule for rule in selections(branch) if rule.last and rule.action != "hide"), NO_WINDOW)
    cropping = branch.length is not None and branch.overflow == Overflow.random and batch.strata == Strata.train
    from_tail = branch.overflow == Overflow.tail or (branch.overflow == Overflow.random and not cropping)
    slack = np.zeros(parent_slots, dtype=np.int64)
    exists = to_bools(read.present)
    lists = compact(read.values)
    windows: list[Window] = []
    offset = 0
    for chunk in chunks(lists):
        chunk_owners = owners[offset : offset + len(chunk)]
        chunk_exists = exists[offset : offset + len(chunk)]
        offset += len(chunk)
        offsets, children, non_null = unpack_list(chunk)
        sizes = np.diff(offsets)
        usable = chunk_exists & non_null
        present[chunk_owners] = chunk_exists
        valid[chunk_owners] = usable

        if branch.length is not None and branch.overflow == Overflow.error:
            too_long = usable & (sizes > branch.length)
            if too_long.any():
                raise ValueError(
                    f"branch '{branch.address}' has a collection of {int(sizes[too_long].max())} rows, more than "
                    f"its length {branch.length}; raise length or choose another overflow"
                )

        counts, final[chunk_owners] = reach(
            children=children,
            offsets=offsets,
            branch=branch,
            rule=forecast,
            strata=batch.strata,
            available=usable,
            owners=chunk_owners,
        )
        lengths[chunk_owners] = counts
        slack[chunk_owners] = np.where(usable, sizes - counts, 0)
        starts = offsets[:-1] + (sizes - counts if from_tail else 0)
        windows.append(Window(offsets=offsets, starts=starts, lengths=counts, children=children, owners=chunk_owners))

    if cropping:
        # Move each window a random number of rows from the head. One draw
        # over the whole parent grid keeps the crops independent of chunking.
        random = seeded(f"relflow-overflow-v1:{batch.seed}:{batch.epoch}:{batch.ordinal}:{branch.address}")
        shifts = random.integers(0, slack + 1, dtype=np.int64)
        windows = [replace(window, starts=window.starts + shifts[window.owners]) for window in windows]

    width = int(lengths.max(initial=0))
    placed = [place_window(window, width) for window in windows]
    records = [records for records, _, _ in placed]
    return Layout(
        records=records[0] if len(records) == 1 else pa.chunked_array(records, type=lists.type.value_type),
        placement=np.concatenate([placement for _, placement, _ in placed]),
        shape=(*parent.shape, width),
        lengths=lengths.reshape(parent.shape),
        present=present.reshape(parent.shape),
        valid=valid.reshape(parent.shape),
        final=final.reshape(parent.shape),
        collections=tuple(chunk_rows for _, _, chunk_rows in placed if chunk_rows is not None),
    )


def place_window(window: Window, width: int) -> tuple[pa.Array, np.ndarray, CollectionChunk | None]:
    """Take a window's rows as records, with their slots; a null row leaves its slot empty."""

    if not window.lengths.sum():
        return window.children.slice(0, 0), np.empty(0, dtype=np.int64), None

    # For each kept row: which collection of the chunk it belongs to, and its position in the window.
    run, position = enumerate_runs(window.lengths)
    rows = window.starts[run] + position
    if int(rows[-1]) - int(rows[0]) + 1 == len(rows):
        records = window.children.slice(int(rows[0]), len(rows))
    else:
        records = pc.take(window.children, pa.array(rows, type=pa.int64()))
    placement = window.owners[run] * width + position

    non_null = validity(records)
    chunk_rows = None
    if non_null.any():
        first, last = int(window.offsets[0]), int(window.offsets[-1])
        chunk_rows = CollectionChunk(
            rows=window.children.slice(first, last - first),
            offset=first,
            starts=window.offsets[:-1],
            window_starts=window.starts,
            window_lengths=window.lengths,
            recorded=None if non_null.all() else non_null,
        )
    if non_null.all():
        return records, placement, chunk_rows
    return pc.filter(records, pa.array(non_null)), placement[non_null], chunk_rows


def empty_field(shape: tuple[int, ...]) -> RaggedField:
    """A field with no records: every slot is padding."""

    return RaggedField(
        values=pa.nulls(0),
        state=pa.array(np.full(math.prod(shape), State.padded.value, dtype=np.int8)),
        placement=pa.array([], type=pa.int64()),
        shape=shape,
    )


def read_source(layout: Layout, expression: str, *, ancestors: tuple[Layout, ...], address: Address) -> Column[Values]:
    """Read one of a leaf's queries, one value per owner record.

    A query that climbs ``n`` branches with ``../`` reads, for each owner
    record, the ancestor record it sits under.
    """

    depth, path = locate(expression, address=str(address))
    if not depth:
        return query(layout.records, path, address=str(address))
    if depth > len(ancestors):
        raise ValueError(
            f"source query {expression!r} at '{address}' ascends {depth} owner branches, "
            f"but only {len(ancestors)} ancestor branches exist; keep the source within the model root"
        )
    ancestor = ancestors[-depth]
    column = query(ancestor.records, path, address=str(address))
    # A record's ancestor slot is its own slot with the axes below the ancestor's grid dropped.
    below = math.prod(layout.shape[len(ancestor.shape) :])
    slots = layout.placement // below if below else np.empty(0, dtype=np.int64)
    rows = np.searchsorted(ancestor.placement, slots)
    if np.any(rows >= len(ancestor.placement)) or not np.array_equal(ancestor.placement[rows], slots):
        raise RuntimeError(f"source query {expression!r} at '{address}' has no retained ancestor coordinate")
    rows = pa.array(rows, type=pa.int64())
    return Column(values=pc.take(column.values, rows), present=pc.take(column.present, rows))


def check_column(values: object, present: object, *, rows: int, address: Address) -> Column[Values]:
    """Check that a leaf type supplied one value and one Boolean presence per owner record."""

    for name, array in (("values", values), ("presence", present)):
        if not isinstance(array, (pa.Array, pa.ChunkedArray)):
            raise TypeError(f"field '{address}' {name} must be an Arrow array, got {type(array).__name__}")
        if len(array) != rows:
            raise ValueError(f"field '{address}' {name} must retain {rows} owner rows, got {len(array)}")
    values = cast(Values, values)
    present = cast(Values, present)
    datatype = present.type
    while is_list_type(datatype):
        datatype = datatype.value_type
    if datatype != pa.bool_() or (present.type == pa.bool_() and present.null_count):
        raise ValueError(
            f"field '{address}' presence must contain one non-null Boolean per owner row, "
            f"got {present.type} with {present.null_count} nulls"
        )
    return Column(values=values, present=present)


def pristine_field(placement: np.ndarray, shape: tuple[int, ...], column: Column[Values]) -> RaggedField:
    """Lay out one value per owner record: its slot is valued, null (present without a value), or padding."""

    present = to_bools(column.row_present())
    valued = present & validity(column.values)
    state = np.full(math.prod(shape), State.padded.value, dtype=np.int8)
    state[placement[present]] = State.null.value
    state[placement[valued]] = State.valued.value
    return RaggedField(
        values=keep(column.values, valued),
        state=pa.array(state, type=pa.int8()),
        placement=pa.array(placement[valued], type=pa.int64()),
        shape=shape,
    )


def applies(rule: Selection, strata: Strata) -> bool:
    """Whether a selection rule acts in this stratum.

    Training applies every rule. Elsewhere ``hide``, which is input dropout,
    is off, and prediction skips sampled rules, which exist to make training
    answers. A forecast horizon (``last``) applies everywhere.
    """

    if strata == Strata.train or rule.last:
        return True
    if rule.action == "hide":
        return False
    return strata != Strata.predict or not rule.sampled


def sample_fields(schema: Schema, batch: Batch) -> dict[tuple[Address, Selection], frozenset[Address]]:
    """Draw the leaves each ``fields=N`` rule selects in this batch, independently of every other draw."""

    chosen: dict[tuple[Address, Selection], frozenset[Address]] = {}
    if batch.strata == Strata.predict:
        return chosen
    for (owner, rule), pool in schema.field_pools.items():
        limit = cast(int, rule.fields)
        if limit >= len(pool):
            chosen[owner, rule] = frozenset(pool)
            continue
        epoch = batch.epoch if batch.strata == Strata.train else 0
        draw = (
            "relflow-fields-v1",
            batch.seed,
            batch.strata.value,
            epoch,
            batch.ordinal,
            owner,
            limit,
            rule.query,
            rule.rate,
            rule.span,
            rule.ignore,
        )
        random = seeded(json.dumps(draw, separators=(",", ":")))
        chosen[owner, rule] = frozenset(pool[i] for i in random.choice(len(pool), size=limit, replace=False))
    return chosen


def eligible_records(layout: Layout, rule: Selection, *, address: Address) -> np.ndarray:
    """Return which records a rule's query admits; every record when it has no query."""

    if not len(layout.records):
        return np.empty(0, dtype=bool)
    if rule.query is None:
        return np.ones(len(layout.records), dtype=bool)

    option = rule.action
    column = query(layout.records, rule.query, address=str(address))
    if len(column.values) != len(layout.records):
        raise ValueError(
            f"{option} query {rule.query!r} at '{address}' returned {len(column.values)} values for "
            f"{len(layout.records)} owner records"
        )
    if column.values.type != pa.bool_():
        raise TypeError(
            f"{option} query {rule.query!r} at '{address}' must return Boolean values, got {column.values.type}"
        )
    if column.present.type != pa.bool_():
        raise ValueError(
            f"{option} query {rule.query!r} at '{address}' must return one scalar Boolean per owner record"
        )
    present = to_bools(column.present)
    if not present.all():
        raise ValueError(
            f"{option} query {rule.query!r} at '{address}' is structurally absent for {int((~present).sum())} "
            "owner record(s); fill missing selector values explicitly"
        )
    if column.values.null_count:
        raise ValueError(
            f"{option} query {rule.query!r} at '{address}' contains {column.values.null_count} null value(s); "
            "fill null selector values explicitly"
        )
    return to_bools(column.values)


def draw_scores(layout: Layout, rule: Selection, *, address: Address, batch: Batch) -> np.ndarray:
    """Draw one random uint64 per record, repeatable for the run, stratum, epoch, batch, leaf, and rule."""

    if not len(layout.records):
        return np.empty(0, dtype=np.uint64)

    epoch = batch.epoch if batch.strata == Strata.train else 0
    selection = json.dumps(
        (rule.query, float(rule.rate).hex() if rule.rate is not None else None),
        separators=(",", ":"),
    )
    if rule.span is not None:
        selection += f":span={rule.span}"
    if rule.action == "hide":
        # Input dropout and reconstruction draw independently even at the same rate.
        selection += ":hide"
    random = seeded(f"relflow-mask-v3:{batch.seed}:{batch.strata}:{epoch}:{batch.ordinal}:{address}:{selection}")
    return random.integers(0, np.iinfo(np.uint64).max, len(layout.records), dtype=np.uint64)


def sample_runs(
    eligible: np.ndarray, layout: Layout, rule: Selection, *, rate: float, address: Address, batch: Batch
) -> np.ndarray:
    """Choose about ``rate`` of the eligible records, in runs of up to ``span`` consecutive rows.

    A record inside a long eligible stretch has ``span`` possible run starts,
    so each start is drawn with the probability ``p`` that solves
    ``1 - (1 - p) ** span = rate``. A run stops at an ineligible or missing
    row and at the end of its collection.
    """

    span = rule.span or 1
    probability = rate if span == 1 else -math.expm1(math.log1p(-rate) / span)
    threshold = np.uint64(int(probability * np.iinfo(np.uint64).max))
    starts = eligible & (draw_scores(layout, rule, address=address, batch=batch) <= threshold)
    if span == 1:
        return starts

    index = np.arange(len(eligible))
    parent = layout.placement // layout.shape[-1]
    new_stretch = np.r_[True, (parent[1:] != parent[:-1]) | (np.diff(layout.placement) != 1)]
    # The earliest row whose run can reach each row: just after the last
    # ineligible row, or the start of its collection or of a gap in it.
    reachable_from = np.maximum.accumulate(np.where(~eligible, index + 1, np.where(new_stretch, index, 0)))
    latest_start = np.maximum.accumulate(np.where(starts, index, -span))
    return (latest_start >= reachable_from) & (index - latest_start < span)


def choose_slots(layout: Layout, rule: Selection, *, address: Address, batch: Batch) -> np.ndarray:
    """Return the slots one rule chooses, as one Boolean per slot of the layout's grid."""

    chosen = eligible_records(layout, rule, address=address)
    slots = np.zeros(math.prod(layout.shape), dtype=bool)
    if not len(chosen):
        return slots
    if rule.last:
        # Only each collection's final rows, which the forecast horizon selects.
        parent, position = np.divmod(layout.placement, layout.shape[-1])
        final = layout.final.reshape(-1)
        chosen = chosen & (position >= layout.lengths.reshape(-1)[parent] - final[parent])
    if rule.rate is not None and rule.rate < 1:
        chosen = sample_runs(chosen, layout, rule, rate=rule.rate, address=address, batch=batch)
    slots[layout.placement] = chosen
    return slots


def decide(
    layout: Layout,
    node: Any,
    *,
    batch: Batch,
    sampled: dict[tuple[Address, Selection], frozenset[Address]],
) -> tuple[Decision, ...]:
    """Resolve the selection rules declared on ``node`` that act in this batch, on its owner grid."""

    decisions = []
    for rule in selections(node):
        if not applies(rule, batch.strata):
            continue
        if rule.scoped and not any(rule.covers(name=child.name) for child in node.fields):
            continue
        if rule.fields is not None and (node.address, rule) not in sampled:
            continue
        decisions.append(
            Decision(
                rule=rule,
                selected=choose_slots(layout, rule, address=node.address, batch=batch),
                shape=layout.shape,
                fields=sampled[node.address, rule] if rule.fields is not None else None,
            )
        )
    return tuple(decisions)


def broadcast(decision: Decision, shape: tuple[int, ...]) -> np.ndarray:
    """Spread a decision on an ancestor's grid to every slot below it on a descendant's grid."""

    if shape[: len(decision.shape)] != decision.shape:
        raise ValueError(f"selection shape {decision.shape} is not a prefix of descendant shape {shape}")
    return np.repeat(decision.selected, math.prod(shape[len(decision.shape) :]))


def gather_sources(
    layout: Layout,
    request: Leaf,
    decisions: tuple[Decision, ...],
    *,
    strata: Strata,
    ancestors: tuple[Layout, ...],
) -> Sources:
    """Read a leaf's columns on its owner grid.

    At prediction, a rule can request a leaf that the batch has no column for.
    That leaf is vacant: it has prediction requests but no values.
    """

    requested = strata == Strata.predict and any(
        decision.rule.action != "hide" and decision.rule.query is None and not decision.rule.sampled
        for decision in decisions
    )
    vacant = not len(layout.records) or (
        requested
        and request.query is None
        and pa.types.is_struct(layout.records.type)
        and not layout.records.type.get_all_field_indices(cast(str, request.name))
    )
    inputs: tuple[Column[Values], ...] = ()
    if not vacant:
        try:
            inputs = tuple(
                read_source(layout, expression, ancestors=ancestors, address=request.address)
                for expression in request.queries()
            )
        except MissingFieldError:
            if not requested:
                raise
            vacant = True
    return Sources(
        inputs=inputs,
        placement=layout.placement,
        shape=layout.shape,
        decisions=decisions,
        strata=strata,
        address=request.address,
        vacant=vacant,
        collections=layout.collections,
    )


def route(
    placement: np.ndarray, field: RaggedField, decisions: tuple[Decision, ...], *, strata: Strata, vacant: bool
) -> RoutedField:
    """Decide what each of a leaf's slots is for: model input, training answer, or prediction."""

    state = field.state.to_numpy(zero_copy_only=False)
    observed = state != State.padded.value  # the slot has a record, valued or null
    owned = np.zeros(len(state), dtype=bool)
    owned[placement] = True
    requested = np.zeros(len(state), dtype=bool)  # a rule asks for the slot's value
    skipped = np.zeros(len(state), dtype=bool)  # a rule removes the slot from the input
    masked = np.zeros(len(state), dtype=bool)  # a rule hides the slot's value but keeps the slot

    for decision in decisions:
        chosen = broadcast(decision, field.shape) & owned
        if decision.rule.action != "hide":
            requested |= chosen
        if decision.rule.skips_input:
            skipped |= chosen
        else:
            masked |= chosen

    predicting = strata == Strata.predict
    # At prediction a requested slot takes part even without a record: it is what the model predicts.
    modeled = observed | requested if predicting else observed
    skipped &= modeled
    masked &= modeled & ~skipped
    return RoutedField(
        pristine=field,
        visible=observed & ~masked & ~skipped,
        present=modeled & ~skipped,
        trainable=np.zeros(len(state), dtype=bool) if predicting else observed & requested,
        inferred=requested if predicting else np.zeros(len(state), dtype=bool),
        vacant=vacant,
    )


def coalesce(
    values: pa.Table,
    schema: Schema,
    strata: Strata | str,
    *,
    seed: int = 0,
    epoch: int = 0,
    ordinal: int = 0,
) -> Coalesced:
    """Lay out one batch of processed records for every active leaf.

    ``ordinal`` numbers the batch within its epoch, so random selections
    differ from batch to batch while a seeded run repeats them.
    """

    if not isinstance(values, pa.Table):
        raise TypeError(f"coalesce values must be a pyarrow.Table, got {type(values).__name__}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"coalesce seed must be an integer, got {type(seed).__name__}")
    if not is_size(epoch):
        raise ValueError("coalesce epoch must be a non-negative integer")
    if not is_size(ordinal):
        raise ValueError("coalesce ordinal must be a non-negative batch index")

    batch = Batch(seed=seed, strata=Strata.normalize(strata), epoch=epoch, ordinal=ordinal)
    sampled = sample_fields(schema, batch)
    # Only branches with an active leaf below them are laid out.
    needed = {
        node.address for address in schema.active_requests for node in schema.requests[address].path if is_branch(node)
    }
    fields: dict[Address, Sources] = {}
    layouts: dict[Address, Layout] = {}
    positions: dict[Address, np.ndarray] = {}

    def visit(branch: Branch, layout: Layout, inherited: tuple[Decision, ...], ancestors: tuple[Layout, ...]) -> None:
        layouts[branch.address] = layout
        index = indexed(branch)
        if index is not None:
            positions[branch.address] = place(layout, index)
        own = decide(layout, branch, batch=batch, sampled=sampled)
        for child in branch.fields:
            if isinstance(child, Twig):
                # A twig, such as an Index, shapes its branch's positions above; it is not a field.
                continue
            # The rules that reach this child: those from above, then this branch's own.
            reaching = (*inherited, *(decision for decision in own if decision.rule.covers(name=child.name)))
            if is_branch(child):
                if child.address in needed:
                    visit(child, descend(layout, child, batch), reaching, (*ancestors, layout))
            elif child.address in schema.active_requests:
                child = cast(Leaf, child)
                kept = ablation(layout, child, batch)
                owners = layout if kept is None else layout.subset(kept)
                drawn = tuple(d for d in reaching if d.fields is None or child.address in d.fields)
                decisions = (*drawn, *decide(owners, child, batch=batch, sampled=sampled))
                fields[child.address] = gather_sources(
                    owners, child, decisions, strata=batch.strata, ancestors=ancestors
                )

    visit(schema.fields, root_layout(values, schema.fields), (), ())
    return Coalesced(fields=fields, layouts=layouts, positions=positions)


__all__ = ["Coalesced", "RaggedField", "RoutedField"]
