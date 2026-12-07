"""The small path language that fields and branches use to read nested Arrow records.

A query names a path from one record to a value: ``amount``, ``items[*].sku``,
``tags[0]``, ``history[-32:]``, ``attributes["color"]``. A leaf's query may
also climb to an enclosing branch with ``../`` or name one absolutely with
``/branch/``.

Queries run in three stages:

1. ``parse`` checks the syntax once, without looking at any data, and returns a
   ``Query`` of steps.
2. ``bind`` resolves those steps against an Arrow type. A bracket literal
   becomes a struct member, a list index, or a map key depending on what it is
   applied to; the result is a cached ``Plan``.
3. ``query`` runs a plan with Arrow compute kernels, never converting rows to
   Python, and returns a ``Column``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from typing import Generic, TypeAlias, TypeVar, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from lark import Lark, UnexpectedInput

from relflow.data.arrays import ListType, Values, enumerate_runs, is_list_type, struct_rows, unpack_list

Atom: TypeAlias = str | int | bool
Array = TypeVar("Array", bound=pa.Array | pa.ChunkedArray, covariant=True)


class MissingFieldError(ValueError):
    """A query names a struct member that its Arrow type lacks."""


# Steps as parsed, before any Arrow type is known.


@dataclass(frozen=True, slots=True)
class Member:
    """``.name``: a struct member."""

    name: str
    segment: str


@dataclass(frozen=True, slots=True)
class Literal:
    """``["key"]``, ``[0]``, or ``[true]``: a struct member, list index, or map key, decided by ``bind``."""

    value: Atom
    segment: str


@dataclass(frozen=True, slots=True)
class Traverse:
    """``[*]``: every element of a list."""

    segment: str = "[*]"


@dataclass(frozen=True, slots=True)
class Slice:
    """``[start:stop]``: part of every list, with Python slice bounds."""

    start: int | None
    stop: int | None
    segment: str


# Steps that ``bind`` derives from a Literal.


@dataclass(frozen=True, slots=True)
class Index:
    """One position of every list."""

    value: int
    segment: str


@dataclass(frozen=True, slots=True)
class Lookup:
    """One key of every map."""

    value: Atom
    segment: str


Parsed: TypeAlias = Member | Literal | Traverse | Slice
Bound: TypeAlias = Member | Traverse | Index | Slice | Lookup


@dataclass(frozen=True, slots=True)
class Query:
    """A parsed query, independent of any Arrow type."""

    text: str
    steps: tuple[Parsed, ...]


@dataclass(frozen=True, slots=True)
class Plan:
    """A query bound to one Arrow input type, with the types it will return."""

    query: Query
    steps: tuple[Bound, ...]
    input: pa.DataType
    output: pa.DataType
    presence: pa.DataType


@dataclass(frozen=True, slots=True)
class Column(Generic[Array]):
    """What a query read: its values, and whether each value's path exists.

    ``present`` has the shape of ``values``. It is False where the path is
    missing from a record (a null parent struct, an index past the end of a
    list, an absent map key); a null in ``values`` where ``present`` is True is
    a missing value at a path that exists. A query through ``[*]`` returns lists
    of both.
    """

    values: Array
    present: Array

    def row_present(self) -> Array:
        """Whether each record has the path; for a query through ``[*]``, whether it has the list."""

        return self.present if self.present.type == pa.bool_() else cast(Array, pc.is_valid(self.present))


def quote(name: str) -> str:
    """Write a schema name as a query member, bracketing it when it is not an identifier."""

    return name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) else f"[{json.dumps(name)}]"


GRAMMAR = r"""
?start: absolute
      | relative
      | path

absolute: "/" branch* path
relative: RELATIVE path
branch: BRANCH "/"

path: first step*
?first: NAME                       -> member
      | "[" STRING "]"             -> string

?step: "." NAME                    -> member
     | "[" STRING "]"              -> string
     | "[" BOOL "]"                -> boolean
     | "[" INT "]"                 -> integer
     | "[" "*" "]"                 -> traverse
     | "[" [INT] ":" [INT] "]"    -> slice

RELATIVE: "../"+

// Priority keeps slash-terminated branches ahead of overlapping field names.
BRANCH.2: /[\w-]+(?=\/)/u

// Validate Python identifier characters and JSON string escapes after lexing.
NAME: /[^\W\d_][\w]*/u
STRING: /"(?:[^"\\\x00-\x1f]|\\.)*"/
INT: /-?(0|[1-9][0-9]*)/
BOOL: "true" | "false"
"""

parser = Lark(GRAMMAR, parser="lalr", propagate_positions=True)


def syntax_error(expression: str, offset: int, reason: str) -> ValueError:
    segment = expression[offset:] or "<end>"
    return ValueError(f"invalid query {expression!r} at {segment!r}: {reason}")


def explain(expression: str, failure: UnexpectedInput) -> ValueError:
    """Name the unsupported construct behind a parse failure, such as a filter or a wildcard."""

    if not expression or not expression.strip():
        return syntax_error(expression, 0, "query must be a non-empty string")
    if expression != expression.strip():
        return syntax_error(expression, 0, "whitespace is not allowed outside quoted field names")
    if expression.startswith("[*]"):
        return syntax_error(expression, 0, "queries are observation-relative and must not begin with '[*]'")
    if expression.startswith("$"):
        return syntax_error(expression, 0, "queries are observation-relative and must not begin with '$'")

    offset = max(0, failure.pos_in_stream or 0)
    remaining = expression[offset:]
    expected = getattr(failure, "expected", None) or getattr(failure, "allowed", None) or set()
    if remaining.startswith("$") and "NAME" in expected and "LSQB" in expected:
        return syntax_error(expression, offset, "queries are observation-relative and must not begin with '$'")
    if expression.startswith("/") and "/" in remaining.split("[", 1)[0]:
        return ValueError(f"invalid absolute query {expression!r}: branch names must be schema names")
    if "NAME" in expected and "LSQB" in expected:
        if remaining and remaining[0].isspace():
            return syntax_error(expression, offset, "whitespace is not allowed outside quoted field names")
        return syntax_error(expression, offset, "expected an identifier beginning with a letter")
    bracket = expression.rfind("[", 0, offset + 1)
    if bracket >= 0 and "]" not in expression[bracket:offset]:
        return explain_bracket(expression, bracket, expected)
    if remaining.startswith("..") or (remaining.startswith(".") and offset and expression[offset - 1] == "."):
        return syntax_error(expression, max(0, offset - 1), "recursive descent is not supported; use a preprocessor")
    if remaining.startswith("*") and offset and expression[offset - 1] == ".":
        return syntax_error(expression, offset, "object wildcards are not supported; name the field explicitly")
    if remaining.startswith("|"):
        return syntax_error(expression, offset, "pipes are not supported; use a preprocessor")
    if remaining.startswith("("):
        return syntax_error(expression, offset, "functions are not supported; use a preprocessor")
    if remaining and remaining[0] in "<>=!&":
        return syntax_error(expression, offset, "expressions are not supported; use a preprocessor")
    if "NAME" in expected:
        return syntax_error(expression, offset, "expected an identifier beginning with a letter")
    if "DOT" in expected or "LSQB" in expected:
        return syntax_error(expression, offset, "expected '.' or '['")
    return syntax_error(expression, offset, "expected a structural path member or bracket selector")


def explain_bracket(expression: str, bracket: int, expected: set[str]) -> ValueError:
    """Name what is wrong inside the bracket that starts at ``bracket``."""

    content = expression[bracket + 1 :]
    if content.startswith("*]") and "STRING" in expected:
        return syntax_error(expression, bracket, "queries are observation-relative and must not begin with '[*]'")
    if content.startswith('"'):
        try:
            _, consumed = json.JSONDecoder().raw_decode(content)
        except json.JSONDecodeError:
            return syntax_error(expression, bracket, "invalid JSON string literal")
        if content[consumed : consumed + 1] != "]":
            return syntax_error(expression, bracket, "expected ']' after the string literal")
    end = content.find("]")
    if end < 0:
        return syntax_error(expression, bracket, "unterminated bracket")
    content = content[:end]
    if not content:
        return syntax_error(expression, bracket, "flattening is not supported; use a preprocessor")
    if content.startswith("?"):
        return syntax_error(expression, bracket, "filters are not supported; use a preprocessor")
    if ":" in content:
        bounds = content.split(":")
        if len(bounds) != 2:
            return syntax_error(expression, bracket, "slice steps are not supported")
        if not all(not bound or re.fullmatch(r"-?(0|[1-9][0-9]*)", bound) for bound in bounds):
            return syntax_error(expression, bracket, "slice bounds must be integers")
    if "STRING" in expected and (
        content in {"true", "false"} or re.fullmatch(r"-?(0|[1-9][0-9]*)", content) or ":" in content
    ):
        return syntax_error(expression, bracket, "a query must begin with a field name")
    if content.startswith("'"):
        return syntax_error(expression, bracket, "string literals must use JSON double quotes")
    if "," in content:
        return syntax_error(expression, bracket, "multiselects are not supported; use a preprocessor")
    return syntax_error(expression, bracket, "unsupported bracket expression")


@cache
def parse_scoped(expression: str) -> tuple[int | tuple[str, ...], Query]:
    """Parse a query that may start in another branch.

    Returns the branch it starts in, then the path from there. The branch is a
    count of ``../`` steps up from the reading leaf's branch (0 for its own),
    or, for a query starting with ``/``, the branch names from the model root.
    """

    if not isinstance(expression, str):
        raise TypeError(f"query must be a string, got {type(expression).__name__}")
    try:
        tree = parser.parse(expression)
    except UnexpectedInput as failure:
        raise explain(expression, failure) from failure

    owner: int | tuple[str, ...]
    if tree.data == "absolute":
        owner = tuple(str(branch.children[0]) for branch in tree.children[:-1])
        path = tree.children[-1]
    elif tree.data == "relative":
        owner = len(str(tree.children[0])) // len("../")
        path = tree.children[-1]
    else:
        owner, path = 0, tree

    steps: list[Parsed] = []
    for node in path.children:
        segment = expression[node.meta.start_pos : node.meta.end_pos]
        match node.data:
            case "member":
                name = str(node.children[0])
                start = node.meta.end_pos - len(name)
                if not name[0].isalpha():
                    raise syntax_error(expression, start, "expected an identifier beginning with a letter")
                for index, char in enumerate(name[1:], start=1):
                    if not (char.isalpha() or char.isdigit() or char == "_"):
                        raise syntax_error(expression, start + index, "expected '.' or '['")
                steps.append(Member(name=name, segment=name))
            case "string":
                try:
                    value = json.loads(str(node.children[0]))
                except json.JSONDecodeError as failure:
                    raise syntax_error(expression, node.meta.start_pos, "invalid JSON string literal") from failure
                steps.append(Literal(value=value, segment=segment))
            case "boolean":
                steps.append(Literal(value=str(node.children[0]) == "true", segment=segment))
            case "integer":
                steps.append(Literal(value=int(str(node.children[0])), segment=segment))
            case "slice":
                lower, upper = node.children
                start = None if lower is None else int(str(lower))
                stop = None if upper is None else int(str(upper))
                steps.append(Slice(start=start, stop=stop, segment=segment))
            case "traverse":
                steps.append(Traverse())
            case _:
                raise AssertionError(node.data)
    text = expression[path.meta.start_pos : path.meta.end_pos]
    return owner, Query(text=text, steps=tuple(steps))


def parse(expression: str) -> Query:
    """Parse a query that reads from the current record, with no ``../`` or ``/`` prefix."""

    if isinstance(expression, str) and (expression.startswith("/") or expression.startswith("../")):
        raise syntax_error(expression, 0, "expected an observation-relative structural path")
    _, query = parse_scoped(expression)
    return query


def locate(expression: str, *, address: str) -> tuple[int, Query]:
    """Return how many branches above the leaf at ``address`` a query starts, and its path from there."""

    owner, path = parse_scoped(expression)
    branches = tuple(address.strip("/").split("/")[:-1])
    if isinstance(owner, tuple):
        if branches[: len(owner)] != owner:
            raise ValueError(
                f"absolute source query {expression!r} at '{address}' must name the current branch or an ancestor"
            )
        return len(branches) - len(owner), path
    if owner > len(branches):
        raise ValueError(
            f"source query {expression!r} at '{address}' ascends {owner} owner branches, "
            f"but only {len(branches)} ancestor branches exist; keep the source within the model root"
        )
    return owner, path


def with_value_type(container: ListType, child: pa.DataType) -> ListType:
    """Return a list type of the same kind as ``container`` holding ``child`` values."""

    value = pa.field(
        container.value_field.name,
        child,
        nullable=container.value_field.nullable,
        metadata=container.value_field.metadata,
    )
    if pa.types.is_large_list(container):
        return pa.large_list(value)
    if pa.types.is_fixed_size_list(container):
        return pa.list_(value, container.list_size)
    return pa.list_(value)


def slice_bounds(length: int, start: int | None, stop: int | None) -> tuple[int, int]:
    """Resolve Python slice bounds for lists of one fixed length."""

    lower, upper, _ = slice(start, stop).indices(length)
    return lower, max(lower, upper)


def sliced_type(datatype: pa.DataType, start: int | None, stop: int | None) -> pa.DataType:
    """Return the type of a list slice: a fixed-size list keeps a fixed size, other lists keep their type."""

    if not pa.types.is_fixed_size_list(datatype):
        return datatype

    lower, upper = slice_bounds(datatype.list_size, start, stop)
    size = upper - lower
    if size == 0:
        return pa.list_(datatype.value_field)
    return pa.list_(datatype.value_field, size)


def step_error(query: Query, segment: str, address: str | None, reason: str) -> ValueError:
    location = f" for address {address!r}" if address is not None else ""
    return ValueError(f"query {query.text!r}{location} cannot apply segment {segment!r}: {reason}")


def member_type(datatype: pa.StructType, name: str, *, query: Query, segment: str, address: str | None) -> pa.DataType:
    """Return the type of the struct member ``name``, which must occur exactly once."""

    indices = datatype.get_all_field_indices(name)
    if not indices:
        raise MissingFieldError(step_error(query, segment, address, f"field {name!r} is absent from {datatype}"))
    if len(indices) > 1:
        raise step_error(query, segment, address, f"field {name!r} is ambiguous in {datatype}")
    return datatype.field(indices[0]).type


def is_key_of(value: Atom, key_type: pa.DataType) -> bool:
    """Whether a bracket literal has the same kind as a map's keys."""

    if isinstance(value, bool):
        return pa.types.is_boolean(key_type)
    if isinstance(value, int):
        return pa.types.is_integer(key_type)
    return pa.types.is_string(key_type) or pa.types.is_large_string(key_type)


@cache
def bind(query: Query | str, source: pa.Schema | pa.DataType, *, address: str | None = None) -> Plan:
    """Resolve each step against the Arrow type it applies to and compute the output types."""

    parsed = parse(query) if isinstance(query, str) else query
    datatype = pa.struct(list(source)) if isinstance(source, pa.Schema) else source
    input_type = datatype
    steps: list[Bound] = []
    # Each [*] wraps the output in one more list of the same kind.
    traversed: list[ListType] = []

    for step in parsed.steps:
        if isinstance(step, Literal) and pa.types.is_struct(datatype) and isinstance(step.value, str):
            step = Member(name=step.value, segment=step.segment)

        if isinstance(step, Member):
            if not pa.types.is_struct(datatype):
                raise step_error(parsed, step.segment, address, f"expected a struct, got {datatype}")
            datatype = member_type(datatype, step.name, query=parsed, segment=step.segment, address=address)
            steps.append(step)
        elif isinstance(step, Traverse):
            if not is_list_type(datatype):
                raise step_error(parsed, step.segment, address, f"expected a list, got {datatype}")
            traversed.append(datatype)
            datatype = datatype.value_type
            steps.append(step)
        elif isinstance(step, Slice):
            if not is_list_type(datatype):
                raise step_error(parsed, step.segment, address, f"expected a list, got {datatype}")
            datatype = sliced_type(datatype, step.start, step.stop)
            steps.append(step)
        elif is_list_type(datatype) and isinstance(step.value, int) and not isinstance(step.value, bool):
            datatype = datatype.value_type
            steps.append(Index(value=step.value, segment=step.segment))
        elif pa.types.is_map(datatype):
            reason = f"literal {step.value!r} is not an exact {datatype.key_type} map key"
            if not is_key_of(step.value, datatype.key_type):
                raise step_error(parsed, step.segment, address, reason)
            try:
                pa.scalar(step.value, type=datatype.key_type)
            except (pa.ArrowException, OverflowError, TypeError, ValueError) as error:
                raise step_error(parsed, step.segment, address, reason) from error
            datatype = datatype.item_type
            steps.append(Lookup(value=step.value, segment=step.segment))
        else:
            raise step_error(parsed, step.segment, address, f"bracket literal is invalid for {datatype}")

    output = datatype
    presence = pa.bool_()
    for container in reversed(traversed):
        output = with_value_type(container, output)
        presence = with_value_type(container, presence)

    return Plan(query=parsed, steps=tuple(steps), input=input_type, output=output, presence=presence)


def rebuild_list(container: pa.Array, children: pa.Array, mask: pa.Array) -> pa.Array:
    """Return ``container``'s lists with their child values replaced by ``children``."""

    datatype = with_value_type(cast(ListType, container.type), children.type)
    if pa.types.is_fixed_size_list(container.type):
        # Arrow supports explicit types; pyarrow-stubs omits this overload.
        return pa.FixedSizeListArray.from_arrays(children, type=datatype, mask=mask)  # pyrefly: ignore[no-matching-overload]

    offsets = cast(pa.ListArray | pa.LargeListArray, container).offsets
    first = offsets[0].as_py()
    # The offset and scalar dtypes agree; the stub cannot correlate their unions.
    offsets = pc.subtract(offsets, pa.scalar(first, type=offsets.type))  # pyrefly: ignore[no-matching-overload]
    if pa.types.is_large_list(container.type):
        return pa.LargeListArray.from_arrays(offsets, children, type=datatype, mask=mask)
    return pa.ListArray.from_arrays(offsets, children, type=cast(pa.ListType, datatype), mask=mask)


def take_position(values: pa.Array, present: pa.Array, position: int) -> Column[pa.Array]:
    """Take element ``position`` of every list; a list too short for it is absent, not an error."""

    offsets, children, valid = unpack_list(values)
    lengths = np.diff(offsets)
    positions = lengths + position if position < 0 else np.full(len(values), position, dtype=np.int64)
    found = valid & (positions >= 0) & (positions < lengths)
    indices = pa.array(offsets[:-1] + np.maximum(positions, 0), mask=~found, type=pa.int64())
    return Column(values=pc.take(children, indices), present=pc.and_(present, pa.array(found, type=pa.bool_())))


def slice_lists(values: pa.Array, present: pa.Array, start: int | None, stop: int | None) -> pa.Array:
    """Apply Python slice bounds to every list."""

    offsets, children, valid = unpack_list(values)
    lengths = np.diff(offsets)

    if start is None:
        lower = np.zeros(len(values), dtype=np.int64)
    elif start < 0:
        lower = np.maximum(lengths + start, 0)
    else:
        lower = np.minimum(start, lengths)

    if stop is None:
        upper = lengths.copy()
    elif stop < 0:
        upper = np.maximum(lengths + stop, 0)
    else:
        upper = np.minimum(stop, lengths)

    counts = np.maximum(upper - lower, 0)
    if pa.types.is_fixed_size_list(values.type):
        fixed_lower, fixed_upper = slice_bounds(values.type.list_size, start, stop)
        counts.fill(fixed_upper - fixed_lower)
        lower.fill(fixed_lower)

    if counts.sum():
        run, position = enumerate_runs(counts)
        kept = pc.take(children, pa.array(offsets[:-1][run] + lower[run] + position, type=pa.int64()))
    else:
        kept = children.slice(0, 0)

    mask = pc.invert(pc.and_(present, pa.array(valid, type=pa.bool_())))
    datatype = sliced_type(values.type, start, stop)
    if pa.types.is_fixed_size_list(datatype):
        # Arrow supports explicit types; pyarrow-stubs omits this overload.
        return pa.FixedSizeListArray.from_arrays(kept, type=datatype, mask=mask)  # pyrefly: ignore[no-matching-overload]

    sliced_offsets = pa.array(np.concatenate(([0], np.cumsum(counts))), type=pa.int64())
    if pa.types.is_large_list(datatype):
        return pa.LargeListArray.from_arrays(sliced_offsets, kept, type=datatype, mask=mask)
    return pa.ListArray.from_arrays(
        cast(pa.Int32Array, pc.cast(sliced_offsets, pa.int32())), kept, type=cast(pa.ListType, datatype), mask=mask
    )


def lookup_key(values: pa.Array, present: pa.Array, step: Lookup, plan: Plan, address: str | None) -> Column[pa.Array]:
    """Look up one key in every map; a map holding the key twice is an error."""

    matches = pc.map_lookup(values, step.value, occurrence="all")
    # Arrow accepts Python scalar arguments; the stubs require explicit Scalars.
    counts = cast(pa.Int32Array, pc.fill_null(pc.list_value_length(matches), 0))  # pyrefly: ignore[bad-specialization]
    duplicated = pc.any(pc.greater(counts, 1)).as_py()  # pyrefly: ignore[no-matching-overload]
    if duplicated:
        raise step_error(plan.query, step.segment, address, f"map contains duplicate key {step.value!r}")
    return take_position(matches, present, 0)


def run_steps(
    values: pa.Array,
    present: pa.Array,
    steps: tuple[Bound, ...],
    plan: Plan,
    address: str | None,
) -> Column[pa.Array]:
    """Apply bound steps to one contiguous array, one step per recursion."""

    if not steps:
        return Column(values=values, present=present)

    step, rest = steps[0], steps[1:]
    if isinstance(step, Member):
        present = pc.and_(present, pc.is_valid(values))
        return run_steps(pc.struct_field(values, step.name), present, rest, plan, address)
    if isinstance(step, Index):
        taken = take_position(values, present, step.value)
        return run_steps(taken.values, taken.present, rest, plan, address)
    if isinstance(step, Slice):
        return run_steps(slice_lists(values, present, step.start, step.stop), present, rest, plan, address)
    if isinstance(step, Lookup):
        found = lookup_key(values, present, step, plan, address)
        return run_steps(found.values, found.present, rest, plan, address)

    # Traverse: run the remaining steps on every list element, then put the lists back together.
    offsets, children, valid = unpack_list(values)
    owners = pa.array(np.repeat(np.arange(len(values), dtype=np.int64), np.diff(offsets)), type=pa.int64())
    element_present = pc.and_(pc.take(present, owners), pc.take(pa.array(valid), owners))
    start, stop = int(offsets[0]), int(offsets[-1])
    elements = run_steps(children.slice(start, stop - start), element_present, rest, plan, address)
    mask = pc.invert(pc.and_(present, pa.array(valid, type=pa.bool_())))
    return Column(
        values=rebuild_list(values, elements.values, mask),
        present=rebuild_list(values, elements.present, mask),
    )


def gather(
    records: pa.Array, expression: Query | str, rows: pa.Array, *, address: str | None = None
) -> Column[pa.Array]:
    """Run a query on some rows of ``records``, given as indices; a null index reads nothing.

    The leading struct members are followed before taking the rows, so the
    rows' other members are never copied.
    """

    plan = bind(expression, records.type, address=address)
    steps = plan.steps
    present = pc.is_valid(rows)
    while steps and isinstance(steps[0], Member):
        if records.null_count:
            present = pc.and_kleene(present, pc.take(pc.is_valid(records), rows))
        records = pc.struct_field(records, steps[0].name)
        steps = steps[1:]
    return run_steps(pc.take(records, rows), present, steps, plan, address)


def query(
    source: pa.Table | pa.Array | pa.ChunkedArray,
    expression: Query | Plan | str,
    *,
    address: str | None = None,
) -> Column[Values]:
    """Run a query on every record of ``source``, one Arrow chunk at a time."""

    if isinstance(source, pa.Table):
        records: Values = struct_rows(source)
    elif isinstance(source, (pa.Array, pa.ChunkedArray)):
        records = source
    else:
        raise TypeError(f"query source must be an Arrow Table, Array, or ChunkedArray, got {type(source).__name__}")

    if isinstance(expression, Plan):
        plan = expression
        if plan.input != records.type:
            raise TypeError(f"query plan expects Arrow input {plan.input}, got {records.type}")
    else:
        plan = bind(expression, records.type, address=address)

    if isinstance(records, pa.ChunkedArray):
        read = [
            run_steps(chunk, pa.repeat(pa.scalar(True), len(chunk)), plan.steps, plan, address)
            for chunk in records.chunks
        ]
        # Arrow accepts Array chunks with a runtime DataType; the stub omits this overload.
        return Column(
            values=pa.chunked_array([column.values for column in read], type=plan.output),  # pyrefly: ignore[no-matching-overload]
            present=pa.chunked_array([column.present for column in read], type=plan.presence),  # pyrefly: ignore[no-matching-overload]
        )

    read = run_steps(records, pa.repeat(pa.scalar(True), len(records)), plan.steps, plan, address)
    if read.values.type != plan.output or read.present.type != plan.presence:
        location = f" for address {address!r}" if address is not None else ""
        raise TypeError(
            f"query {plan.query.text!r}{location} produced Arrow types "
            f"({read.values.type}, {read.present.type}); expected ({plan.output}, {plan.presence})"
        )
    return read


__all__ = ["Column", "Plan", "Query", "bind", "parse", "query"]
