"""Sentinel values that a leaf reads as null before the shared data layer assigns states.

A hurdle turns every source value equal to a declared sentinel into an Arrow
null while leaving structural presence untouched. The record stays present, so
``pristine()`` gives it the ``null`` state, and every later consumer (retained
values, the ``nullable`` check, counters, statistics and digests) sees an
ordinary null.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, TypeAlias

import pyarrow as pa
import pyarrow.compute as pc
from pydantic import StrictFloat, StrictInt, StrictStr

from relflow.data.geometry import nullify
from relflow.data.query import Projection
from relflow.logging import logger

if TYPE_CHECKING:
    from relflow.data.ragged import Sources
    from relflow.leaves.base import LeafType
    from relflow.schema.tree import Address

Numbers: TypeAlias = StrictInt | StrictFloat | tuple[StrictInt | StrictFloat, ...]
Labels: TypeAlias = StrictInt | StrictFloat | StrictStr | tuple[StrictInt | StrictFloat | StrictStr, ...]

# Python integers outside this range fit no Arrow integer type, so they cannot occur in an integer column.
INTEGERS = range(-(2**63), 2**64)


def check(value: object, *, leaf: str, labels: bool) -> object:
    """Validate one hurdle declaration for the named leaf type.

    ``None`` disables the hurdle. One sentinel stays one sentinel; a list or
    tuple of sentinels becomes a tuple, because JSON reloads tuples as lists.
    Sentinels are finite numbers, or strings when ``labels`` is true.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and not value:
        raise ValueError(
            f"{leaf} hurdle must list at least one sentinel, got {value!r}; "
            "use None to disable it, or give a value such as (-1,)"
        )
    sentinels = tuple(value) if isinstance(value, (list, tuple)) else (value,)
    kinds = "an int, float or str" if labels else "an int or float"
    for sentinel in sentinels:
        where = "" if sentinel is value else f" in {value!r}"
        if isinstance(sentinel, bool):
            raise ValueError(
                f"{leaf} hurdle cannot contain a boolean, got {sentinel!r}{where}; "
                "booleans are not sentinels, use 1 or 0 instead"
            )
        if isinstance(sentinel, str) and not labels:
            raise ValueError(
                f"{leaf} hurdle must be {kinds}, got the string {sentinel!r}{where}; "
                "use a number such as -1, or replace the label in a preprocessor"
            )
        if not isinstance(sentinel, (int, float, str)):
            raise ValueError(
                f"{leaf} hurdle must be {kinds} or a non-empty tuple of them, "
                f"got {sentinel!r} ({type(sentinel).__name__}){where}; use a value such as -1"
            )
        if isinstance(sentinel, float) and math.isnan(sentinel):
            raise ValueError(
                f"{leaf} hurdle cannot contain NaN, got {sentinel!r}{where}; "
                "NaN never equals itself, so it cannot mark values. Remove it from hurdle"
            )
        if isinstance(sentinel, float) and math.isinf(sentinel):
            raise ValueError(
                f"{leaf} hurdle cannot contain an infinite value, got {sentinel!r}{where}; "
                "infinity is not a sentinel. Use a finite value such as -1, or replace infinities in a preprocessor"
            )
    return tuple(value) if isinstance(value, (list, tuple)) else value


def recheck(value: object, *, leaf: str, labels: bool) -> None:
    """Reject a stored hurdle that ``check`` would reject, where pydantic validators did not run.

    Mutations with ``validate=False`` store values as given, so a list cannot
    be converted here and is rejected with a pointer to a tuple instead.
    """
    if isinstance(value, list):
        raise ValueError(
            f"{leaf} hurdle must be stored as a tuple, got the list {value!r}; pass a tuple such as "
            f"{tuple(value)!r}, or update with validate=True"
        )
    check(value, leaf=leaf, labels=labels)


def require(leaf: str, hurdle: object | None, nullable: bool) -> None:
    """Reject a sentinel on a field that forbids nulls: a hurdle produces nulls by design."""
    if hurdle is not None and not nullable:
        raise ValueError(
            f"{leaf} sets hurdle={hurdle!r} and nullable=False: hurdle turns matching values into nulls, "
            "which nullable=False rejects. Remove nullable=False, or remove hurdle and replace the sentinel "
            "in a preprocessor"
        )


def warn(leaf: str, field: str, hurdle: object) -> None:
    """Report that a field reads its sentinels as null; its request calls this when the field is validated.

    ``leaf`` is the registered leaf type name, such as ``"number"``. Requests
    validate before the schema attaches them, so the report names the field
    rather than its address.
    """
    sentinels = hurdle if isinstance(hurdle, tuple) else (hurdle,)
    shown = " or ".join(repr(sentinel) for sentinel in sentinels)
    logger.bind(component="leaf", field=field).warning(
        f"leaf type '{leaf}' field '{field}' reads values equal to {shown} as null (hurdle={hurdle!r}); "
        "they are excluded from statistics and answers and predicted as the null state."
    )


def represent(sentinel: int | float | str, datatype: pa.DataType) -> int | float | str | None:
    """Return the sentinel as the comparable value it takes in a column of ``datatype``, or None if it cannot occur.

    Integer columns compare exact integers. Floating columns compare float64
    values: the sentinel is rounded to the column's precision, exactly as a
    stored value would be, and a sentinel that overflows the column's range
    cannot occur. ``pa.ArrowNotImplementedError`` propagates to the caller.
    """
    if pa.types.is_string(datatype) or pa.types.is_large_string(datatype):
        return sentinel if isinstance(sentinel, str) else None
    if isinstance(sentinel, str):
        return None
    if pa.types.is_integer(datatype):
        if isinstance(sentinel, float) and not sentinel.is_integer():
            return None
        whole = int(sentinel)
        if whole not in INTEGERS:
            return None
        try:
            scalar = pa.scalar(whole, type=pa.int64() if whole < 0 else pa.uint64()).cast(datatype, safe=True)
        except pa.ArrowInvalid:
            return None
        return scalar.as_py()
    try:
        number = float(sentinel)
    except OverflowError:
        return None
    # Arrow's safe integer-to-float cast is range-based, so exactness is decided here.
    if number != sentinel:
        return None
    try:
        scalar = pa.scalar(number).cast(datatype, safe=True)
    except pa.ArrowInvalid:
        return None
    widened = scalar.cast(pa.float64()).as_py()
    return widened if math.isfinite(widened) else None


def censor(
    values: pa.Array | pa.ChunkedArray,
    hurdle: object | None,
    *,
    leaf_type: LeafType,
    address: Address,
) -> pa.Array | pa.ChunkedArray:
    """Replace every value equal to a sentinel with an Arrow null.

    ``hurdle`` is a declaration ``check`` accepted: None, one sentinel, or a
    tuple of sentinels. Without a hurdle the values are returned unchanged. With one, the column is
    first unwrapped exactly as ``LeafType.prepare`` unwraps it, so dictionary,
    extension and union columns compare as plain values, and the unwrapped
    column is returned whether or not anything matched. Existing nulls never
    match, and column types without numbers or strings match nothing.
    """
    if hurdle is None:
        return values
    canonical = leaf_type.canonical(values.type)
    try:
        plain = leaf_type.normalize(values, canonical)
    except pa.ArrowException as error:
        raise TypeError(
            f"leaf type '{leaf_type.name}' at address '{address}' cannot safely normalize Arrow type "
            f"{values.type} to {canonical}; normalize it in a preprocessor"
        ) from error
    floating = pa.types.is_floating(canonical)
    if not (
        floating
        or pa.types.is_integer(canonical)
        or pa.types.is_string(canonical)
        or pa.types.is_large_string(canonical)
    ):
        return plain

    sentinels = hurdle if isinstance(hurdle, tuple) else (hurdle,)
    try:
        found = [
            comparable
            for sentinel in sentinels
            if isinstance(sentinel, (int, float, str)) and not isinstance(sentinel, bool)
            if (comparable := represent(sentinel, canonical)) is not None
        ]
        if not found:
            return plain
        if floating:
            # Arrow's is_in tells -0.0 from 0.0, and half floats compare only once widened.
            if 0.0 in found:
                found += [0.0, -0.0]
            matched = pc.is_in(pc.cast(plain, pa.float64()), value_set=pa.array(found, type=pa.float64()))
        else:
            matched = pc.is_in(plain, value_set=pa.array(found, type=canonical))
    except pa.ArrowNotImplementedError as error:
        raise TypeError(
            f"leaf type '{leaf_type.name}' at address '{address}' cannot compare hurdle={hurdle!r} "
            f"with Arrow type {canonical}; cast the column to int64, float64 or string in a preprocessor"
        ) from error
    if not pc.any(matched).as_py():
        return plain
    return nullify(plain, pc.invert(matched))


def screen(sources: Sources, hurdle: object | None, *, leaf_type: LeafType) -> Sources:
    """Censor every source input of one field, keeping structural presence untouched."""
    if hurdle is None or sources.vacant:
        return sources
    inputs = tuple(
        Projection(
            values=censor(item.values, hurdle, leaf_type=leaf_type, address=sources.address),
            present=item.present,
        )
        for item in sources.inputs
    )
    return replace(sources, inputs=inputs)


__all__ = ["Labels", "Numbers", "censor", "check", "recheck", "require", "screen", "warn"]
