"""Arrow and NumPy operations shared across the data path.

Arrow hands over values either as one contiguous ``pa.Array`` or as a
``pa.ChunkedArray`` of several. ``Values`` names that pair; the functions here
accept both.
"""

from __future__ import annotations

import hashlib
from typing import TypeAlias, TypeGuard, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

Values: TypeAlias = pa.Array | pa.ChunkedArray
ListType: TypeAlias = pa.ListType | pa.LargeListType | pa.FixedSizeListType


def chunks(values: Values) -> list[pa.Array]:
    """Return the contiguous arrays that make up ``values``."""

    return values.chunks if isinstance(values, pa.ChunkedArray) else [values]


def struct_rows(table: pa.Table) -> pa.ChunkedArray:
    """Return a table's rows as one struct per row."""

    if table.num_rows:
        return table.to_struct_array()
    # Arrow accepts an empty chunk list with a nested type; its stubs omit that overload.
    return pa.chunked_array([], type=pa.struct(list(table.schema)))  # pyrefly: ignore[no-matching-overload]


def to_bools(values: Values) -> np.ndarray:
    """Read an Arrow Boolean array as NumPy, counting nulls as False."""

    if values.null_count:
        # Arrow accepts a Python fill value; its stubs require a Scalar.
        values = cast(Values, pc.fill_null(values, False))  # pyrefly: ignore[bad-specialization]
    return values.to_numpy(zero_copy_only=False).astype(bool, copy=False)


def validity(values: Values) -> np.ndarray:
    """Return which entries hold a value.

    Unlike ``pc.is_valid``, this sees a null through a dictionary (a valid
    index to a null dictionary entry) and through a union (a valid type code
    to a null member).
    """

    if isinstance(values, pa.ChunkedArray):
        if not values.chunks:
            return np.empty(0, dtype=bool)
        return np.concatenate([validity(chunk) for chunk in values.chunks])
    if isinstance(values, pa.ExtensionArray):
        return validity(values.storage)
    if pa.types.is_dictionary(values.type):
        values = cast(pa.DictionaryArray, values)
        indexed = to_bools(pc.is_valid(values.indices))
        # Arrow accepts a Python fill value; its stubs require a Scalar.
        indices = cast(pa.Array, pc.fill_null(values.indices, 0))  # pyrefly: ignore[bad-specialization]
        entries = indices.to_numpy(zero_copy_only=False)
        result = indexed.copy()
        result[indexed] &= validity(values.dictionary)[entries[indexed]]
        return result
    if not pa.types.is_union(values.type):
        return to_bools(pc.is_valid(values)) if values.null_count else np.ones(len(values), dtype=bool)

    codes, offsets = union_codes(values)
    values = cast(pa.UnionArray, values)
    result = np.zeros(len(values), dtype=bool)
    for index, code in enumerate(values.type.type_codes):
        chosen = codes == code
        member = validity(values.field(index))
        result[chosen] = member[offsets[chosen]] if offsets is not None else member[chosen]
    return result


def union_codes(values: pa.Array) -> tuple[np.ndarray, np.ndarray | None]:
    """Return each union entry's type code and, for a dense union, its offset into that member's array."""

    if not isinstance(values, pa.UnionArray):
        raise TypeError(f"union_codes needs an Arrow UnionArray, got {type(values).__name__}")
    buffers = values.buffers()
    codes = pa.Array.from_buffers(pa.int8(), len(values), [None, buffers[1]], offset=values.offset)
    if values.type.mode != "dense":
        return codes.to_numpy(zero_copy_only=False), None
    offsets = pa.Array.from_buffers(pa.int32(), len(values), [None, buffers[2]], offset=values.offset)
    return codes.to_numpy(zero_copy_only=False), offsets.to_numpy(zero_copy_only=False)


def has_dictionary(datatype: pa.DataType) -> bool:
    """Return whether a dictionary type occurs anywhere inside ``datatype``."""

    if pa.types.is_dictionary(datatype):
        return True
    if isinstance(datatype, pa.ExtensionType):
        return has_dictionary(datatype.storage_type)
    if is_list_type(datatype):
        return has_dictionary(datatype.value_type)
    if pa.types.is_struct(datatype) or pa.types.is_union(datatype):
        return any(has_dictionary(field.type) for field in datatype)
    if pa.types.is_map(datatype):
        return has_dictionary(datatype.key_type) or has_dictionary(datatype.item_type)
    return False


def compact(values: Values) -> Values:
    """Merge chunks into one array, unless they carry dictionaries.

    Each chunk's dictionary is independent, so merging them would re-encode
    every value.
    """

    if not isinstance(values, pa.ChunkedArray):
        return values
    if values.num_chunks == 1:
        return values.chunk(0)
    if values.num_chunks and not has_dictionary(values.type):
        return values.combine_chunks()
    return values


def keep(values: Values, mask: np.ndarray) -> Values:
    """Keep the entries where ``mask`` is True."""

    # Arrow's filter rejects a ChunkedArray without chunks, so the trivial masks skip it.
    if mask.all():
        return compact(values)
    if not mask.any():
        return compact(values.slice(0, 0))
    return compact(pc.filter(values, pa.array(mask, type=pa.bool_())))


def nullify(values: Values, present: Values) -> Values:
    """Set entries to null where ``present`` is False, keeping their type and positions."""

    if pa.types.is_string(values.type) or pa.types.is_large_string(values.type):
        # Arrow 20's if_else can produce invalid offsets for sliced strings.
        absent = pc.invert(present)
        if isinstance(absent, pa.ChunkedArray):
            absent = absent.combine_chunks()
        return pc.replace_with_mask(values, absent, pa.scalar(None, type=values.type))
    return pc.if_else(present, values, None)


def is_list_type(datatype: pa.DataType) -> TypeGuard[ListType]:
    """Return whether ``datatype`` is a list, large list, or fixed-size list."""

    return pa.types.is_list(datatype) or pa.types.is_large_list(datatype) or pa.types.is_fixed_size_list(datatype)


def unpack_list(values: pa.Array) -> tuple[np.ndarray, pa.Array, np.ndarray]:
    """Split a list array into offsets, the flat child array, and which lists are non-null.

    List ``i`` holds ``children[offsets[i]:offsets[i + 1]]``. The offsets index
    the whole child array, so those of a sliced list array need not start at zero.
    """

    valid = pc.is_valid(values).to_numpy(zero_copy_only=False)
    if pa.types.is_fixed_size_list(values.type):
        fixed = cast(pa.FixedSizeListArray, values)
        size = fixed.type.list_size
        start = fixed.offset * size
        offsets = np.arange(start, start + len(fixed) * size + 1, size, dtype=np.int64)
        return offsets, fixed.values, valid

    variable = cast(pa.ListArray | pa.LargeListArray, values)
    return variable.offsets.to_numpy(zero_copy_only=False), variable.values, valid


def enumerate_runs(lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number the elements of consecutive runs.

    Run lengths ``[2, 0, 3]`` give each element's run, ``[0, 0, 2, 2, 2]``,
    and its position within that run, ``[0, 1, 0, 1, 2]``.
    """

    run = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
    first = np.cumsum(lengths) - lengths
    return run, np.arange(len(run), dtype=np.int64) - first[run]


def digest(payload: str) -> int:
    """Hash a description of a random draw to a 64-bit seed; equal descriptions repeat the draw."""

    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def seeded(payload: str) -> np.random.Generator:
    """Return a NumPy generator seeded from ``payload``."""

    return np.random.default_rng(digest(payload))


__all__: list[str] = []
