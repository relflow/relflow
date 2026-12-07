"""Lists over one flat array of elements, the way Arrow stores them.

Arrow stores a list array as one flat array of elements plus offsets: list
``i`` holds ``elements[offsets[i]:offsets[i + 1]]``. ``Lists`` keeps a start
and a length per list instead, so the same object also describes a window cut
from each list, which need not cover its list or touch its neighbors.

This is TensorFlow's ``RowPartition`` (``row_splits``, ``row_lengths``,
``value_rowids``) under other names, because relflow already calls the
elements of a collection its rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


@dataclass(frozen=True, slots=True)
class Lists:
    """Where each list's elements sit in a flat array."""

    starts: np.ndarray  # int64: the index of each list's first element
    lengths: np.ndarray  # int64: elements per list
    valid: np.ndarray  # bool: the list is not null

    @classmethod
    def from_offsets(cls, offsets: np.ndarray, valid: np.ndarray | None = None) -> Lists:
        """Lists laid end to end: list ``i`` holds elements ``offsets[i]`` up to ``offsets[i + 1]``."""

        offsets = np.asarray(offsets).astype(np.int64, copy=False)
        valid = np.ones(len(offsets) - 1, dtype=bool) if valid is None else valid
        return cls(starts=offsets[:-1], lengths=np.diff(offsets), valid=valid)

    @classmethod
    def of(cls, array: pa.Array) -> tuple[Lists, pa.Array]:
        """Return the lists of an Arrow list array and the flat array holding their elements.

        Indices count from the start of the flat array, so those of a sliced
        list array need not start at zero.
        """

        valid = pc.is_valid(array).to_numpy(zero_copy_only=False)
        if pa.types.is_fixed_size_list(array.type):
            fixed = cast(pa.FixedSizeListArray, array)
            size = fixed.type.list_size
            starts = np.arange(fixed.offset, fixed.offset + len(fixed), dtype=np.int64) * size
            return cls(starts=starts, lengths=np.full(len(fixed), size, dtype=np.int64), valid=valid), fixed.values
        variable = cast(pa.ListArray | pa.LargeListArray, array)
        return cls.from_offsets(variable.offsets.to_numpy(zero_copy_only=False), valid), variable.values

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def ends(self) -> np.ndarray:
        """One past the index of each list's last element."""

        return self.starts + self.lengths

    @property
    def total(self) -> int:
        """The number of elements across all lists."""

        return int(self.lengths.sum())

    def bounds(self) -> tuple[int, int]:
        """The first element and one past the last, for lists laid end to end."""

        if not len(self):
            return 0, 0
        return int(self.starts[0]), int(self.ends[-1])

    def list_index(self) -> np.ndarray:
        """For each element, the index of the list that holds it."""

        return np.repeat(np.arange(len(self), dtype=np.int64), self.lengths)

    def positions(self) -> np.ndarray:
        """Each element's position within its list."""

        first = np.cumsum(self.lengths) - self.lengths
        return np.arange(self.total, dtype=np.int64) - np.repeat(first, self.lengths)

    def element_index(self) -> np.ndarray:
        """Each element's index in the flat array."""

        return np.repeat(self.starts, self.lengths) + self.positions()

    def window(self, offset: np.ndarray | int, lengths: np.ndarray) -> Lists:
        """The ``lengths[i]`` elements of each list ``i`` that start ``offset[i]`` elements in."""

        return Lists(starts=self.starts + offset, lengths=lengths, valid=self.valid)

    def shifted(self, by: np.ndarray | int) -> Lists:
        """The same lists, each starting ``by`` elements later."""

        return Lists(starts=self.starts + by, lengths=self.lengths, valid=self.valid)

    def slots(self, parents: np.ndarray, width: int) -> np.ndarray:
        """Each element's slot on a grid that adds an axis ``width`` wide below each list's parent slot."""

        return np.repeat(parents, self.lengths) * width + self.positions()


__all__: list[str] = []
