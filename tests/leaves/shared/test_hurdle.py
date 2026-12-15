import ast
import math
from logging.handlers import BufferingHandler
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import relflow as rf
from relflow.data.query import Projection
from relflow.data.ragged import Sources
from relflow.leaves.base import LEAF_TYPES
from relflow.leaves.shared import hurdle
from relflow.logging import logger
from relflow.logging.config import CONTEXT
from relflow.schema.enums import State, Strata

ADDRESS = rf.Address("/", "amount")
NUMBER = LEAF_TYPES["number"]
CATEGORY = LEAF_TYPES["category"]
SOURCE = Path(__file__).resolve().parents[3] / "src" / "relflow"


class Measure(pa.ExtensionType):
    """A test-local extension type over float64 storage."""

    def __init__(self) -> None:
        super().__init__(pa.float64(), "relflow.test.measure")

    def __arrow_ext_serialize__(self) -> bytes:
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type: pa.DataType, serialized: bytes) -> "Measure":
        return cls()


def censor(values: pa.Array | pa.ChunkedArray, sentinel: object, leaf_type=NUMBER) -> list:
    return hurdle.censor(values, sentinel, leaf_type=leaf_type, address=ADDRESS).to_pylist()


def sources(values: pa.Array, present: pa.Array | None = None, *, vacant: bool = False) -> Sources:
    rows = len(values)
    return Sources(
        inputs=() if vacant else (Projection(values=values, present=present or pa.repeat(pa.scalar(True), rows)),),
        placement=np.arange(rows, dtype=np.int64),
        shape=(rows, 1),
        decisions=(),
        strata=Strata.train,
        address=ADDRESS,
        vacant=vacant,
    )


def test_censor_without_a_hurdle_returns_the_same_object():
    values = pa.array([5.0, -1.0]).dictionary_encode()
    assert hurdle.censor(values, None, leaf_type=NUMBER, address=ADDRESS) is values


@pytest.mark.parametrize("sentinel", [-1, (-1,)], ids=["single", "tuple"])
def test_censor_matches_one_sentinel_in_either_checked_form(sentinel):
    assert censor(pa.array([5, -1, 7]), sentinel) == [5, None, 7]


def test_censor_matches_several_sentinels_in_one_pass(monkeypatch: pytest.MonkeyPatch):
    calls = []
    original = pc.is_in
    monkeypatch.setattr(pc, "is_in", lambda *args, **kwargs: calls.append(1) or original(*args, **kwargs))

    assert censor(pa.array([5, -1, 999, -9, 7]), (-1, 999, -9)) == [5, None, None, None, 7]
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("values", "sentinel"),
    [(pa.array([5.0, -1.0, 7.0]), -1), (pa.array([5, -1, 7]), -1.0)],
    ids=["int-sentinel-float-column", "float-sentinel-int-column"],
)
def test_censor_matches_numerically_equal_values_across_int_and_float(values, sentinel):
    assert censor(values, sentinel) == [values[0].as_py(), None, values[2].as_py()]


@pytest.mark.parametrize(
    ("values", "sentinel"),
    [
        (pa.array([5, -1, 7]), -1.5),
        (pa.array([5, 255, 7], type=pa.uint8()), -1),
        (pa.array([5, 7], type=pa.int8()), 2**64),
        (pa.array([np.inf, 5.0], type=pa.float16()), 1e10),
        (pa.array([1.0, 2.0]), 2**53 + 1),
    ],
    ids=["fraction-in-int", "negative-in-uint8", "beyond-uint64", "overflows-float16", "inexact-in-float64"],
)
def test_censor_skips_sentinels_the_column_cannot_hold(values, sentinel):
    assert censor(values, sentinel) == values.to_pylist()


def test_censor_matches_an_exact_large_integer_in_a_float_column():
    assert censor(pa.array([float(2**62), 1.0]), 2**62) == [None, 1.0]


def test_censor_rounds_a_float_sentinel_to_the_column_precision():
    assert censor(pa.array([0.1, 0.2], type=pa.float32()), 0.1) == [None, pytest.approx(0.2)]


def test_censor_zero_matches_negative_zero():
    assert censor(pa.array([0.0, -0.0, 1.0]), 0) == [None, None, 1.0]


def test_censor_keeps_existing_nulls_and_nan():
    result = censor(pa.array([None, -1.0, math.nan, 2.0]), -1)
    assert result[:2] == [None, None] and math.isnan(result[2]) and result[3] == 2.0


def test_censor_keeps_chunked_arrays_chunked_with_their_length():
    values = pa.chunked_array([[5.0, -1.0], [-1.0, None, 7.0]])
    result = hurdle.censor(values, -1, leaf_type=NUMBER, address=ADDRESS)
    assert isinstance(result, pa.ChunkedArray)
    assert result.to_pylist() == [5.0, None, None, None, 7.0]


def test_censor_nulls_a_column_of_only_sentinels():
    assert censor(pa.array([-1, -1, -1]), -1) == [None, None, None]


@pytest.mark.parametrize("datatype", [pa.string(), pa.large_string()])
def test_censor_matches_string_sentinels_on_string_columns(datatype):
    values = pa.array(["low", "N/A", None, "?"], type=datatype)
    assert censor(values, ("N/A", "?"), CATEGORY) == ["low", None, None, None]


def test_censor_numeric_sentinel_on_a_string_column_changes_nothing():
    values = pa.array(["-1", "low"])
    assert censor(values, -1, CATEGORY) == ["-1", "low"]


def test_censor_string_sentinel_on_a_numeric_column_changes_nothing():
    assert censor(pa.array([-1, 2]), "-1") == [-1, 2]


@pytest.mark.parametrize(
    ("values", "datatype"),
    [
        (pa.array([5.0, -1.0, None, 7.0]).dictionary_encode(), pa.float64()),
        (pa.array([5, -1, None, 7]).dictionary_encode(), pa.int64()),
        (pa.ExtensionArray.from_storage(Measure(), pa.array([5.0, -1.0, None, 7.0])), pa.float64()),
        (
            pa.UnionArray.from_sparse(
                pa.array([0, 0, 0, 1], type=pa.int8()),
                [pa.array([5, -1, None, 0], type=pa.int64()), pa.array([0.0, 0.0, 0.0, 7.0])],
            ),
            pa.float64(),
        ),
        (pa.array(np.array([5, -1, 0, 7], dtype=np.float16), mask=np.array([0, 0, 1, 0], bool)), pa.float16()),
    ],
    ids=["dictionary-float", "dictionary-int", "extension", "sparse-union", "half-float"],
)
def test_censor_unwraps_wrapped_columns_before_matching(values, datatype):
    result = hurdle.censor(values, -1, leaf_type=NUMBER, address=ADDRESS)
    assert result.type == datatype
    assert result.to_pylist() == [5, None, None, 7]


def test_censor_returns_the_unwrapped_column_even_without_a_match():
    result = hurdle.censor(pa.array([5.0, 7.0]).dictionary_encode(), 99, leaf_type=NUMBER, address=ADDRESS)
    assert result.type == pa.float64()
    assert result.to_pylist() == [5.0, 7.0]


def test_censor_leaves_unsupported_column_types_to_the_leaf_type_check():
    values = pa.array([True, False])
    assert hurdle.censor(values, -1, leaf_type=NUMBER, address=ADDRESS).to_pylist() == [True, False]


def test_censor_translates_an_unimplemented_comparison(monkeypatch: pytest.MonkeyPatch):
    def unimplemented(*args, **kwargs):
        raise pa.ArrowNotImplementedError("no kernel")

    monkeypatch.setattr(pc, "is_in", unimplemented)

    with pytest.raises(TypeError, match=r"address '/amount'.*hurdle=-1.*in a preprocessor") as raised:
        hurdle.censor(pa.array([5, -1]), -1, leaf_type=NUMBER, address=ADDRESS)
    assert isinstance(raised.value.__cause__, pa.ArrowNotImplementedError)


def test_censor_raises_the_prepare_message_when_normalize_fails(monkeypatch: pytest.MonkeyPatch):
    def failing(values, datatype):
        raise pa.ArrowInvalid("cannot normalize")

    values = pa.array([5.0, -1.0]).dictionary_encode()
    monkeypatch.setattr(NUMBER, "normalize", failing)

    with pytest.raises(TypeError) as expected:
        NUMBER.prepare(values, address=ADDRESS)
    with pytest.raises(TypeError) as raised:
        hurdle.censor(values, -1, leaf_type=NUMBER, address=ADDRESS)
    assert str(raised.value) == str(expected.value)
    assert isinstance(raised.value.__cause__, pa.ArrowInvalid)


def test_screen_returns_the_same_sources_without_a_hurdle_or_values():
    present = sources(pa.array([5.0, -1.0]))
    vacant = sources(pa.array([5.0, -1.0]), vacant=True)
    assert hurdle.screen(present, None, leaf_type=NUMBER) is present
    assert hurdle.screen(vacant, -1, leaf_type=NUMBER) is vacant


def test_screen_keeps_presence_so_pristine_reads_a_sentinel_as_null():
    present = pa.array([True, True, True, False])
    original = sources(pa.array([5.0, -1.0, None, -1.0]), present)

    screened = hurdle.screen(original, -1, leaf_type=NUMBER)

    (item,) = screened.inputs
    assert item.present is present
    assert item.values.to_pylist() == [5.0, None, None, None]
    state = screened.single().pristine.state.to_pylist()
    assert state == [State.valued, State.null, State.null, State.padded]
    assert original.single().pristine.state.to_pylist() == [State.valued, State.valued, State.null, State.padded]


@pytest.mark.parametrize(
    ("value", "labels", "shown", "fix"),
    [
        (True, False, "True", "use 1 or 0"),
        ((-1, False), False, "False in (-1, False)", "use 1 or 0"),
        (math.nan, False, "nan", "Remove it from hurdle"),
        (math.inf, False, "inf", "Use a finite value"),
        (-math.inf, False, "-inf", "Use a finite value"),
        ((-1, math.inf), False, "inf in (-1, inf)", "Use a finite value"),
        ((), False, "()", "use None to disable it"),
        ([], False, "[]", "use None to disable it"),
        ("N/A", False, "'N/A'", "use a number such as -1"),
        ({"value": -1}, True, "{'value': -1}", "use a value such as -1"),
        ((-1, None), True, "None", "use a value such as -1"),
    ],
)
def test_check_rejects_values_that_cannot_be_sentinels(value, labels, shown, fix):
    with pytest.raises(ValueError) as raised:
        hurdle.check(value, leaf="Number", labels=labels)
    message = str(raised.value)
    assert message.startswith("Number hurdle")
    assert shown in message
    assert fix in message


@pytest.mark.parametrize(
    ("value", "labels", "expected"),
    [
        (None, False, None),
        (-1, False, -1),
        (-1.5, False, -1.5),
        (2**62, False, 2**62),
        ([-1, 999], False, (-1, 999)),
        ((-1, 999.5), False, (-1, 999.5)),
        ("N/A", True, "N/A"),
        (["N/A", -1], True, ("N/A", -1)),
    ],
)
def test_check_accepts_sentinels_and_turns_lists_into_tuples(value, labels, expected):
    result = hurdle.check(value, leaf="Number", labels=labels)
    assert result == expected
    assert type(result) is type(expected)


def test_require_rejects_a_hurdle_on_a_field_that_forbids_nulls():
    with pytest.raises(ValueError, match=r"Number sets hurdle=-1 and nullable=False.*Remove nullable=False"):
        hurdle.require("Number", -1, False)


@pytest.mark.parametrize(("sentinel", "nullable"), [(-1, True), (None, False), (None, True)])
def test_require_accepts_nullable_fields_and_fields_without_a_hurdle(sentinel, nullable):
    assert hurdle.require("Number", sentinel, nullable) is None


@pytest.mark.parametrize(
    ("sentinel", "shown"),
    [(-1, "-1 as null (hurdle=-1)"), ((-1, 999.5), "-1 or 999.5 as null (hurdle=(-1, 999.5))")],
    ids=["single", "tuple"],
)
def test_warn_names_the_field_and_its_sentinels(sentinel, shown):
    records = BufferingHandler(capacity=10)
    records.setLevel("WARNING")
    logger.logger.addHandler(records)
    try:
        hurdle.warn("number", ADDRESS, sentinel)
    finally:
        logger.logger.removeHandler(records)

    (record,) = records.buffer
    assert record.getMessage() == (
        f"leaf type 'number' at address '/amount' reads values equal to {shown}; "
        "they are excluded from statistics and answers and predicted as the null state."
    )
    assert getattr(record, CONTEXT) == {"component": "leaf", "address": "/amount"}


def test_shared_data_and_model_code_never_import_the_hurdle_helper():
    """Rule 2 of leaves.shared: downstream packages call generic protocols, not leaf-owned helpers."""
    offenders = []
    for package in ("data", "model", "nn"):
        for path in sorted((SOURCE / package).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
                else:
                    continue
                if any(name == "relflow.leaves.shared.hurdle" for name in names):
                    offenders.append(str(path.relative_to(SOURCE)))
    assert offenders == []
