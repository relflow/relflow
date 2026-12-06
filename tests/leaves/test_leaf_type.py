import pkgutil
import sys
import uuid
from decimal import Decimal
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from lightning.pytorch import Callback

import relflow as rf
import relflow.leaves
from relflow.leaves import builtin
from relflow.leaves.base import (
    LEAF_TYPES,
    DecoderBase,
    EmbedderBase,
    EncodingBase,
    LeafType,
    RequestBase,
)
from relflow.schema.enums import Component, Strata
from relflow.schema.tree import Address, Node


def leaf_type_name(prefix: str = "leaf_type") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def build_leaf_type() -> LeafType:
    leaf_type = LeafType(name=leaf_type_name(), types=(object,))

    class Request(RequestBase):
        type: str = leaf_type.name

    class Encoding(EncodingBase):
        @classmethod
        def new(cls, sources, *, schema, context):
            return object()

    class Embedder(EmbedderBase):
        def forward(self, values):
            return values

    class Decoder(DecoderBase):
        pass

    leaf_type.register(Component.Request, Request)
    leaf_type.register(Component.Encoding, Encoding)
    leaf_type.register(Component.Embedder, Embedder)
    leaf_type.register(Component.Decoder, Decoder)

    def objective(module, prediction, batch, strata):
        return 3.14

    def output(module: object, address: object) -> pa.StructType:
        return pa.struct([])

    def write(module: object, prediction: object, datatype: pa.StructType | None) -> None:
        return None

    leaf_type.register(Component.loss, objective)
    leaf_type.register(Component.output, output)
    leaf_type.register(Component.write, write)

    return leaf_type


def test_leaf_type_rejects_invalid_name():
    with pytest.raises(ValueError, match="lowercase letters"):
        LeafType(name="Bad-Name", types=(str,))


@pytest.mark.parametrize(
    "queries",
    [True, -1, (), (1, -1), (True,), (1, 1.0), slice(-1, 3), slice(2, 2), slice(0, 3, 0), slice(0, 3, -1), "1"],
)
def test_leaf_type_rejects_invalid_query_counts_without_registering(queries):
    name = leaf_type_name("badqueries")
    with pytest.raises((TypeError, ValueError), match="quer"):
        LeafType(name=name, types=(str,), queries=queries)
    assert name not in LEAF_TYPES


def test_leaf_type_requires_value_types_without_polluting_registry():
    name = leaf_type_name("missingtypes")

    with pytest.raises(TypeError):
        LeafType(name=name)  # ty: ignore[missing-argument]

    assert name not in LEAF_TYPES


@pytest.mark.parametrize(
    "value_types",
    [
        pytest.param([], id="list"),
        pytest.param((), id="empty"),
        pytest.param(("str",), id="non-type"),
        pytest.param((Any,), id="typing-any"),
        pytest.param((list[int],), id="parameterized-generic"),
        pytest.param((int, int | float), id="overlapping-families"),
        pytest.param((str, str), id="duplicate-type"),
        pytest.param((list,), id="list-container"),
        pytest.param((tuple,), id="tuple-container"),
        pytest.param((np.ndarray,), id="numpy-array-container"),
        pytest.param((np.int64,), id="numpy-scalar"),
    ],
)
def test_leaf_type_rejects_invalid_value_type_families_without_polluting_registry(value_types):
    name = leaf_type_name("badtypes")

    with pytest.raises((TypeError, ValueError)):
        LeafType(name=name, types=value_types)

    assert name not in LEAF_TYPES


def test_leaf_type_stores_separate_and_union_value_type_families():
    name = leaf_type_name("families")
    leaf_type = LeafType(name=name, types=(str, bytes, int | float))
    try:
        assert leaf_type.types == (str, bytes, int | float)
        with pytest.raises(AttributeError):
            leaf_type.types = (object,)  # ty: ignore[invalid-assignment]
    finally:
        LEAF_TYPES.pop(name, None)


def test_leaf_type_stores_immutable_runtime_requirements():
    name = leaf_type_name("requires")
    leaf_type = LeafType(
        name=name,
        types=(str,),
        requires={"example.codec": "example-codec[fast] >= 2"},
    )
    try:
        assert leaf_type.requires == {"example.codec": "example-codec[fast] >= 2"}
        with pytest.raises(TypeError):
            leaf_type.requires["other"] = "other"  # type: ignore[index]
    finally:
        LEAF_TYPES.pop(name, None)


@pytest.mark.parametrize(
    ("requires", "error"),
    [
        pytest.param([], TypeError, id="non-mapping"),
        pytest.param({"bad-name": "example"}, ValueError, id="invalid-import"),
        pytest.param({1: "example"}, ValueError, id="non-string-import"),
        pytest.param({"example": ""}, ValueError, id="empty-requirement"),
        pytest.param({"example": None}, ValueError, id="non-string-requirement"),
    ],
)
def test_leaf_type_rejects_invalid_runtime_requirements_without_polluting_registry(requires, error):
    name = leaf_type_name("badrequires")

    with pytest.raises(error):
        LeafType(name=name, types=(str,), requires=requires)

    assert name not in LEAF_TYPES


def test_leaf_type_requires_reports_all_missing_imports_and_install_targets():
    name = leaf_type_name("missingpackages")
    first = f"missing_{uuid.uuid4().hex}"
    second = f"missing_{uuid.uuid4().hex}"
    leaf_type = LeafType(
        name=name,
        types=(str,),
        requires={first: "example[first]", second: "example[second]"},
    )
    try:
        with pytest.raises(ModuleNotFoundError) as raised:
            leaf_type.require(address=Address("/value"))

        message = str(raised.value)
        assert raised.value.name == first
        assert "/value" in message
        assert name in message
        assert first in message
        assert second in message
        assert "uv add 'example[first]' 'example[second]'" in message
    finally:
        LEAF_TYPES.pop(name, None)


def test_leaf_type_requires_accepts_imported_modules_without_specs(monkeypatch: pytest.MonkeyPatch):
    name = leaf_type_name("loadedpackage")
    module = f"loaded_{uuid.uuid4().hex}"
    marker = object()
    leaf_type = LeafType(name=name, types=(str,), requires={module: "example-loaded"})
    monkeypatch.setitem(sys.modules, module, marker)
    try:
        leaf_type.require(address=Address("/value"))
    finally:
        LEAF_TYPES.pop(name, None)


def test_custom_value_type_requires_and_uses_an_arrow_matcher():
    missing = leaf_type_name("decimalmissing")
    with pytest.raises(TypeError, match="custom value type.*require arrow matchers.*Decimal"):
        LeafType(name=missing, types=(Decimal,))
    assert missing not in LEAF_TYPES

    name = leaf_type_name("decimal")
    leaf_type = LeafType(name=name, types=(Decimal,), arrow={Decimal: pa.types.is_decimal})
    try:
        assert leaf_type.accepts(pa.decimal128(12, 2))
        assert leaf_type.accepts(pa.decimal256(50, 8))
        assert not leaf_type.accepts(pa.float64())
    finally:
        LEAF_TYPES.pop(name, None)


def test_custom_arrow_matcher_sees_extension_type_before_storage():
    class Identifier:
        pass

    class IdentifierType(pa.ExtensionType):
        def __init__(self):
            super().__init__(pa.binary(16), f"relflow.test.identifier.{uuid.uuid4().hex}")

        def __arrow_ext_serialize__(self):
            return b""

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type, serialized):
            return cls()

    datatype = IdentifierType()
    name = leaf_type_name("leaf_type")
    leaf_type = LeafType(
        name=name,
        types=(Identifier,),
        arrow={Identifier: lambda candidate: isinstance(candidate, IdentifierType)},
    )
    bytes_name = leaf_type_name("extensionstorage")
    bytes_leaf_type = LeafType(name=bytes_name, types=(bytes,))
    try:
        assert leaf_type.accepts(datatype)
        assert bytes_leaf_type.accepts(datatype)

        values = pa.ExtensionArray.from_storage(
            datatype,
            pa.array([b"0123456789abcdef"], type=pa.binary(16)),
        )
        assert leaf_type.prepare(values, address=Address("/value")) is values
        prepared = bytes_leaf_type.prepare(values, address=Address("/value"))
        assert prepared.type == pa.binary(16)
        assert prepared.to_pylist() == [b"0123456789abcdef"]
    finally:
        LEAF_TYPES.pop(name, None)
        LEAF_TYPES.pop(bytes_name, None)


def test_leaf_type_prepare_decodes_dictionary_wrappers_recursively():
    leaf_type = LeafType(name=leaf_type_name("dictionary"), types=(str,), lists=True)
    dictionary = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, 0], type=pa.int8()),
        pa.array(["A", "B"]),
    )
    values = pa.ListArray.from_arrays(pa.array([0, 2, 3]), dictionary)
    try:
        prepared = leaf_type.prepare(values, address=Address("/value"))

        assert prepared.type == pa.list_(pa.string())
        assert prepared.to_pylist() == [["A", "B"], ["A"]]
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_prepare_promotes_compatible_unions_recursively():
    leaf_type = LeafType(name=leaf_type_name("union"), types=(int | float,), lists=True)
    union = pa.UnionArray.from_dense(
        pa.array([0, 1, 0], type=pa.int8()),
        pa.array([0, 0, 1], type=pa.int32()),
        [pa.array([1, 3], type=pa.int64()), pa.array([2.5], type=pa.float64())],
    )
    values = pa.ListArray.from_arrays(pa.array([0, 2, 3]), union)
    try:
        prepared = leaf_type.prepare(values, address=Address("/value"))

        assert prepared.type == pa.list_(pa.float64())
        assert prepared.to_pylist() == [[1.0, 2.5], [3.0]]
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_prepare_reports_unsafe_union_promotion_with_context():
    leaf_type = LeafType(name=leaf_type_name("unsafeunion"), types=(int,))
    values = pa.UnionArray.from_dense(
        pa.array([0, 1], type=pa.int8()),
        pa.array([0, 0], type=pa.int32()),
        [pa.array([1], type=pa.int64()), pa.array([2**63], type=pa.uint64())],
    )
    try:
        with pytest.raises(TypeError, match=f"leaf type '{leaf_type.name}'.*/value.*cannot safely normalize"):
            leaf_type.prepare(values, address=Address("/value"))
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_custom_matchers_preserve_declared_union_family_boundaries():
    datatype = pa.dense_union(
        [
            pa.field("text", pa.string()),
            pa.field("decimal", pa.decimal128(12, 2)),
        ]
    )
    union_name = leaf_type_name("unionfamily")
    union = LeafType(
        name=union_name,
        types=(str | Decimal,),
        arrow={Decimal: pa.types.is_decimal},
    )
    separate_name = leaf_type_name("separatefamilies")
    separate = LeafType(
        name=separate_name,
        types=(str, Decimal),
        arrow={Decimal: pa.types.is_decimal},
    )
    try:
        assert union.accepts(datatype)
        assert not separate.accepts(datatype)
    finally:
        LEAF_TYPES.pop(union_name, None)
        LEAF_TYPES.pop(separate_name, None)


def test_leaf_type_rejects_invalid_arrow_matcher_declarations():
    with pytest.raises(TypeError, match="arrow must be a mapping"):
        LeafType(name=leaf_type_name("arrowmapping"), types=(int,), arrow=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="absent from types"):
        LeafType(name=leaf_type_name("arrowkey"), types=(int,), arrow={float: pa.types.is_floating})
    with pytest.raises(TypeError, match="must be callable"):
        LeafType(name=leaf_type_name("arrowcallable"), types=(int,), arrow={int: object()})  # type: ignore[dict-item]


def test_leaf_type_judges_python_ingress_after_arrow_canonicalization():
    values = pa.array(["text", b"bytes"])
    name = leaf_type_name("canonical")
    leaf_type = LeafType(name=name, types=(str, bytes))
    try:
        assert pa.types.is_binary(values.type)
        assert leaf_type.accepts(values.type)
    finally:
        LEAF_TYPES.pop(name, None)


def test_leaf_type_warns_and_overwrites_duplicate_name():
    name = leaf_type_name("duplicate")
    first = LeafType(name=name, types=(str,))
    try:
        with pytest.warns(UserWarning, match="overriding its registration"):
            second = LeafType(name=name, types=(str,))

        assert LEAF_TYPES[name] is second
        assert LEAF_TYPES[name] is not first
    finally:
        LEAF_TYPES.pop(name, None)


def test_leaf_type_registers_explicit_components_without_signature_policing():
    leaf_type = build_leaf_type()
    try:
        assert Component.Request in leaf_type.components
        assert Component.Encoding in leaf_type.components
        assert Component.Embedder in leaf_type.components
        assert Component.Decoder in leaf_type.components
        assert Component.loss in leaf_type.components
        assert Component.output in leaf_type.components
        assert Component.write in leaf_type.components

        value = leaf_type.loss(object(), prediction=object(), batch=object(), strata=Strata.train)
        assert value == 3.14
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_write_defaults_to_no_output_when_unregistered():
    leaf_type = LeafType(name=leaf_type_name("defaultwrite"), types=(object,))
    try:
        assert leaf_type.write(module=object(), prediction=object(), datatype=None) is None
        assert Component.write not in leaf_type.components
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_output_defaults_to_no_output_when_unregistered():
    leaf_type = LeafType(name=leaf_type_name("defaultoutput"), types=(object,))
    try:
        assert leaf_type.output(module=object(), address=object()) is None
        assert Component.output not in leaf_type.components
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_observation_components_default_to_no_op():
    leaf_type = LeafType(name=leaf_type_name("defaultobserve"), types=(object,))
    try:
        assert (
            leaf_type.observe(
                field=object(),
                address=Address("/value"),
                schema=object(),
                state=None,
                learn=False,
            )
            is None
        )
        assert (
            leaf_type.learn(
                module=object(),
                observation=object(),
                address=Address("/value"),
                strata=Strata.train,
            )
            is None
        )
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_explicit_component_role_overrides_a_misleading_function_name():
    leaf_type = LeafType(name=leaf_type_name("explicitrole"), types=(object,))

    def output(module, prediction, datatype):
        return None

    try:
        assert leaf_type.register("write", output) is output
        assert leaf_type.write is output
        assert Component.output not in leaf_type.components
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_accepts_callable_objects_without_a_name_or_annotations():
    class Writer:
        def __init__(self):
            self.arguments = None

        def __call__(self, **arguments):
            self.arguments = arguments
            return None

    leaf_type = LeafType(name=leaf_type_name("callableobject"), types=(object,))
    writer = Writer()
    try:
        assert leaf_type.register(Component.write, writer) is writer
        assert leaf_type.write(module=1, prediction=2, datatype=None) is None
        assert writer.arguments == {"module": 1, "prediction": 2, "datatype": None}
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_component_decorators_preserve_callable_identity():
    leaf_type = LeafType(name=leaf_type_name("decorator"), types=(object,))
    try:

        @leaf_type.register("output")
        def schema_for(**arguments):
            return None

        assert leaf_type.output is schema_for
        assert leaf_type.output(module=object(), address=Address("value")) is None
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


@pytest.mark.parametrize("initial", [None, lambda **arguments: None])
def test_duplicate_component_registration_preserves_the_original(initial):
    leaf_type = LeafType(name=leaf_type_name("duplicatecomponent"), types=(object,))
    try:
        leaf_type.register(Component.write, initial)
        before = leaf_type.components.copy()
        with pytest.raises(ValueError, match="already registered"):
            leaf_type.register(Component.write, lambda **arguments: None)
        assert leaf_type.components == before
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


@pytest.mark.parametrize(
    "component,implementation,error",
    [
        ("unknown", lambda **arguments: None, ValueError),
        (Component.loss, None, TypeError),
        (Component.observe, object(), TypeError),
        (Component.Request, object, TypeError),
        (Component.Encoding, object, TypeError),
        (Component.Embedder, object, TypeError),
        (Component.Decoder, object, TypeError),
    ],
)
def test_invalid_component_registration_does_not_change_registered_components(component, implementation, error):
    leaf_type = LeafType(name=leaf_type_name("invalidcomponent"), types=(object,))
    try:
        leaf_type.register(Component.write, None)
        before = leaf_type.components.copy()
        with pytest.raises(error):
            leaf_type.register(component, implementation)
        assert leaf_type.components == before
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_accepts_explicit_none_write():
    leaf_type = LeafType(name=leaf_type_name("nonehooks"), types=(object,))
    try:
        leaf_type.register(Component.write, None)

        assert leaf_type.write(module=object(), prediction=object(), datatype=None) is None
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_accepts_explicit_none_output():
    leaf_type = LeafType(name=leaf_type_name("noneoutput"), types=(object,))
    try:
        leaf_type.register(Component.output, None)

        assert leaf_type.output(module=object(), address=object()) is None
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_write_accepts_a_return_annotation():
    leaf_type = LeafType(name=leaf_type_name("typedwrite"), types=(object,))

    def write(module: object, prediction: object, datatype: pa.StructType | None) -> None:
        return None

    try:
        assert leaf_type.register(Component.write, write) is write
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


@pytest.mark.parametrize(
    "component",
    [Component.Request, Component.Encoding, Component.Embedder, Component.Decoder, Component.bind, Component.loss],
)
def test_leaf_type_missing_required_component_reports_the_leaf_type_and_role(component):
    leaf_type = LeafType(name=leaf_type_name("missingcomponent"), types=(object,))
    try:
        with pytest.raises(AttributeError, match=f"{leaf_type.name}.*{component}"):
            leaf_type.component(component)
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_declares_callback_factories():
    class FirstCallback(Callback):
        pass

    class SecondCallback(Callback):
        pass

    leaf_type = LeafType(name=leaf_type_name("callbacks"), types=(object,), callbacks=(FirstCallback, SecondCallback))
    try:
        assert leaf_type.callback_factories == (FirstCallback, SecondCallback)
        assert [type(callback) for callback in leaf_type.callbacks] == [FirstCallback, SecondCallback]
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_rejects_invalid_callback_factory_without_registering():
    class InvalidCallback:
        pass

    name = leaf_type_name("badcallbacks")
    with pytest.raises(TypeError, match="must produce a Lightning Callback"):
        LeafType(name=name, types=(object,), callbacks=(InvalidCallback,))

    assert name not in LEAF_TYPES


def test_leaf_type_request_must_implement_leaf_contract():
    class Request(Node):
        type: str = "invalid_request"

    leaf_type = LeafType(name=leaf_type_name("badrequest"), types=(object,))
    try:
        with pytest.raises(TypeError, match="subclass of RequestBase"):
            leaf_type.register(Component.Request, Request)
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_encoding_accepts_flexible_keyword_inputs():
    class ColumnBatch(EncodingBase):
        @classmethod
        def new(cls, *arguments, **options):
            return object()

    leaf_type = LeafType(name=leaf_type_name("flexibleinputs"), types=(object,))
    try:
        assert leaf_type.register(Component.Encoding, ColumnBatch) is ColumnBatch
        assert leaf_type.Encoding is ColumnBatch
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_unknown_attributes_follow_normal_python_lookup():
    leaf_type = LeafType(name=leaf_type_name("badattr"), types=(object,))
    try:
        with pytest.raises(AttributeError, match="not_real"):
            getattr(leaf_type, "not_real")
        assert not hasattr(leaf_type, "not_real")
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_builtin_registers_every_leaf_type_module():
    infrastructure = {"base", "builtin", "output"}
    modules = {
        module.name
        for module in pkgutil.iter_modules(relflow.leaves.__path__)
        if not module.ispkg and module.name not in infrastructure
    }

    assert set(builtin.__all__) == modules
    assert all(getattr(builtin, name).__name__ == f"relflow.leaves.{name}" for name in modules)


def test_leaf_type_prepare_admits_list_records_only_when_declared():
    scalar = LeafType(name=leaf_type_name("scalar"), types=(int,))
    listed = LeafType(name=leaf_type_name("listed"), types=(int,), lists=True)
    values = pa.array([[1, 2], [3]], type=pa.list_(pa.int64()))
    try:
        with pytest.raises(TypeError, match=rf"leaf type '{scalar.name}' at address '/value' expects one scalar value"):
            scalar.prepare(values, address=Address("/value"))
        nested = pa.DictionaryArray.from_arrays(pa.array([0, 1, 0], type=pa.int8()), values)
        with pytest.raises(TypeError, match="expects one scalar value"):
            scalar.prepare(nested, address=Address("/value"))
        assert listed.prepare(values, address=Address("/value")) is values
        with pytest.raises(TypeError, match="LeafType lists must be a bool"):
            LeafType(name=leaf_type_name("invalid"), types=(int,), lists=1)
    finally:
        LEAF_TYPES.pop(scalar.name, None)
        LEAF_TYPES.pop(listed.name, None)


def test_inherited_leaf_types_keep_or_replace_their_parent_list_policy():
    kept = LeafType.inherit(rf.Vector, name=leaf_type_name("vectorlike"))
    replaced = LeafType.inherit(rf.Vector, name=leaf_type_name("scalarvector"), lists=False)
    try:
        assert kept.lists and not replaced.lists
    finally:
        LEAF_TYPES.pop(kept.name, None)
        LEAF_TYPES.pop(replaced.name, None)


LABELS = pa.array([["a", "b"], ["b"]])
FLAGS = pa.array([[1], [0]])


@pytest.mark.parametrize(
    ("field", "values"),
    [
        (rf.Category, LABELS),
        (rf.Group(n_groups=2), LABELS),
        (rf.Enum("a", "b"), LABELS),
        (rf.Ordinal(values=("a", "b")), LABELS),
        (rf.Period("day_of_week"), LABELS),
        (rf.Boolean, FLAGS),
        (rf.Number, FLAGS),
        (rf.Hash, FLAGS),
        (rf.Quantile, FLAGS),
        (rf.Ordinal, FLAGS),
    ],
)
@pytest.mark.parametrize("strata", [Strata.train, Strata.predict])
def test_scalar_builtins_reject_list_valued_columns_by_address(field, values, strata):
    model = rf.Model(d_model=8, n_heads=2, x=field, y=rf.Number)

    with pytest.raises(TypeError, match=r"at address '/x' expects one scalar value per record, got list type"):
        model.encode(pa.table({"x": values, "y": [1.0, 2.0]}), strata=strata)
