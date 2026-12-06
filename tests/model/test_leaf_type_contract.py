import uuid
from collections.abc import Mapping
from typing import Literal

import numpy as np
import pyarrow as pa
import pytest
import torch
from tensordict import TensorDict, tensorclass

import relflow as rf
from relflow.data.ragged import RaggedField
from relflow.leaves.base import (
    LEAF_TYPES,
    DecoderBase,
    EmbedderBase,
    EncodingBase,
    LeafType,
    RequestBase,
    TensorInput,
    masks,
    resolve,
)
from relflow.schema.enums import Strata, TensorKey
from relflow.schema.packages import Parcel, Prediction
from relflow.schema.tree import Address


def build_leaf_type(
    *,
    decoder: bool = True,
    loss: bool = True,
    explode: bool = False,
    empty: bool = False,
    state: object | None = None,
    contexts: list[rf.Context] | None = None,
    requires: Mapping[str, str] | None = None,
    embedders: list[Address] | None = None,
):
    """Register one late-bound leaf type with nested, trailing-axis tensor content."""

    name = f"extension_{uuid.uuid4().hex}"
    leaf_type = LeafType(name=name, types=(str, bytes), requires=requires)

    @leaf_type.register(rf.Component.Request)
    class Options(RequestBase):
        type: Literal[name] = name
        family: Literal["text", "bytes"] = "text"
        ignore: list[str] | None = None

    @leaf_type.register(rf.Component.Encoding)
    @tensorclass
    class Encoding(EncodingBase):
        content: TensorDict
        state: torch.Tensor
        present: torch.Tensor
        trainable: torch.Tensor
        inferred: torch.Tensor
        targets: TensorDict

        @classmethod
        def new(cls, sources, *, schema, context):
            projection, context, observation, binding = resolve(sources, schema=schema, context=context)
            input, target = projection.split()
            present, trainable, inferred = masks(projection)
            if contexts is not None:
                contexts.append(context)

            def encode(field: RaggedField) -> TensorDict:
                lengths = np.asarray([len(value) for value in field.values.to_pylist()], dtype=np.float32)
                matrix = lengths[:, None, None] + np.arange(6, dtype=np.float32).reshape(1, 2, 3)
                cube = lengths[:, None, None, None] + np.arange(8, dtype=np.float32).reshape(1, 2, 2, 2)
                return TensorDict(
                    {
                        "matrix": torch.from_numpy(field.place(matrix, fill=0.0, value_shape=(2, 3))),
                        "nested": TensorDict(
                            {"cube": torch.from_numpy(field.place(cube, fill=0.0, value_shape=(2, 2, 2)))},
                            batch_size=field.shape,
                        ),
                    },
                    batch_size=field.shape,
                )

            result = cls(
                content=encode(input),
                state=torch.from_numpy(input.dense),
                present=present,
                trainable=trainable,
                inferred=inferred,
                targets=TensorDict(
                    {
                        TensorKey.state: torch.from_numpy(target.dense),
                        TensorKey.content: encode(target),
                    },
                    batch_size=target.shape,
                ),
                batch_size=input.batch_size,
            )
            return result, observation, binding

    @leaf_type.register(rf.Component.Embedder)
    class Embedder(EmbedderBase):
        def __init__(self, schema: rf.Schema, address: Address):
            if embedders is not None:
                embedders.append(address)
            super().__init__(schema=schema, address=address)
            self.projection = torch.nn.Linear(14, schema.d_model, bias=False)
            if empty:
                self.empty = torch.nn.Parameter(torch.empty(0))

        @property
        def context(self) -> object | None:
            return state

        def forward(self, batch: TensorInput) -> Parcel:
            values = torch.cat(
                [
                    batch.content["matrix"].reshape(batch.batch_size[0], -1),
                    batch.content["nested", "cube"].reshape(batch.batch_size[0], -1),
                ],
                dim=-1,
            )
            payload = self.projection(values)
            return Parcel(
                payload=payload,
                present=torch.ones(len(payload), dtype=torch.bool, device=payload.device),
                origin=self.address,
                destination=self.destination,
                batch_size=len(payload),
            )

    if decoder:

        @leaf_type.register(rf.Component.Decoder)
        class Decoder(DecoderBase):
            def __init__(self, schema: rf.Schema, address: Address):
                if explode:
                    raise RuntimeError("decoder exploded")
                super().__init__(schema=schema, address=address)
                self.state = torch.nn.Linear(schema.d_model, 5)

            def attach(self, context: object | None) -> None:
                self.resource = context

            def decode(self, pooled: torch.Tensor) -> TensorDict:
                return TensorDict(
                    {TensorKey.state: self.state(pooled)},
                    batch_size=pooled.shape[:-1],
                )

    if loss:

        @leaf_type.register(rf.Component.loss)
        def objective(module: object, prediction: Prediction, batch: object, strata: Strata) -> torch.Tensor:
            return prediction.payload[TensorKey.state].sum() * 0.0

    return leaf_type, Options


def test_model_reports_missing_leaf_type_packages_before_building_runtime_nodes():
    module = f"missing_{uuid.uuid4().hex}"
    embedders: list[Address] = []
    leaf_type, Request = build_leaf_type(
        requires={module: "example-extension[fast]"},
        embedders=embedders,
    )
    try:
        with pytest.raises(ModuleNotFoundError) as raised:
            rf.Model(value=Request(), d_model=8, n_heads=2)

        message = str(raised.value)
        assert raised.value.name == module
        assert "/value" in message
        assert leaf_type.name in message
        assert "uv add 'example-extension[fast]'" in message
        assert embedders == []
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_third_party_leaf_type_receives_one_explicit_context_contract():
    marker = object()
    contexts: list[rf.Context] = []
    leaf_type, Request = build_leaf_type(decoder=False, loss=False, state=marker, contexts=contexts)
    try:
        model = rf.Model(value=Request(), d_model=8, n_heads=2)

        model.encode(pa.table({"value": ["abc"]}))

        assert model.interprocess_encoding_context == {Address("/value"): marker}
        assert len(contexts) == 2  # mocked graph input, then the real batch
        assert contexts[-1] == rf.Context(state=marker, salt=0)
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_type_ignore_option_is_independent_of_branch_mask_exemptions():
    leaf_type, Request = build_leaf_type()
    try:
        model = rf.Model(preset="small", d_model=8, value=Request(hide="hide", ignore=["unused"]))
        model.update(rf.where("name") == "value", ignore=["another"])
        field = model.encode(pa.table({"value": ["one", "two"], "hide": [True, False]}), strata="train")["/value"]
        assert field.state.flatten().tolist() == [rf.State.masked, rf.State.valued]
        assert model.schema.requests["/value"].ignore == ["another"]
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_encoding_rejects_an_invalid_binding(monkeypatch):
    leaf_type, Request = build_leaf_type(decoder=False, loss=False)
    try:
        model = rf.Model(value=Request(), d_model=8, n_heads=2)
        new = leaf_type.Encoding.new

        def invalid(cls, sources, *, schema, context):
            field, observation, _ = new(sources, schema=schema, context=context)
            return field, observation, None

        monkeypatch.setattr(leaf_type.Encoding, "new", classmethod(invalid))
        with pytest.raises(TypeError, match=r"encoding at '/value' must return zero or one binding"):
            model.encode(pa.table({"value": ["abc"]}))
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


@pytest.mark.parametrize("options", [{"predict": True}, {"embed": True}])
def test_third_party_decoder_attaches_the_live_embedder_context(options):
    marker = object()
    leaf_type, Request = build_leaf_type(state=marker)
    try:
        model = rf.Model(value=Request(**options), d_model=8, n_heads=2)
        node = model.nodes[Address("value")]

        assert node.decoder.resource is marker
        assert node.decoder.resource is node.embedder.context
        assert node.decoder.resource is model.interprocess_encoding_context[Address("value")]

        model.extend(extra=rf.Number)
        rebuilt = model.nodes[Address("value")]

        assert rebuilt.decoder is not node.decoder
        assert rebuilt.decoder.resource is rebuilt.embedder.context is marker
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


@pytest.mark.parametrize("branch", [False, True])
def test_reconstruction_validates_custom_leaf_and_branch_capabilities(branch):
    leaf_type, Request = build_leaf_type(decoder=False, loss=False)
    try:
        field = Request()
        fields = (
            {"items": rf.Branch(value=field, length=2, task=rf.reconstruct())}
            if branch
            else {"value": field.model_copy(update={"predict": True})}
        )

        with pytest.raises(ValueError, match=rf"leaf type '{leaf_type.name}'.*Decoder, loss"):
            rf.Model(d_model=8, n_heads=2, **fields)
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_reconstruction_requires_decoder_and_loss_as_one_capability():
    leaf_type, Request = build_leaf_type(decoder=True, loss=False)
    try:
        with pytest.raises(ValueError, match=rf"leaf type '{leaf_type.name}'.*required component\(s\): loss"):
            rf.Model(value=Request(predict=True), d_model=8, n_heads=2)
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_leaf_embedding_requires_a_decoder_but_branch_embedding_does_not():
    leaf_type, Request = build_leaf_type(decoder=False, loss=False)
    try:
        with pytest.raises(ValueError, match=rf"embedded leaf '/value'.*leaf type '{leaf_type.name}'.*Decoder"):
            rf.Model(value=Request(embed=True), d_model=8, n_heads=2)

        model = rf.Model(value=Request(), d_model=8, n_heads=2, embed=True)
        assert "/" in model.schema.embed
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_failed_capability_mutation_restores_schema_and_runtime_graph():
    leaf_type, Request = build_leaf_type(decoder=False, loss=False)
    try:
        model = rf.Model(value=Request(), d_model=8, n_heads=2)
        nodes = model.nodes

        with pytest.raises(ValueError, match=rf"leaf type '{leaf_type.name}'.*Decoder, loss"):
            model.update(rf.where("name") == "value", predict=True)

        assert model.schema.requests["/value"].predict is False
        assert model.schema.objectives == []
        assert model.nodes is nodes
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_failed_runtime_rebuild_restores_schema_and_runtime_graph():
    leaf_type, Request = build_leaf_type(explode=True)
    try:
        model = rf.Model(value=Request(), d_model=8, n_heads=2)
        nodes = model.nodes

        with pytest.raises(RuntimeError, match="decoder exploded"):
            model.update(rf.where("name") == "value", predict=True)

        assert model.schema.requests["/value"].predict is False
        assert model.schema.objectives == []
        assert model.nodes is nodes
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_late_leaf_type_schema_round_trip_uses_the_live_registry():
    leaf_type, Request = build_leaf_type(decoder=False, loss=False)
    try:
        schema = rf.Schema.from_tree(items=rf.Branch(value=Request(family="bytes"), length=2), d_model=8, n_heads=2)

        restored = rf.Schema.model_validate(schema.model_dump(mode="python", round_trip=True))
        restored_json = rf.Schema.model_validate_json(schema.model_dump_json())

        assert isinstance(restored.requests["/items/value"], Request)
        assert restored.requests["/items/value"].family == "bytes"
        assert isinstance(restored_json.requests["/items/value"], Request)
        assert restored_json.requests["/items/value"].family == "bytes"
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_custom_tensordict_trailing_axes_gather_embed_and_scatter():
    leaf_type, Request = build_leaf_type(decoder=False, loss=False)
    try:
        model = rf.Model(
            value=Request(query="record.value"),
            d_model=8,
            n_heads=2,
            embed=True,
        )
        inputs = model.encode(
            pa.table({"record": [{"value": "a"}, None, {"value": "ccc"}]}),
            strata=Strata.train,
        )
        seen = []
        embedder = model.nodes["/value"].embedder
        handle = embedder.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
        try:
            predictions = model(inputs, strata=Strata.train)
        finally:
            handle.remove()

        assert seen[0].content["matrix"].shape == (2, 2, 3)
        assert seen[0].content["nested", "cube"].shape == (2, 2, 2, 2)
        root = next(prediction for prediction in predictions if prediction.address == "/")
        assert root.payload[TensorKey.embedding].shape == (3, 8)
        assert torch.equal(root.payload[TensorKey.embedding][1], torch.zeros(8))
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_compact_leaf_type_presence_is_scattered_without_routing_its_payload(monkeypatch):
    leaf_type, Request = build_leaf_type(decoder=False, loss=False)
    try:
        model = rf.Model(value=Request(), d_model=8, n_heads=2)
        field = model.encode(pa.table({"value": ["a", "bb"]}), strata=Strata.train)["/value"]
        embedder = model.nodes["/value"].embedder
        original = embedder.forward

        def omit(inputs):
            compact = original(inputs)
            return Parcel(
                payload=torch.ones_like(compact.payload),
                present=torch.tensor([True, False]),
                origin=compact.origin,
                destination=compact.destination,
                batch_size=compact.batch_size,
            )

        monkeypatch.setattr(embedder, "forward", omit)

        parcel = embedder.embed(field)

        assert parcel.present.tolist() == [[True], [False]]
        assert torch.equal(parcel.payload[1], torch.zeros(1, 8))
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_source_less_multifamily_leaf_type_without_public_outputs_rejects_prediction():
    leaf_type, Request = build_leaf_type()
    try:
        model = rf.Model(label=Request(predict=True, family="bytes"), d_model=8, n_heads=2)

        with pytest.raises(ValueError, match="model has no public prediction outputs"):
            model.predict(pa.table({"unused": [None, None]}))
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)


def test_all_skipped_custom_embedder_accepts_zero_sized_parameters():
    leaf_type, Request = build_leaf_type(decoder=False, loss=False, empty=True)
    try:
        model = rf.Model(
            value=Request(query="record.value"),
            d_model=8,
            n_heads=2,
        )
        field = model.encode(
            pa.table({"record": pa.array([None], type=pa.struct([("value", pa.string())]))}), strata=Strata.train
        )["/value"]
        embedder = model.nodes["/value"].embedder

        parcel = embedder.embed(field)
        parcel.payload.sum().backward()

        assert embedder.empty.grad is not None
        assert embedder.empty.grad.numel() == 0
    finally:
        LEAF_TYPES.pop(leaf_type.name, None)
