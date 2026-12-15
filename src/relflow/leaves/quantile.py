"""Continuous scalars represented by their online training percentiles."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import InitVar, dataclass
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, Unpack, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pydantic
import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from tensordict import TensorDict, tensorclass

from relflow.data.ragged import RaggedField
from relflow.distributed import all_gather_object, broadcast_object, is_distributed
from relflow.leaves.base import (
    LEAF_TYPES,
    Context,
    DecoderBase,
    EmbedderBase,
    EncodingBase,
    LeafType,
    RequestBase,
    TensorInput,
    masks,
    resolve,
)
from relflow.leaves.number import precise
from relflow.leaves.output import array, struct
from relflow.leaves.shared import interprocess
from relflow.leaves.shared.counter import Counter, CounterUpdateCallback, tally
from relflow.leaves.shared.digest import Digest
from relflow.leaves.shared.hurdle import Numbers, check, recheck, require, screen, warn
from relflow.leaves.shared.reconstruction import Errors, Metrics, Scores, errors
from relflow.schema.enums import Component, Metric, State, Strata, TensorKey
from relflow.schema.packages import Parcel, Prediction
from relflow.schema.tree import Address, FieldOptions

if TYPE_CHECKING:
    from relflow.data.modules.base import InterprocessEncodingContext
    from relflow.data.ragged import Sources
    from relflow.leaves.shared.resize import Resize
    from relflow.model.root import Model
    from relflow.schema.experiment import Schema


@dataclass(frozen=True)
class Batch:
    """Pristine Arrow values; workers never commit distribution updates."""

    values: pa.Array | pa.ChunkedArray


class Snapshot:
    """Publish one complete serialized snapshot atomically, including its mass."""

    def __init__(self, compression: int):
        self.master: Any = [Digest(compression).serialize()]
        self.manager: Any = None
        self.cached: bytes | None = None
        self.digest: Digest | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {"master": self.master, "manager": None, "cached": None, "digest": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def snapshot(self) -> Digest:
        payload = self.master[0]
        if self.digest is None or payload != self.cached:
            self.digest = Digest.deserialize(payload)
            self.cached = payload
        return self.digest

    def publish(self, payload: bytes) -> None:
        self.master[0] = payload
        self.cached = None
        self.digest = None

    def batch(self, values: pa.Array | pa.ChunkedArray) -> tuple[object, object]:
        return self.snapshot(), Batch(values)

    def share(self) -> None:
        if self.manager is None:
            payload = self.master[0]
            self.manager = interprocess.acquire()
            self.master = self.manager.list([payload])

    def freeze(self) -> None:
        if self.manager is not None:
            self.master = [self.master[0]]
            self.manager = None
            interprocess.release()


class Distribution(torch.nn.Module):
    def __init__(self, compression: int):
        super().__init__()
        self.compression = compression
        self.state = Snapshot(compression)

    def get_extra_state(self) -> bytes:
        return self.state.master[0]

    def set_extra_state(self, state: bytes) -> None:
        if not isinstance(state, bytes):
            raise TypeError("Quantile distribution checkpoint must contain serialized digest bytes")
        digest = Digest.deserialize(state)
        if digest.compression != self.compression:
            resized = Digest(self.compression)
            resized.merge(digest)
            state = resized.serialize()
        self.state.publish(state)


class Synchronize(Callback):
    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if is_distributed():
            for _, resource in sorted(pl_module.named_modules()):
                if isinstance(resource, Distribution):
                    resource.set_extra_state(broadcast_object(resource.get_extra_state(), src=0))

    def teardown(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        for resource in pl_module.modules():
            if isinstance(resource, Distribution):
                resource.state.freeze()

    def on_exception(self, trainer: Trainer, pl_module: LightningModule, exception: BaseException) -> None:
        # Lightning skips callback teardown when a loop raises.
        self.teardown(trainer, pl_module, stage="exception")


quantile: LeafType = LeafType(
    name="quantile",
    types=(int | float,),
    callbacks=(CounterUpdateCallback, Metrics, Synchronize),
)


@quantile.register(Component.Request)
class Request(RequestBase):
    """A scalar normalized to its estimated training percentile.

    The digest learns pristine consumed training values, including hidden targets.
    Evaluation freezes the distribution. Predictions use its inverse transform
    and remain in source units; values outside learned support clip to its tails.
    """

    type: Literal["quantile"] = "quantile"
    compression: Annotated[int, pydantic.Field(ge=10)] = 100
    n_bands: Annotated[int, pydantic.Field(gt=0)] = 8
    objective: Literal["mae", "mse", "huber"] = "mae"
    hurdle: Annotated[
        Numbers | None,
        pydantic.Field(
            description=(
                "Sentinel value, or tuple of values, read as null before the digest and states: a matching "
                "record stays present with a null value. Requires nullable=True. None disables it."
            ),
        ),
    ] = None

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            compression: int = 100,
            n_bands: int = 8,
            objective: Literal["mae", "mse", "huber"] = "mae",
            hurdle: float | tuple[float, ...] | None = None,
            type: Literal["quantile"] = "quantile",
            **options: Unpack[FieldOptions],
        ) -> None: ...

    @pydantic.field_validator("hurdle", mode="before")
    @classmethod
    def check_hurdle(cls, value: object) -> object:
        return check(value, leaf="Quantile", labels=False)

    @pydantic.model_validator(mode="after")
    def check_sentinels(self) -> Self:
        """Reject a hurdle on a field that forbids nulls, then report a named field's sentinels.

        A field carries its name when it binds into a model, loads, or is
        updated with ``validate=True``; an unbound definition stays silent.
        """
        require("Quantile", self.hurdle, self.nullable)
        if self.name is not None and self.hurdle is not None:
            warn(LEAF_TYPES[self.type].name, self.name, self.hurdle)
        return self

    def post_bind_validate(self) -> None:
        super().post_bind_validate()
        # Mutations with validate=False skip pydantic validators; every schema change runs this hook.
        recheck(self.hurdle, leaf="Quantile", labels=False)
        require("Quantile", self.hurdle, self.nullable)

    @classmethod
    def normalization(
        cls, source: Model | InterprocessEncodingContext, address: Address | str, /
    ) -> dict[str, int | float | None]:
        """Inspect a fitted distribution through a model or its encoding context."""
        from relflow.model.root import Model

        address = Address(str(address))
        if isinstance(source, Model):
            if address not in source.nodes:
                raise KeyError(f"no field at address {str(address)!r}")
            embedder = getattr(source.nodes[address], "embedder", None)
            if not isinstance(embedder, Embedder):
                raise TypeError(f"address '{address}' is not a Quantile field")
            state = embedder.distribution.state
        elif isinstance(source, Mapping):
            if address not in source:
                raise KeyError(f"no encoding context at address {str(address)!r}")
            state = source[address]
            if not isinstance(state, Snapshot):
                raise TypeError(f"encoding context at '{address}' is not a Quantile distribution")
        else:
            raise TypeError("Quantile.normalization source must be a Model or encoding context")
        digest = state.snapshot()
        values = digest.quantile(pa.array([0.0, 0.5, 1.0])).to_pylist()
        return dict(
            count=digest.count, compression=digest.compression, minimum=values[0], median=values[1], maximum=values[2]
        )


def numeric(values: pa.Array | pa.ChunkedArray, address: Address) -> pa.Array:
    """Preserve float64 distinctions and reject unordered scalars; the digest ignores nonfinite values."""
    if not (pa.types.is_integer(values.type) or pa.types.is_floating(values.type) or pa.types.is_null(values.type)):
        raise ValueError(f"Quantile field at '{address}' expects scalar numbers, got {values.type}")
    converted = pc.cast(values, pa.float64(), safe=True)
    return converted.combine_chunks() if isinstance(converted, pa.ChunkedArray) else converted


def encode(field: RaggedField, *, address: Address) -> tuple[torch.Tensor, torch.Tensor]:
    """Source float64 bits and state tokens of one field.

    A NaN or infinite value has no percentile: its position takes the ``other``
    state and zero bits, so it is neither ranked nor regressed against. Integer
    bits retain source precision on devices without float64 arithmetic.
    """
    data = field.place(numeric(field.values, address).to_numpy(zero_copy_only=False), fill=0.0)
    state = field.dense.copy()
    state[~np.isfinite(data) & (state == State.valued.value)] = State.other.value
    np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.from_numpy(data).view(torch.int64), torch.from_numpy(state)


def values(raw: torch.Tensor) -> pa.Array:
    """Restore source doubles on the host from device-portable integer bits."""
    return array(raw.detach().cpu().contiguous().view(torch.float64), pa.float64())


def percentiles(digest: Digest, raw: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    encoded = digest.cdf(values(raw)).to_numpy(zero_copy_only=False).copy()
    ranks = torch.from_numpy(encoded).reshape(raw.shape).to(device=raw.device, dtype=torch.float32)
    return torch.where(state.eq(State.valued), ranks, 0.5)


@quantile.register(Component.observe)
def observe(
    field: RaggedField, *, address: Address, schema: Schema, state: object | None, learn: bool
) -> TensorDict | None:
    if not learn:
        return None
    _, states = encode(field, address=address)
    return TensorDict({TensorKey.state: tally(states, len(State))}, batch_size=[])


@quantile.register(Component.Encoding)
@tensorclass
class Encoding(EncodingBase[torch.Tensor]):
    content: torch.Tensor
    raw: torch.Tensor
    state: torch.Tensor
    present: torch.Tensor
    trainable: torch.Tensor
    inferred: torch.Tensor
    targets: TensorDict

    if TYPE_CHECKING:
        batch_size: InitVar[int | torch.Size | list[int] | tuple[int, ...] | None] = None
        device: InitVar[torch.device | str | int | None] = None
        names: InitVar[list[str | None] | None] = None

    @classmethod
    def new(
        cls,
        sources: Sources,
        *,
        schema: Schema,
        context: Context,
    ) -> tuple[Self, TensorDict | None, tuple[object, ...]]:
        address = sources.address
        request = cast(Request, schema.requests[address])
        # Sentinels become nulls before pristine() assigns states, so the digest binding, inputs and targets omit them.
        sources = screen(sources, request.hurdle, leaf_type=LEAF_TYPES[request.type])
        projection, context, observation, binding = resolve(sources, schema=schema, context=context)
        input, target = projection.split()
        present, trainable, inferred = masks(projection)
        digest = context.state if isinstance(context.state, Digest) else Digest(request.compression)

        content, state = encode(input, address=address)
        targets = TensorDict({}, batch_size=input.shape)
        if sources.needs_targets(schema):
            target_raw, target_state = encode(target, address=address)
            targets = TensorDict(
                {
                    TensorKey.state: target_state,
                    TensorKey.content: percentiles(digest, target_raw, target_state),
                    "raw": target_raw,
                },
                batch_size=input.shape,
            )
        result = cls(
            content=percentiles(digest, content, state),
            raw=content,
            state=state,
            present=present,
            trainable=trainable,
            inferred=inferred,
            targets=targets,
            batch_size=input.batch_size,
        )
        return result, observation, binding


@quantile.register(Component.bind)
def bind(
    module: Model,
    field: EncodingBase,
    observation: TensorDict | None,
    binding: object,
    *,
    address: Address,
    strata: Strata,
    resize: Resize,
) -> None:
    """Resolve prefetched raw values against one synchronized batch snapshot."""
    if not isinstance(binding, Batch) or not isinstance(field, Encoding):
        raise TypeError(f"Quantile field at '{address}' requires its raw Arrow batch binding")
    embedder = cast(Embedder, module.nodes[address].embedder)
    resource = embedder.distribution
    digest = resource.state.snapshot()
    values = numeric(binding.values, address)
    if strata == Strata.train:
        delta = Digest(resource.compression)
        delta.update(values)
        digest = Digest.deserialize(digest.serialize())
        for payload in all_gather_object(delta.serialize()):
            digest.merge(Digest.deserialize(payload))
        resize.publish(partial(resource.state.publish, digest.serialize()))
    field.content = percentiles(digest, field.raw, field.state)
    if TensorKey.content in field.targets:
        field.targets[TensorKey.content] = percentiles(
            digest, cast(torch.Tensor, field.targets["raw"]), cast(torch.Tensor, field.targets[TensorKey.state])
        )


@quantile.register(Component.Embedder)
class Embedder(EmbedderBase):
    def __init__(self, schema: Schema, address: Address):
        super().__init__(schema, address)
        request = cast(Request, schema.requests[address])
        self.distribution = Distribution(request.compression)
        self.counter = Counter(address, len(State))
        self.embeddings = torch.nn.Embedding(len(State), schema.d_model)
        self.linear = torch.nn.Linear(2 * request.n_bands + 1, schema.d_model)
        self.register_buffer("frequencies", torch.arange(1, request.n_bands + 1).float() * math.pi)
        self.frequencies: torch.Tensor

    @property
    def context(self) -> Snapshot:
        return self.distribution.state

    def forward(self, inputs: TensorInput) -> Parcel:
        state = inputs.state.reshape(-1)
        ranks = cast(torch.Tensor, inputs.content).reshape(-1, 1)
        weighted = ranks * self.frequencies
        features = torch.cat((ranks, weighted.sin(), weighted.cos()), dim=-1)
        payload = self.embeddings(state) + torch.nn.functional.gelu(self.linear(features), approximate="tanh")
        lane = torch.where(state.eq(State.valued), ranks[:, 0], payload[:, -1])
        payload = torch.cat((payload[:, :-1], (lane + payload[:, -1] * 0.0).unsqueeze(-1)), dim=-1)
        return Parcel(
            payload=payload,
            present=torch.ones(len(state), dtype=torch.bool, device=state.device),
            origin=self.address,
            destination=self.destination,
            batch_size=len(state),
        )


@quantile.register(Component.learn)
def learn(module: Model, observation: TensorDict, *, address: Address, strata: Strata) -> None:
    if strata != Strata.train:
        raise ValueError(f"Quantile learner at '{address}' requires train strata, got {strata}")
    cast(Embedder, module.nodes[address].embedder).counter.learn(cast(torch.Tensor, observation[TensorKey.state]))


@quantile.register(Component.Decoder)
class Decoder(DecoderBase):
    coordinatewise = True

    def __init__(self, schema: Schema, address: Address):
        super().__init__(schema, address)
        self.classification = torch.nn.Linear(schema.d_model, len(State))
        self.regression = torch.nn.Linear(schema.d_model, 1)
        self.distribution = Snapshot(cast(Request, schema.requests[address]).compression)
        self.metrics = Scores(address, Errors)

    def attach(self, context: object | None) -> None:
        if not isinstance(context, Snapshot):
            raise TypeError(f"Quantile decoder at '{self.address}' requires its distribution context")
        self.distribution = context

    def decode(self, pooled: torch.Tensor) -> TensorDict:
        with precise(pooled.device):
            # A percentile is a source-unit coordinate; bf16 would quantize it to 1/256.
            ranks = self.regression(pooled.float()).sigmoid()
        raw = self.distribution.snapshot().quantile(array(ranks, pa.float64())).to_numpy(zero_copy_only=False).copy()
        # Source units are output metadata; retain their float64 precision on CPU.
        content = torch.from_numpy(raw).reshape(ranks.shape)
        return TensorDict(
            {TensorKey.state: self.classification(pooled), TensorKey.content: content, "percentile": ranks}
        )


@quantile.register(Component.loss)
def loss(module: Model, prediction: Prediction, batch: EncodingBase, strata: Strata) -> torch.Tensor:
    address = prediction.address
    request = cast(Request, module.schema.requests[address])
    embedder = cast(Embedder, module.nodes[address].embedder)
    decoder = cast(Decoder, module.nodes[address].decoder)
    logits = cast(torch.Tensor, prediction.payload[TensorKey.state]).reshape(-1, len(State))
    ranks = cast(torch.Tensor, prediction.payload["percentile"]).reshape(-1)
    selected = batch.trainable.reshape(-1)
    states = cast(torch.Tensor, batch.targets[TensorKey.state]).reshape(-1)
    result = logits.sum() * 0.0 + ranks.sum() * 0.0
    if selected.any():
        result = result + module.track(
            (address, strata, Metric.loss, TensorKey.state),
            torch.nn.functional.cross_entropy(logits, states, weight=embedder.counter.weight, reduction="none")
            .masked_select(selected)
            .mean(),
        )
    valued = selected & states.eq(State.valued)
    if valued.any():
        target = cast(torch.Tensor, batch.targets[TensorKey.content]).reshape(-1)
        match request.objective:
            case "mae":
                residual = (ranks - target).abs()
            case "mse":
                residual = (ranks - target).square()
            case "huber":
                residual = torch.nn.functional.huber_loss(ranks, target, reduction="none")
        result = result + module.track((address, strata, Metric.loss, TensorKey.content), residual[valued].mean())

    # Error metrics report source units on finite targets whose inverse is defined.
    raw = cast(torch.Tensor, prediction.payload[TensorKey.content]).detach().cpu().reshape(-1)
    raw_target = cast(torch.Tensor, batch.targets["raw"]).detach().cpu().contiguous().view(torch.float64).reshape(-1)
    valid = valued.cpu() & torch.isfinite(raw)
    predicted = raw.masked_select(valid).to(ranks)
    observed = raw_target.masked_select(valid).to(ranks)
    decoder.metrics.record(module, strata, *errors(predicted, observed))
    return result


@quantile.register(Component.output)
def output(module: Model, address: Address) -> pa.StructType:
    return pa.struct([pa.field(TensorKey.content.name, pa.float64(), nullable=True)])


@quantile.register(Component.write)
def write(module: Model, prediction: Prediction, datatype: pa.StructType) -> pa.StructArray:
    content = array(cast(torch.Tensor, prediction.payload[TensorKey.content]), pa.float64())
    content = pc.if_else(pc.is_nan(content), pa.scalar(None, type=pa.float64()), content)
    return struct({TensorKey.content.name: content}, datatype)


__all__ = [
    "Batch",
    "Snapshot",
    "Distribution",
    "Synchronize",
    "Request",
    "Encoding",
    "Embedder",
    "Decoder",
    "quantile",
    "encode",
    "observe",
    "bind",
    "learn",
    "loss",
    "output",
    "write",
]
