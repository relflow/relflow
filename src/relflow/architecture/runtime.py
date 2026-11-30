"""Encode observations, execute the model graph, and evaluate loop objectives."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal, TypeAlias, TypedDict, cast, overload

import polars as pl
import pyarrow as pa
import torch
from tensordict import TensorDict

from relflow.architecture import output
from relflow.architecture.binding import bind
from relflow.architecture.contracts import sanitize
from relflow.architecture.encoder import BranchEncoder, locate, sequence
from relflow.architecture.grain import readouts
from relflow.architecture.node import NodeModule
from relflow.architecture.objectives import Objective, objectives
from relflow.architecture.output import OutputPlan
from relflow.architecture.views import draws
from relflow.data.arrow import Encoded, Retain, mappings
from relflow.data.datasets.base import EncodedInput
from relflow.data.iterables import encode as encode_batch
from relflow.data.processors import (
    Postprocessor,
    PostprocessorInput,
    Preprocessor,
    PreprocessorInput,
    arrow,
    polars,
)
from relflow.distributed import all_reduce_max
from relflow.logging import logger
from relflow.structs.enums import Component, Metric, Strata, TensorKey
from relflow.structs.packages import Parcel, Prediction
from relflow.structs.tree import Address
from relflow.tensorfields.base import (
    TENSORFIELDS,
    DecoderBase,
    EmbedderBase,
    TensorFieldBase,
)

if TYPE_CHECKING:
    from relflow.architecture.root import Model
    from relflow.structs.structure import Branch

__all__ = ["ExecutionPlan", "Output", "PredictionInput", "encode", "forward", "predict", "step", "transfer"]

PredictionInput: TypeAlias = pl.DataFrame | pa.Table | pa.RecordBatch | Sequence[Mapping[str, object]]


class Output(TypedDict):
    """Scalar objective returned by a nonprediction step that was not skipped."""

    loss: torch.Tensor


@dataclass(frozen=True, slots=True)
class DecoderRoute:
    """Schema-owned inputs and output roles for one leaf decoder."""

    address: Address
    heritage: tuple[Address, ...]
    readout: Address | None
    embed: bool
    decode: bool


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Immutable graph routing retained until the model resets its contracts."""

    requests: tuple[Address, ...]
    depthwise: tuple[tuple[Address, ...], ...]
    embeds: frozenset[Address]
    objectives: tuple[Objective, ...]
    decoders: tuple[DecoderRoute, ...]
    sequenced: frozenset[Address]


def row_branch(*, module: Model, address: Address) -> Address | None:
    """Return the parent branch of a leaf when its decoder reads that branch row tokens."""
    parent = cast("Branch", module.schema.requests[address].parent)
    return parent.address if readouts[type(parent.grain)] is not None else None


def execution(module: Model) -> ExecutionPlan:
    """Resolve schema predicates and decoder routes once per model generation."""

    if module.execution_plan is not None:
        return module.execution_plan

    requests = tuple(module.schema.active_requests)
    embeds = frozenset(module.schema.embed)
    entries = objectives(module=module)
    decodes = frozenset(module.schema.decodes)
    selected = {entry.address for entry in entries} | decodes | embeds
    decoders = tuple(
        DecoderRoute(
            address=address,
            heritage=()
            if row_branch(module=module, address=address)
            else tuple(module.schema.requests[address].heritage),
            readout=row_branch(module=module, address=address),
            embed=address in embeds,
            decode=address in decodes,
        )
        for address in requests
        if address in selected
    )
    module.execution_plan = ExecutionPlan(
        requests=requests,
        depthwise=tuple(tuple(depth) for depth in reversed(module.schema.depthwise)),
        embeds=embeds,
        objectives=entries,
        decoders=decoders,
        # Only ancestors of a decoded leaf need their encoded sequence beside the summary.
        sequenced=frozenset(item for route in decoders for item in route.heritage).union(
            route.readout for route in decoders if route.readout is not None
        ),
    )
    return module.execution_plan


def participation(
    module: Model,
    inputs: EncodedInput,
    strata: Strata,
) -> tuple[set[Address], set[Address]]:
    """Resolve local objectives and those selected on any distributed rank."""

    entries = execution(module).objectives
    if strata == Strata.predict or not entries:
        return set(), set()

    local = torch.stack([entry.select(inputs, strata) for entry in entries]).to(dtype=torch.uint8)
    selected = torch.stack((local, all_reduce_max(local.clone()))).tolist()
    return (
        {entry.address for entry, active in zip(entries, selected[0], strict=True) if active},
        {entry.address for entry, active in zip(entries, selected[1], strict=True) if active},
    )


def contrast_only(*, module: Model) -> bool:
    """Tell whether the model has objectives and every one is a train-only contrast task."""
    entries = execution(module).objectives
    return bool(entries) and all(entry.address in module.schema.branches for entry in entries)


def check_monitors(*, module: Model) -> None:
    """Reject a fit that watches the validation loss when only contrast objectives train.

    A contrast objective is scored on the train stratum alone, so ``loss/validate`` is never logged and a
    callback monitoring it would fail or never act.

    Args:
        module: Model about to fit.

    Raises:
        ValueError: A callback monitors ``loss/validate`` although every objective is a contrast task.
    """
    if not contrast_only(module=module):
        return
    watching = [
        type(callback).__name__
        for callback in getattr(module.trainer, "callbacks", ())
        if getattr(callback, "monitor", None) == f"{Metric.loss}/{Strata.validate}"
    ]
    if watching:
        message = (
            f"{', '.join(watching)} monitor(s) loss/validate, but a model trained only by rf.contrast(...) logs no "
            "validation loss; pass early_stopping=False and rollback=False, or a monitor such as loss/train_epoch"
        )
        raise ValueError(message)


def rows(module: Model, inputs: EncodedInput) -> int:
    """Count the observations in one forward batch."""

    if inputs.batch_dims:
        return int(inputs.batch_size[0])
    address = next(iter(module.schema.active_requests), None)
    return 0 if address is None else int(cast(TensorFieldBase, inputs[address]).state.shape[0])


def ingress(source: PredictionInput) -> pa.Table | pa.RecordBatch:
    """Adapt Polars or Python prediction observations to Arrow exactly once."""

    if isinstance(source, (pa.Table, pa.RecordBatch)):
        return source
    if isinstance(source, pl.DataFrame):
        return arrow(source, context="Polars prediction input")
    if isinstance(source, pl.LazyFrame):
        raise TypeError("prediction input must be an eager polars.DataFrame; call collect() on the LazyFrame first")
    if isinstance(source, (str, bytes)) or not isinstance(source, Sequence):
        raise TypeError(
            "prediction input must be a polars.DataFrame, pyarrow Table, pyarrow RecordBatch, "
            f"or a sequence of mappings; got {type(source).__name__}"
        )
    if not source:
        raise ValueError(
            "an empty Python prediction sequence has no Arrow schema; pass a typed Arrow table or Polars DataFrame"
        )
    try:
        return pa.Table.from_pylist(mappings(source, context="Python prediction observations"))
    except (pa.ArrowException, TypeError, ValueError) as error:
        raise TypeError(f"Python prediction observations are not Arrow-compatible: {error}") from error


def observations(
    module: Model,
    batch: pa.Table | pa.RecordBatch,
    *,
    preprocess: PreprocessorInput,
    strata: Strata,
) -> pa.Table:
    """Produce the canonical Arrow observations before encoding or batching."""

    from relflow.data.datasets.arrow import convert, merge, process

    source = convert(batch)
    processors = Preprocessor.normalize(preprocess)
    if not processors:
        return source

    source = merge(
        process(
            (source,),
            preprocessor=processors,
            strata=strata,
            schema=module.schema,
            encoding_context=module.interprocess_encoding_context,
        )
    )
    if source is None:
        raise ValueError("preprocessor pipeline returned no observations")
    return source


def transfer(value: TensorDict, device: torch.device) -> TensorDict:
    """Move encoded tensors to ``device``.

    MPS holds no float64, so tensorfields that keep source values wide
    continue there in float32.
    """
    if device.type == "mps":
        value = cast(
            TensorDict,
            value.apply(lambda tensor: tensor.to(dtype=torch.float32) if tensor.dtype == torch.float64 else tensor),
        )
    return value.to(device)


def forward(
    module: Model,
    inputs: EncodedInput,
    *,
    strata: Strata | str,
    dataloader_idx: int = 0,
    participating: set[Address] | None = None,
    ordinal: int = 0,
) -> list[Prediction]:
    """Validate encoded fields and decode the routes active in this loop phase.

    ``ordinal`` is the batch ordinal that keys the crop draws of contrast tasks on the train stratum.
    """
    strata = Strata.normalize(strata)
    sanitize(module, inputs, strata=strata, dataloader_idx=dataloader_idx)
    participating = participation(module, inputs, strata)[1] if participating is None else participating
    plan = execution(module)
    predict = strata == Strata.predict
    decoders = tuple(
        route for route in plan.decoders if route.embed or (route.decode if predict else route.address in participating)
    )
    trainer = getattr(module, "_trainer", None)
    draw = partial(
        draws,
        seed=int(os.environ.get("PL_GLOBAL_SEED", 0)),
        epoch=0 if trainer is None else trainer.current_epoch,
        ordinal=ordinal,
        device=module.device,
    )
    return compute(
        module, inputs, plan=plan, decoders=decoders, predict=predict, draw=draw if strata == Strata.train else None
    )


def compute(
    module: Model,
    inputs: EncodedInput,
    *,
    plan: ExecutionPlan,
    decoders: tuple[DecoderRoute, ...],
    predict: bool,
    draw: Callable[..., torch.Generator] | None = None,
) -> list[Prediction]:
    """Execute the model graph after host validation and objective selection.

    ``draw`` makes the crop generator of a branch address; it is set exactly on the train stratum.
    """

    processed: dict[Address, list[Parcel]] = defaultdict(list)
    outgoing: dict[Address, Parcel] = {}
    predictions: list[Prediction] = []
    geometry = cast(TensorDict, inputs[Address()]) if Address() in inputs.keys() else None

    for address in plan.requests:
        tensorfield = cast(TensorFieldBase, inputs[address])
        node_module = cast(NodeModule, module.nodes[address])
        embedder: EmbedderBase = node_module.embedder
        embedded = locate(embedder.embed(tensorfield), schema=module.schema, geometry=geometry)
        if embedded.destination is None:
            raise ValueError(f"parcel from '{embedded.origin}' has no destination")
        processed[embedded.destination].append(embedded)
        outgoing[embedded.origin] = embedded

    for depth in plan.depthwise:
        for address in depth:
            if not processed[address]:
                continue

            node_module = cast(NodeModule, module.nodes[address])
            encoder: BranchEncoder = node_module.encoder
            conditioning = {"context": processed[encoder.destination]} if encoder.conditioning is not None else {}
            generator = None if draw is None or encoder.task is None else draw(address=address)
            encoded: Parcel = encoder(
                processed[address],
                geometry=geometry,
                sequenced=address in plan.sequenced,
                generator=generator,
                **conditioning,
            )
            if encoded.destination is None:
                raise ValueError(f"parcel from '{encoded.origin}' has no destination")
            processed[encoded.destination].append(encoded)
            outgoing[encoded.origin] = encoded

            if encoded.objective is not None:
                predictions.append(
                    Prediction(
                        address=encoded.origin,
                        payload=TensorDict(
                            {TensorKey.objective: encoded.objective}, batch_size=encoded.objective.shape[0]
                        ),
                        batch_size=encoded.objective.shape[0],
                    )
                )

            if address in plan.embeds:
                positions, spans, slots = (
                    sequence(processed[address], order=encoder.child_order)
                    if output.passthrough(branch=module.schema.branches[address])
                    else (None, None, None)
                )
                predictions.append(
                    Prediction(
                        address=encoded.origin,
                        payload=TensorDict(
                            {TensorKey.embedding: encoded.payload},
                            batch_size=encoded.payload.shape[0],
                        ),
                        geometry=geometry,
                        positions=positions,
                        spans=spans,
                        slots=slots,
                        batch_size=encoded.payload.shape[0],
                    )
                )

    for route in decoders:
        address = route.address
        tensorfield = cast(TensorFieldBase, inputs[address])
        # A reduced ancestor hands the decoders beneath it its summary and its encoded sequence.
        parcels = []
        for item in route.heritage:
            if item in outgoing:
                parcels.append(outgoing[item])
                kept = outgoing[item].sequence
                if kept is not None:
                    parcels.append(kept)

        if route.readout in outgoing:
            row = outgoing[route.readout]
            parcels.append(row if row.sequence is None else row.sequence)

        node_module = cast(NodeModule, module.nodes[address])
        decoder: DecoderBase = node_module.decoder
        contexts = [outgoing[item] for item in decoder.context_addresses if item in outgoing]
        decode = decoder if predict else partial(decoder.objective, selection=tensorfield.trainable)
        prediction = decode(
            parcels,
            contexts=contexts,
            batch_size=tensorfield.state.shape[0],
            device=tensorfield.state.device,
            embed=route.embed,
            target_shape=tuple(tensorfield.state.shape[1:]),
            geometry=geometry,
        )
        prediction.geometry = geometry
        prediction.payload[TensorKey.inferred] = (tensorfield.inferred if predict else tensorfield.trainable).flatten(
            start_dim=1
        )
        predictions.append(prediction)

    return predictions


def objective(
    module: Model,
    inputs: EncodedInput,
    predictions: list[Prediction],
    *,
    strata: Strata,
    local: set[Address],
    participating: set[Address],
    batch_idx: int,
) -> torch.Tensor:
    """Evaluate local reconstruction losses and retain every participating decoder's backward edges."""

    entries = {entry.address: entry for entry in execution(module).objectives}
    losses: dict[Address, torch.Tensor] = {}
    anchors: list[torch.Tensor] = []
    for prediction in predictions:
        if prediction.address not in participating:
            continue
        if strata == Strata.train:
            anchors.extend(
                value.unsqueeze(0)[:0].sum()
                for value in prediction.payload.values(include_nested=True, leaves_only=True)
                if torch.is_tensor(value) and value.requires_grad
            )
        # Extension losses and scalar metrics stay local to ranks with selected
        # targets; decoder anchors retain backward participation on their peers.
        if prediction.address not in local:
            continue
        if set(prediction.payload.keys()) <= {TensorKey.embedding, TensorKey.inferred}:
            continue

        address = Address(str(prediction.address))
        entry = entries[address]
        loss = entry.evaluate(module=module, prediction=prediction, inputs=inputs, strata=strata)
        losses[address] = loss * torch.tensor(entry.weight)

    if strata == Strata.train:
        if not anchors:
            raise RuntimeError("a distributed training objective produced no gradient-bearing decoder output")
        anchor = torch.stack(anchors).sum()
    else:
        anchor = torch.zeros((), device=inputs.device)
    # Peer ranks reduce this metric, including ranks without local targets,
    # whose contribution carries zero observations.
    weight = rows(module, inputs) if losses else 0
    if not losses:
        suffix = "anchored zero loss" if strata == Strata.train else "zero loss"
        logger.bind(
            component="runtime",
            strata=strata.value,
            rank=module.global_rank,
            batch=batch_idx,
        ).warning(f"reconstruction targets are present only on peer ranks, returning {suffix}")

    total = torch.stack(tuple(losses.values())).sum() + anchor if losses else anchor
    loss = module.track((Metric.loss, strata), value=total, rows=weight, uniform=True)
    if strata == Strata.train:
        module.track(
            (Metric.loss, "train_epoch"),
            value=loss,
            on_step=False,
            on_epoch=True,
            logger=False,
            rows=weight,
            uniform=True,
        )
        if module.jacobian:
            from relflow.architecture.jacobian import combine

            # Every rank uses schema objective order. Missing local targets
            # contribute constant zero rows, separate from decoder anchors.
            zero = anchor.new_zeros(())
            ordered = [losses.get(entry.address, zero) for entry in entries.values() if entry.address in participating]
            return combine(module, ordered, anchor)
    return loss


@overload
def step(
    module: Model,
    batch: Encoded,
    batch_idx: int,
    dataloader_idx: int = 0,
    *,
    strata: Literal[Strata.predict],
) -> pa.Table: ...


@overload
def step(
    module: Model,
    batch: Encoded | EncodedInput,
    batch_idx: int,
    dataloader_idx: int = 0,
    *,
    strata: Literal[Strata.train],
) -> Output | None: ...


@overload
def step(
    module: Model,
    batch: Encoded | EncodedInput,
    batch_idx: int,
    dataloader_idx: int = 0,
    *,
    strata: Literal[Strata.validate, Strata.test],
) -> Output: ...


@overload
def step(
    module: Model,
    batch: Encoded | EncodedInput,
    batch_idx: int,
    dataloader_idx: int = 0,
    *,
    strata: Strata,
) -> Output | pa.Table | None: ...


def step(
    module: Model,
    batch: Encoded | EncodedInput,
    batch_idx: int,
    dataloader_idx: int = 0,
    *,
    strata: Strata,
) -> Output | pa.Table | None:
    """Evaluate one loop batch, retaining Arrow sources for public predictions."""
    if isinstance(batch, Encoded) and batch.bindings:
        trainer = getattr(module, "_trainer", None)
        if trainer is not None and trainer.world_size > 1:
            raise RuntimeError(
                "distributed batches must resolve resource bindings before forward; "
                "retain Model.on_before_batch_transfer when customizing data-transfer hooks"
            )
        batch = bind(module, batch, strata)
    inputs = batch.tensors if isinstance(batch, Encoded) else batch
    if isinstance(batch, Encoded):
        learn(module, batch.observations, strata=strata)
    if strata == Strata.predict and not isinstance(batch, Encoded):
        raise TypeError("prediction batches must retain their Arrow source")
    compiled = output.plan(module, batch.retain) if isinstance(batch, Encoded) and strata == Strata.predict else None
    local, participating = participation(module, inputs, strata)
    predictions = forward(
        module,
        inputs,
        strata=strata,
        dataloader_idx=dataloader_idx,
        participating=participating,
        ordinal=batch_idx,
    )

    if strata == Strata.predict:
        assert isinstance(batch, Encoded)
        return output.write(
            module,
            predictions,
            source=batch.source,
            retain=batch.retain,
            compiled=compiled,
        )

    if not participating and not contrast_only(module=module):
        logger.bind(
            component="runtime",
            strata=strata.value,
            rank=module.global_rank,
            batch=batch_idx,
        ).warning("skipping batch because no rank selected any targets")
    if not participating:
        if strata == Strata.train:
            return None
        return Output(loss=torch.tensor(0.0, device=inputs.device))

    return Output(
        loss=objective(
            module,
            inputs,
            predictions,
            strata=strata,
            local=local,
            participating=participating,
            batch_idx=batch_idx,
        )
    )


def prepare(
    module: Model,
    batch: pa.Table | pa.RecordBatch,
    *,
    preprocess: PreprocessorInput,
    strata: Strata,
    seed: int = 0,
    epoch: int = 0,
) -> Encoded:
    """Normalize Arrow input, preprocess it, and encode one table."""

    source = observations(module, batch, preprocess=preprocess, strata=strata)
    encoded = encode_batch(
        batch=source,
        schema=module.schema,
        strata=strata,
        interprocess_encoding_context=module.interprocess_encoding_context,
        seed=seed,
        epoch=epoch,
    )
    return bind(module, encoded, strata)


def learn(
    module: Model,
    observations: Mapping[Address, TensorDict],
    *,
    strata: Strata | str,
) -> None:
    """Apply every model-owned pristine observation exactly once."""

    normalized = Strata.normalize(strata)
    if normalized != Strata.train:
        if observations:
            raise ValueError(f"{normalized} input cannot carry learnable observations")
        return

    learners = {
        address: TENSORFIELDS[request.type]
        for address, request in module.schema.active_requests.items()
        if Component.learn in TENSORFIELDS[request.type].components
    }
    missing = set(learners) - set(observations)
    extra = set(observations) - set(learners)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append("missing " + ", ".join(map(str, sorted(missing, key=str))))
        if extra:
            details.append("unexpected " + ", ".join(map(str, sorted(extra, key=str))))
        raise ValueError("training observations do not match registered learners: " + "; ".join(details))

    for address in module.schema.active_requests:
        if address not in learners:
            continue
        learners[address].learn(
            module=module,
            observation=transfer(observations[address], module.device),
            address=address,
            strata=normalized,
        )


def encode(
    module: Model,
    batch: pl.DataFrame | pa.Table | pa.RecordBatch,
    preprocess: PreprocessorInput = (),
    strata: Strata | str = Strata.predict,
    seed: int = 0,
    epoch: int = 0,
) -> EncodedInput:
    """Encode one Polars or Arrow input unit to tensorfields."""

    normalized = Strata.normalize(strata)
    if isinstance(batch, pl.DataFrame):
        batch = arrow(batch, context="encoding input")
    encoded = prepare(
        module,
        batch,
        preprocess=preprocess,
        strata=normalized,
        seed=seed,
        epoch=epoch,
    )
    learn(module, encoded.observations, strata=normalized)
    return encoded.tensors


def predict(
    module: Model,
    batch: PredictionInput,
    preprocess: PreprocessorInput = (),
    postprocess: PostprocessorInput = (),
    retain: Retain = (),
    *,
    batch_size: int | None = None,
) -> pl.DataFrame:
    """Preprocess once, predict bounded Arrow batches, and postprocess one Polars frame."""

    postprocessors = Postprocessor.normalize(postprocess)
    source = observations(
        module,
        ingress(batch),
        preprocess=preprocess,
        strata=Strata.predict,
    )
    size = max(source.num_rows, 1) if batch_size is None else batch_size
    written: list[pa.Table] = []
    compiled: OutputPlan | None = None
    for offset in range(0, max(source.num_rows, 1), size):
        encoded = prepare(
            module,
            source.slice(offset, size),
            preprocess=(),
            strata=Strata.predict,
        )
        if compiled is None:
            # An evaluation model's contract is fixed per generation, so serving
            # reuses it across calls; a training model may still grow resources.
            compiled = output.plan(module, retain, refresh=module.training)
        raw: list[Prediction] = []
        if encoded.source.num_rows:
            was_training = module.training
            module.eval()
            try:
                with torch.inference_mode():
                    raw = module(transfer(encoded.tensors, module.device), strata=Strata.predict)
            finally:
                if was_training:
                    module.train()

        written.append(output.write(module, raw, source=encoded.source, retain=retain, compiled=compiled))
        del encoded, raw

    result = polars(pa.concat_tables(written), context="prediction output")
    for processor in postprocessors:
        result = processor.run(result)
    return result
