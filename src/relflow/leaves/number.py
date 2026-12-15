from __future__ import annotations

import enum
import math
from contextlib import AbstractContextManager, nullcontext
from dataclasses import InitVar
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, Self, Unpack, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pydantic
import torch
from beartype import beartype
from tensordict import TensorDict, tensorclass

from relflow.data.ragged import RaggedField
from relflow.distributed import all_gather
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
from relflow.leaves.output import array, struct
from relflow.leaves.shared import copula
from relflow.leaves.shared.counter import Counter, CounterUpdateCallback, tally
from relflow.leaves.shared.hurdle import Numbers, check, recheck, require, screen, warn
from relflow.leaves.shared.jitter import Amount
from relflow.leaves.shared.reconstruction import Errors, Metrics, Scores, errors
from relflow.logging import logger
from relflow.schema.enums import Component, Metric, State, Strata, TensorKey
from relflow.schema.packages import Parcel, Prediction
from relflow.schema.tree import Address, FieldOptions

if TYPE_CHECKING:
    from relflow.data.ragged import Sources
    from relflow.model.root import Model
    from relflow.schema.experiment import Schema
    from relflow.schema.structure import Branch


number: LeafType = LeafType(
    name="number",
    types=(int | float,),
    callbacks=(CounterUpdateCallback, Metrics),
)

FOURIER_SAFE_MAX_ANGLE = float(1e4)

Lane = Literal["raw", "log"]
LANES: tuple[Lane, ...] = ("raw", "log")


def precise(device: torch.device) -> AbstractContextManager[object]:
    """Disable mixed precision for source-value arithmetic; bf16 would quantize lanes and readouts."""
    if device.type in {"cuda", "cpu", "mps"}:
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def wide(device: torch.device) -> torch.dtype:
    """The widest float the device holds.

    Source values and their statistics stay float64 so that values far from
    zero keep their spread; MPS has no float64 and keeps float32.
    """
    return torch.float32 if device.type == "mps" else torch.float64


class Objective(enum.StrEnum):
    mae = "mae"
    mse = "mse"
    huber = "huber"

    def loss(self, *, input: torch.Tensor, target: torch.Tensor, reduction: str = "none") -> torch.Tensor:
        match self:
            case Objective.mae:
                return torch.nn.functional.l1_loss(input=input, target=target, reduction=reduction)
            case Objective.mse:
                return torch.nn.functional.mse_loss(input=input, target=target, reduction=reduction)
            case Objective.huber:
                return torch.nn.functional.huber_loss(input=input, target=target, reduction=reduction)


class Numeric(RequestBase):
    """Continuous numeric scalar with raw and signed-log lanes and a standardized readout.

    Inputs embed two standardized lanes: the source value and its signed log
    scale ``sign(x) * ln(1 + |x|)``. Each lane keeps its own online statistics,
    Fourier features, and monotone channel, so additive structure reads from
    the raw lane and multiplicative or heavy-tailed structure from the log lane
    without a per-field choice. Source values, their statistics, and the
    readout stay in the device's widest float (float64 on CPU and CUDA) and
    outside mixed precision, so large offsets keep their spread and bf16 never
    quantizes them. A float NaN is not a number: it tensorizes as the
    ``other`` state, and ±inf is never a regression target.

    ``objective`` selects the reconstruction loss. ``"mae"`` trains on the
    signed log scale, where the median-optimal prediction is unchanged, and
    adds the source-unit absolute error so the bulk stays sharp; ``"mse"`` and
    ``"huber"`` train in source units because their optimum is not
    transform-invariant. The readout starts at the training mean of that
    scale and predicts standardized deviations, so targets far from zero or
    with heavy tails need no option. Predictions and error metrics return to
    source units. ``alpha=None`` uses cumulative statistics; a value in
    ``(0, 1)`` uses exponential updates. ``n_bands`` and ``offset`` bound
    Fourier exponents. ``jitter`` moves each training input by up to that many
    standard-normal units of rank through the field's training distribution,
    once 64 values have been seen, while retaining pristine targets. ``predict=True`` makes the
    scalar a supervised, unembedded target.
    """

    jitter: Amount = 0.0
    n_bands: Annotated[int, pydantic.Field(gt=0, default=8)] = 8
    offset: Annotated[int, pydantic.Field(gt=0, default=4)] = 4
    alpha: Annotated[float | None, pydantic.Field(gt=0.0, lt=1.0, default=None)] = None
    objective: Objective = Objective.mae

    @property
    def log(self) -> bool:
        """Whether the target trains on the signed log scale: the median-preserving ``"mae"`` objective does."""
        return self.objective == Objective.mae

    def sentinels(self) -> object | None:
        """Name the source values this leaf reads as null before tensorizing, or None for none.

        Numeric reads no sentinels. A Numeric subclass opts in by overriding
        this method; Number returns its ``hurdle``. A type that derives its
        values and then calls ``super().new`` has its sentinels matched against
        the derived values.
        """
        return None

    def require_sentinels(self) -> None:
        """Enforce the rules declared sentinels must satisfy; Numeric declares none.

        Subclasses that declare sentinels override this. Validation and every
        schema change call it, including mutations with ``validate=False``.
        """
        return None

    @pydantic.model_validator(mode="after")
    def check_sentinels(self) -> Self:
        """Enforce sentinel rules, then report a named field's sentinels.

        A field carries its name when it binds into a model, loads, or is
        updated with ``validate=True``, so the report follows those moments;
        an unbound definition has no name and stays silent. The rules run
        first so a rejected request never reports.
        """
        self.require_sentinels()
        if self.name is not None and (sentinels := self.sentinels()) is not None:
            warn(LEAF_TYPES[self.type].name, self.name, sentinels)
        return self

    @classmethod
    def normalization(
        cls,
        model: "Model",
        address: Address | str,
        /,
    ) -> dict[str, float | int | None]:
        """Return a CPU-native snapshot of one Number field's source-unit normalizer.

        ``std`` is the standardizing scale: the standard deviation floored at
        ``epsilon`` of the mean's magnitude.
        """
        from relflow.model.root import Model

        if not isinstance(model, Model):
            raise TypeError(f"Number.normalization model must be a Model, got {type(model).__name__}")

        address = Address(str(address))
        if address not in model.nodes:
            raise KeyError(f"no field at address {str(address)!r}")

        embedder = getattr(model.nodes[address], "embedder", None)
        if not isinstance(embedder, Embedder):
            raise TypeError(f"address {str(address)!r} is not a Number field (got {type(embedder).__name__})")

        normalizer = cast(GlobalOnlineNormalizer, embedder.normalizers["raw"])
        mean = float(normalizer.mean.detach().cpu().item())
        variance = float(normalizer.var.detach().cpu().item())
        count = None if normalizer.alpha is not None else int(normalizer.count.detach().cpu().item())

        return {
            "mean": mean,
            "variance": variance,
            "std": float(normalizer.scale.detach().cpu().item()),
            "count": count,
            "alpha": normalizer.alpha,
        }


@number.register(Component.Request)
class Request(Numeric):
    type: Literal["number"] = "number"
    # Whether sentinels may be strings; Ordinal's declared labels may be.
    labels: ClassVar[bool] = False
    hurdle: Annotated[
        Numbers | None,
        pydantic.Field(
            description=(
                "Sentinel value, or tuple of values, read as null before statistics and states: a matching "
                "record stays present with a null value. Requires nullable=True. None disables it."
            ),
        ),
    ] = None

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            jitter: float = ...,
            n_bands: int = 8,
            offset: int = 4,
            alpha: float | None = None,
            objective: Objective | Literal["mae", "mse", "huber"] = Objective.mae,
            hurdle: float | tuple[float, ...] | None = None,
            type: Literal["number"] = "number",
            **options: Unpack[FieldOptions],
        ) -> None: ...

    @pydantic.field_validator("hurdle", mode="before")
    @classmethod
    def check_hurdle(cls, value: object) -> object:
        # Subclasses such as Ordinal inherit this check, so messages and kinds follow the request's own type.
        return check(value, leaf=str(cls.model_fields["type"].default).capitalize(), labels=cls.labels)

    def require_sentinels(self) -> None:
        # Subclasses such as Ordinal inherit these rules, so messages and kinds follow the request's own type.
        leaf = self.type.capitalize()
        # Mutations with validate=False skip check_hurdle, so stored values are checked again here.
        recheck(self.hurdle, leaf=leaf, labels=self.labels)
        require(leaf, self.hurdle, self.nullable)

    def post_bind_validate(self) -> None:
        super().post_bind_validate()
        # Mutations with validate=False skip pydantic validators; every schema change runs this hook.
        self.require_sentinels()

    def sentinels(self) -> object | None:
        return self.hurdle


def compress(values: torch.Tensor) -> torch.Tensor:
    """Signed log scale ``sign(x) * ln(1 + |x|)``: the identity near zero and monotone everywhere."""
    return values.sign() * values.abs().log1p()


def expand(values: torch.Tensor) -> torch.Tensor:
    """Invert ``compress`` back to source units."""
    return values.sign() * values.abs().expm1()


# Log-unit scores beyond this magnitude would overflow float32 source units; clamp before inverting.
LOG_SAFE_MAGNITUDE: float = 80.0


@number.register(Component.observe)
def observe(
    field: RaggedField,
    *,
    address: Address,
    schema: Schema,
    state: object | None,
    learn: bool,
) -> TensorDict | None:
    """Summarize complete pristine numeric state and content."""

    if not learn:
        return None
    content, state = encode(field, address=address)
    values = content.masked_select(state.eq(State.valued.value))
    jitter = cast(Request, schema.requests[address]).jitter
    # Both scales keep statistics: lanes read their own, and a log target scores on its own.
    return TensorDict(
        {
            TensorKey.state: tally(state, len(State)),
            TensorKey.content: moments(values),
            "log": moments(compress(values)),
            # Copula jitter reads the field's whole training distribution, summarized per batch as a t-digest.
            **({"copula": copula.summarize(values)} if jitter else {}),
        },
        batch_size=[],
    )


def encode(field: RaggedField, *, address: Address) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense float64 content and state tokens of one field.

    A float NaN is not a number: its position takes the ``other`` state and
    zero content, so it is neither embedded as a value nor regressed against.
    Infinite values stay valued; the embedder clamps them and the loss skips them.
    """
    values = field.values.combine_chunks() if isinstance(field.values, pa.ChunkedArray) else field.values
    try:
        encoded = pc.cast(values, pa.float64(), safe=True)
    except pa.ArrowInvalid as error:
        raise ValueError(
            f"number field at '{address}' holds {values.type} values that float64 cannot represent exactly "
            f"(integers beyond ±2^53): represent identifiers with Hash or rescale the measurement"
        ) from error
    if isinstance(encoded, pa.ChunkedArray):
        encoded = encoded.combine_chunks()
    data = field.place(encoded.to_numpy(zero_copy_only=False).astype(np.float64, copy=False), fill=0.0)
    state = field.dense.copy()
    state[np.isnan(data) & (state == State.valued.value)] = State.other.value
    np.nan_to_num(data, copy=False, nan=0.0, posinf=np.inf, neginf=-np.inf)
    return torch.from_numpy(data), torch.from_numpy(state)


@number.register(Component.Encoding)
@tensorclass
class Encoding(EncodingBase[torch.Tensor]):
    content: torch.Tensor
    state: torch.Tensor
    present: torch.Tensor
    trainable: torch.Tensor
    inferred: torch.Tensor
    targets: TensorDict

    if TYPE_CHECKING:
        # TensorClass metadata is accepted by its generated initializer.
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
        request = cast(Numeric, schema.requests[sources.address])
        screened = screen(sources, request.sentinels(), leaf_type=LEAF_TYPES[request.type])
        return cls.tensorize(screened, schema=schema, context=context)

    @classmethod
    def tensorize(
        cls,
        sources: Sources,
        *,
        schema: Schema,
        context: Context,
    ) -> tuple[Self, TensorDict | None, tuple[object, ...]]:
        """Tensorize sources whose values are already final; leaf types that derive their numbers call this."""
        address = sources.address
        projection, context, observation, binding = resolve(sources, schema=schema, context=context)
        input, target = projection.split()
        present, trainable, inferred = masks(projection)
        content, state = encode(input, address=address)
        targets = TensorDict({}, batch_size=input.shape)
        if sources.needs_targets(schema):
            target_content, target_state = encode(target, address=address)
            targets = TensorDict(
                {TensorKey.state: target_state, TensorKey.content: target_content}, batch_size=input.shape
            )

        result = cls(
            content=content,
            state=state,
            present=present,
            trainable=trainable,
            inferred=inferred,
            targets=targets,
            batch_size=input.batch_size,
        )
        return result, observation, binding


def moments(values: torch.Tensor) -> TensorDict:
    """Summarize finite values with an exact count and centered moments in the device's widest float."""

    finite = values.reshape(-1).to(dtype=wide(values.device))
    finite = finite.masked_select(torch.isfinite(finite))
    if finite.numel():
        variance, mean = torch.var_mean(finite, correction=0)
    else:
        variance, mean = finite.new_zeros(()), finite.new_zeros(())
    return TensorDict(
        {
            "count": torch.tensor(finite.numel(), dtype=torch.int64, device=values.device),
            "mean": mean,
            "var": variance,
        },
        batch_size=[],
    )


class GlobalOnlineNormalizer(torch.nn.Module):
    """Running mean and variance of one lane.

    Statistics stay float64 where the device allows, so values far from zero
    keep their spread. ``epsilon`` floors the standardizing scale at that
    fraction of ``|mean| + 1``: a constant lane standardizes to zero instead of
    dividing by zero, and a narrow lane keeps its spread rather than meeting an
    absolute floor.
    """

    def __init__(self, alpha: float | None = None, epsilon: float = 1e-12):
        super().__init__()

        self.epsilon: float = epsilon
        self.alpha: float | None = alpha

        self.register_buffer("mean", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("var", torch.ones(1, dtype=torch.float64))
        self.register_buffer("count", torch.zeros(1, dtype=torch.int64))

    @property
    def scale(self) -> torch.Tensor:
        """Standard deviation floored at ``epsilon`` of the mean's magnitude."""
        return torch.sqrt(self.var).clamp_min(self.epsilon * (self.mean.abs() + 1.0))

    def _apply(self, fn, recurse=True):
        # Casts such as model.to(torch.bfloat16) move the statistics with the
        # module but never narrow them: they follow ``count`` to its device in
        # that device's widest float. MPS cannot convert to float64 itself, so a
        # tensor leaving it moves before widening and one arriving narrows first.
        statistics = {name: cast(torch.Tensor, self._buffers[name]) for name in ("mean", "var")}
        self._buffers.update(dict.fromkeys(statistics))
        try:
            super()._apply(fn, recurse)
        finally:
            device = self.count.device
            for name, value in statistics.items():
                dtype = wide(device)
                if value.device.type == "mps":
                    self._buffers[name] = value.to(device=device).to(dtype=dtype)
                else:
                    self._buffers[name] = value.to(dtype=dtype).to(device=device)
        return self

    @torch.no_grad()
    def update(self, values: torch.Tensor):
        self.merge(moments(values))

    @torch.no_grad()
    def learn(self, observation: TensorDict) -> None:
        """Synchronize and apply one pristine numeric observation.

        Ranks exchange their (count, mean, var) triples in one collective and
        merge them centered on the shared mean, so small variances survive
        large offsets. Counts travel in the statistics' float: exact below
        2^53 on float64 devices and below 2^24 on MPS, which has no DDP.
        """

        if not isinstance(observation, TensorDict):
            raise TypeError(f"normalizer observation must be a TensorDict, got {type(observation).__name__}")
        dtype = self.mean.dtype
        local = torch.stack(
            [cast(torch.Tensor, observation[name]).reshape(()).to(dtype=dtype) for name in ("count", "mean", "var")]
        ).to(device=self.mean.device)
        counts, means, variances = all_gather(local).unbind(dim=1)
        count = counts.sum()
        if not count:
            return
        weights = counts / count
        mean = (weights * means).sum()
        # Empty ranks contribute zero to the centered spread.
        delta = torch.where(counts > 0, means - mean, 0.0)
        variance = (weights * (variances + delta.square())).sum()
        self.merge(TensorDict({"count": count.to(dtype=torch.int64), "mean": mean, "var": variance}, batch_size=[]))

    @torch.no_grad()
    def merge(self, observation: TensorDict) -> None:
        """Merge centered moments into running statistics without retaining values."""

        count = cast(torch.Tensor, observation["count"])
        mean = cast(torch.Tensor, observation["mean"])
        variance = cast(torch.Tensor, observation["var"])
        if not all(torch.isfinite(value).all() for value in (count, mean, variance)):
            raise ValueError("normalizer observation must contain only finite values")
        if count < 0:
            raise ValueError("normalizer observation count cannot be negative")
        if variance < 0:
            raise ValueError("normalizer observation variance cannot be negative")

        batch_count = count.to(device=self.count.device, dtype=self.count.dtype)
        if not batch_count:
            return

        batch_mean = mean.to(self.mean)
        batch_var = variance.to(self.var)

        if self.alpha is not None:
            alpha: float = self.alpha
            new_mean = (1 - alpha) * self.mean + alpha * batch_mean
            new_var = (1 - alpha) * self.var + alpha * batch_var

            self.mean = new_mean
            self.var = new_var

            return

        new_count = self.count + batch_count
        weight = batch_count.to(dtype=self.mean.dtype) / new_count
        delta = batch_mean - self.mean
        correction = delta * torch.sqrt((self.count.to(dtype=self.mean.dtype) / new_count) * weight)
        self.mean = torch.lerp(self.mean, batch_mean, weight)
        self.var = torch.lerp(self.var, batch_var, weight) + correction.square()
        self.count = new_count

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor, update=True) -> torch.Tensor:
        finite_mask = mask & torch.isfinite(inputs)
        if self.training and update:
            self.update(inputs[finite_mask])

        # Standardize in the statistics' float and return the caller's dtype.
        normalized = ((torch.atleast_1d(inputs).to(self.mean.dtype) - self.mean) / self.scale).to(inputs.dtype)
        return torch.where(finite_mask, normalized.reshape_as(inputs), inputs)


@number.register(Component.Embedder)
class Embedder(EmbedderBase):
    def __init__(self, schema: Schema, address: Address):
        super().__init__(schema=schema, address=address)

        request: Request = cast(Request, schema.requests[address])
        self.origin: Address = address
        self.destination: Address = cast("Branch", request.parent).address

        self.embeddings = torch.nn.Embedding(num_embeddings=len(State), embedding_dim=schema.d_model)
        self.counter = Counter(address=address, size=len(State))

        n_bands = request.n_bands
        offset = request.offset
        if schema.d_model < len(LANES):
            raise ValueError(
                f"number field at '{address}' reserves one payload channel per lane; "
                f"d_model={schema.d_model} cannot hold {len(LANES)} lanes"
            )

        weights = torch.logspace(start=-n_bands, end=offset, steps=n_bands + offset + 1, base=2)
        self.linear = torch.nn.Linear(2 * len(weights) * len(LANES), schema.d_model)
        self.scalar = torch.nn.Linear(len(LANES), schema.d_model, bias=False)
        self.register_buffer("weights", weights.mul(math.pi).unsqueeze(dim=0))
        self.register_buffer("max_fourier_input", torch.tensor(FOURIER_SAFE_MAX_ANGLE) / self.weights.abs().max())

        self.jitter: float = request.jitter
        self.distribution = copula.Distribution() if self.jitter else None
        self.weights: torch.Tensor
        self.max_fourier_input: torch.Tensor

        self.normalizers = torch.nn.ModuleDict({name: GlobalOnlineNormalizer(alpha=request.alpha) for name in LANES})

    def clamp(self, content: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        bound = self.max_fourier_input.to(device=content.device, dtype=content.dtype)
        valued = state.eq(State.valued)
        finite = torch.isfinite(content)
        out_of_range = content.abs().gt(bound)
        unsafe = ~finite | out_of_range

        if unsafe.any():
            unsafe_values = content[unsafe].detach()
            unsafe_abs = unsafe_values.abs()
            finite_abs = unsafe_abs[torch.isfinite(unsafe_abs)]
            if torch.isinf(unsafe_abs).any():
                max_abs = math.inf
            elif finite_abs.numel() > 0:
                max_abs = float(finite_abs.max().cpu().item())
            else:
                max_abs = math.nan

            logger.bind(
                component="encoding",
                field_type="number",
                address=str(self.origin),
                count=int(unsafe.sum().cpu().item()),
                valued_count=int((unsafe & valued).sum().cpu().item()),
                nonfinite_count=int((~torch.isfinite(unsafe_values)).sum().cpu().item()),
                max_abs_normalized=max_abs,
                bound=float(bound.detach().cpu().item()),
                safe_max_angle=FOURIER_SAFE_MAX_ANGLE,
            ).warning("number Fourier inputs exceed safe range; clamping normalized values")

        clamped = content.clamp(min=-bound, max=bound)
        return torch.where(torch.isnan(clamped), torch.zeros_like(clamped), clamped)

    def perturb(self, content: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
        """Jitter the measurement once, by rank, so every lane sees the same value.

        No noise applies until the field's quantile table exists.
        """
        knots = None if self.distribution is None else self.distribution.table(content.device, content.dtype)
        return content if knots is None else copula.perturb(content, eligible, knots, self.jitter)

    @beartype
    def forward(self, inputs: TensorInput) -> Parcel:
        with precise(inputs.state.device):
            return self.project(inputs)

    def project(self, inputs: TensorInput) -> Parcel:
        """Embed both lanes of every value with Fourier features and monotone channels.

        Values standardize in the widest float the device holds; the Fourier
        projection reads the standardized float32 lanes.
        """
        N, *dims = inputs.state.shape
        D = math.prod(tuple([N, *dims]))

        state = inputs.state.reshape(D)
        raw = cast(GlobalOnlineNormalizer, self.normalizers["raw"])
        content = cast(torch.Tensor, inputs.content).reshape(D).to(dtype=raw.mean.dtype)
        valued = state.eq(State.valued)
        eligible = valued & torch.isfinite(content)

        if self.training:
            content = self.perturb(content, eligible)

        lanes: list[torch.Tensor] = []
        for name in LANES:
            values = compress(content) if name == "log" else content
            values = cast(GlobalOnlineNormalizer, self.normalizers[name])(inputs=values, mask=valued, update=False)
            lanes.append(self.clamp(content=values, state=state))
        standardized = torch.stack(lanes, dim=1).float()

        weighted = standardized.unsqueeze(dim=2).mul(self.weights)
        fourier = torch.cat([torch.sin(weighted), torch.cos(weighted)], dim=2).reshape(D, -1)

        projection = torch.nn.functional.gelu(self.linear(fourier), approximate="tanh").reshape(N, *dims, -1)

        embeddings = self.embeddings(state).reshape(N, *dims, -1).float()

        payload = embeddings + projection + self.scalar(standardized).reshape(N, *dims, -1)
        # Keep one clamped monotone channel per lane alongside the Fourier
        # features. This gives downstream additive and multiplicative
        # interactions direct access to numerical scale instead of forcing them
        # to invert a periodic basis outside the values observed during fitting.
        width = len(LANES)
        monotone = torch.where(
            eligible.reshape(N, *dims, 1),
            standardized.reshape(N, *dims, width),
            embeddings[..., -width:],
        )
        monotone = monotone + payload[..., -width:] * 0.0
        payload = torch.cat((payload[..., :-width], monotone), dim=-1)

        return Parcel(
            payload=payload,
            present=torch.ones(N, dtype=torch.bool, device=embeddings.device),
            origin=self.origin,
            destination=self.destination,
            batch_size=N,
        )


@number.register(Component.learn)
def learn(
    module: Model,
    observation: TensorDict,
    *,
    address: Address,
    strata: Strata,
) -> None:
    """Apply pristine numeric counts and normalization moments."""

    if strata != Strata.train:
        raise ValueError(f"number learner at '{address}' requires train strata, got {strata}")
    embedder: Embedder = cast(Embedder, module.nodes[address].embedder)
    embedder.counter.learn(cast(torch.Tensor, observation[TensorKey.state]))
    cast(GlobalOnlineNormalizer, embedder.normalizers["raw"]).learn(cast(TensorDict, observation[TensorKey.content]))
    cast(GlobalOnlineNormalizer, embedder.normalizers["log"]).learn(cast(TensorDict, observation["log"]))
    if embedder.distribution is not None and "copula" in observation.keys():
        embedder.distribution.learn(cast(TensorDict, observation["copula"]))
    if address in module.schema.objectives:
        decoder: Decoder = cast(Decoder, module.nodes[address].decoder)
        decoder.normalizer.learn(cast(TensorDict, observation["log" if decoder.log else TensorKey.content]))


@number.register(Component.Decoder)
class Decoder(DecoderBase):
    coordinatewise = True

    def __init__(self, schema: Schema, address: Address):
        super().__init__(schema=schema, address=address)

        request: Request = cast(Request, schema.requests[address])
        self.classification = torch.nn.Linear(in_features=schema.d_model, out_features=len(State))
        self.regression = torch.nn.Linear(in_features=schema.d_model, out_features=1)
        self.log: bool = request.log
        # Target statistics in the training scale: the readout starts at their
        # mean and predicts standardized deviations.
        self.normalizer: GlobalOnlineNormalizer = GlobalOnlineNormalizer(alpha=request.alpha)
        self.metrics = Scores(address, Errors)

    @beartype
    def decode(self, pooled: torch.Tensor) -> TensorDict:
        with precise(pooled.device):
            scale = self.normalizer.scale
            deviation = self.regression(pooled.float()).to(dtype=scale.dtype)
            scaled = self.normalizer.mean + scale * deviation
            content = scaled
            if self.log:
                # Content stays in source units for every consumer; the loss reads the training-scale lane.
                content = expand(scaled.detach().clamp(-LOG_SAFE_MAGNITUDE, LOG_SAFE_MAGNITUDE))
        return TensorDict(
            source={
                TensorKey.state: self.classification(pooled),
                TensorKey.content: content,
                "scaled": scaled,
            }
        )


# The source-unit term of the ``"mae"`` loss ignores predictions this many
# training-scale deviations past the mean, so its exponential gradient stays bounded.
SOURCE_TERM_SPREAD: float = 6.0


@number.register(Component.loss)
def loss(
    module: Model,
    prediction: Prediction,
    batch: EncodingBase,
    strata: Strata,
) -> torch.Tensor:
    address: Address = prediction.address
    request: Request = cast(Request, module.schema.requests[prediction.address])

    embedder: Embedder = cast(Embedder, module.nodes[address].embedder)
    decoder: Decoder = cast(Decoder, module.nodes[address].decoder)

    N: int = cast(torch.Tensor, batch.targets[TensorKey.state]).numel()

    trainable: torch.Tensor = batch.trainable.reshape(N)
    state_targets = cast(torch.Tensor, batch.targets[TensorKey.state]).reshape(N)

    indices = trainable.nonzero(as_tuple=True)[0]
    logits = cast(torch.Tensor, prediction.payload[TensorKey.state]).reshape(N, -1)
    loss = module.track(
        (address, strata, Metric.loss, TensorKey.state),
        value=torch.nn.functional.cross_entropy(
            logits.index_select(0, indices),
            state_targets.index_select(0, indices),
            weight=embedder.counter.weight,
            reduction="none",
        ).mean(),
    )

    target: torch.Tensor = cast(torch.Tensor, batch.targets[TensorKey.content]).reshape(N)
    scaled: torch.Tensor = cast(torch.Tensor, prediction.payload["scaled"]).reshape(N)
    # NaN arrives as the ``other`` state; ±inf is valued but has no finite error to regress.
    valued = trainable & state_targets.eq(State.valued.value) & torch.isfinite(target)
    actual = scaled.masked_select(valued)
    observed = target.masked_select(valued).to(dtype=actual.dtype)
    if actual.numel():
        expected = compress(observed) if request.log else observed
        std = decoder.normalizer.scale
        value = request.objective.loss(
            input=(actual - expected) / std,
            target=torch.zeros_like(actual),
            reduction="mean",
        )
        if request.log:
            # The median is invariant to the log scale, so the source-unit error
            # sharpens the bulk without moving the optimum.
            raw = cast(GlobalOnlineNormalizer, embedder.normalizers["raw"])
            spread = SOURCE_TERM_SPREAD * std
            bounded = actual.clamp(min=decoder.normalizer.mean - spread, max=decoder.normalizer.mean + spread)
            value = value + (expand(bounded) - observed).abs().div(raw.scale).mean()
        loss += module.track((address, strata, Metric.loss, TensorKey.content), value=value.to(dtype=loss.dtype))
    else:
        loss += scaled.sum().to(dtype=loss.dtype) * 0.0

    # Error metrics report source units whatever the training scale.
    content = cast(torch.Tensor, prediction.payload[TensorKey.content]).reshape(N)
    predicted = content.masked_select(valued)
    decoder.metrics.record(module, strata, *errors(predicted, observed))

    return loss


@number.register(Component.output)
def output(module: Model, address: Address) -> pa.StructType:
    return pa.struct([pa.field(TensorKey.content.name, pa.float64(), nullable=False)])


@number.register(Component.write)
def write(module: Model, prediction: Prediction, datatype: pa.StructType) -> pa.StructArray:
    content = array(cast(torch.Tensor, prediction.payload[TensorKey.content]), pa.float64())
    return struct({TensorKey.content.name: content}, datatype)
