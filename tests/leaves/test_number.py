import math
import uuid
from logging.handlers import BufferingHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pyarrow as pa
import pydantic
import pytest
import torch
import yaml
from tensordict import TensorDict

import relflow as rf
from relflow.data.ragged import coalesce
from relflow.leaves.base import LEAF_TYPES, Context, LeafType, TensorInput
from relflow.leaves.number import (
    Decoder,
    Embedder,
    Encoding,
    GlobalOnlineNormalizer,
    Numeric,
    loss,
    moments,
    write,
)
from relflow.leaves.number import (
    output as output_type,
)
from relflow.leaves.shared import copula
from relflow.logging import logger
from relflow.logging.config import CONTEXT
from relflow.schema.enums import Component, Metric, State, Strata, TensorKey
from relflow.schema.experiment import Schema
from relflow.schema.packages import Prediction
from tests.support.arrow import table as arrow_table
from tests.support.leaves import tensorize

ADDRESS = "/items/amount"


def build_schema(*, predict: bool = False, task=None, jitter: float | None = None) -> Schema:
    options = {} if jitter is None else {"jitter": jitter}
    return rf.Schema.from_tree(
        d_model=16,
        n_heads=4,
        dropout=0.1,
        items=rf.Branch(length=2, amount=rf.Number(predict=predict, task=task, **options)),
    )


def encoding(rows: list[list[Any]], *, schema: Schema, strata: Strata) -> Encoding:
    batch = arrow_table([{"items": [{"amount": value} for value in row]} for row in rows])
    projection = coalesce(batch, schema=schema, strata=strata).fields[ADDRESS]
    return tensorize(
        Encoding,
        projection,
        schema=schema,
    )


def test_number_jitter_round_trips_through_schema_serialization():
    schema = build_schema(jitter=1.5)

    restored = Schema.model_validate_json(schema.model_dump_json(round_trip=True))

    assert restored.requests[ADDRESS].jitter == 1.5


def test_number_jitter_round_trips_through_model_checkpoint(tmp_path: Path):
    model = rf.Model(preset="small", amount=rf.Number(jitter=1.5), d_model=8)
    pathname = tmp_path / "jitter.ckpt"

    model.save(pathname)
    restored = rf.Model.load(pathname)

    request = restored.schema.requests[rf.Address("/", "amount")]
    embedder = restored.nodes[rf.Address("/", "amount")].embedder
    assert request.jitter == 1.5
    assert embedder.jitter == 1.5


@pytest.mark.parametrize("value", [None, True, -1.0, {"add": 0.2}])
def test_number_requires_a_nonnegative_jitter_amount(value: object):
    with pytest.raises(pydantic.ValidationError):
        rf.Number(jitter=value)


def test_default_jitter_does_not_advance_rng_during_training():
    schema = build_schema()
    field = encoding(rows=[[2.0, 4.0]], schema=schema, strata=Strata.train)
    embedder = Embedder(schema=schema, address=ADDRESS)
    embedder.train()
    before = torch.random.get_rng_state().clone()

    embedder.embed(field)

    assert torch.equal(torch.random.get_rng_state(), before)


def test_number_embedding_retains_standardized_value_in_monotone_lane():
    schema = build_schema()
    field = encoding(rows=[[8.0, 12.0]], schema=schema, strata=Strata.predict)
    embedder = Embedder(schema=schema, address=ADDRESS).eval()
    embedder.normalizers["raw"].mean.fill_(10.0)
    embedder.normalizers["raw"].var.fill_(4.0)

    parcel = embedder.embed(field)

    # The raw lane's monotone channel precedes the log lane's; both are standardized.
    assert parcel.payload[0, 0, 0, -2].item() == pytest.approx(-1.0, abs=1e-4)
    assert parcel.payload[0, 0, 1, -2].item() == pytest.approx(1.0, abs=1e-4)
    assert parcel.payload[0, 0, 0, -1].item() == pytest.approx(math.log1p(8.0), abs=1e-3)
    assert parcel.payload[0, 0, 1, -1].item() == pytest.approx(math.log1p(12.0), abs=1e-3)


def test_number_monotone_lanes_retain_autograd_at_model_width_two():
    schema = rf.Schema.from_tree(
        amount=rf.Number, d_model=2, mixer=None, n_heads=2, attention=False, reduction=rf.Mean()
    )
    embedder = Embedder(schema=schema, address="/amount")
    inputs = TensorInput(
        state=torch.tensor([State.valued, State.valued]),
        content=torch.tensor([1.0, 2.0]),
        batch_size=[2],
    )

    parcel = embedder(inputs)
    parcel.payload.sum().backward()

    assert all(parameter.grad is not None for parameter in embedder.parameters())


def ranked(embedder: Embedder) -> Embedder:
    """Give the embedder a learned quantile table so copula jitter applies."""
    distribution = cast(copula.Distribution, embedder.distribution)
    distribution.knots = torch.linspace(0.0, 20.0, copula.KNOTS, dtype=torch.float64)
    return embedder


def test_number_jitters_only_finite_valued_coordinates(monkeypatch: pytest.MonkeyPatch):
    schema = build_schema(jitter=0.5)
    embedder = ranked(Embedder(schema=schema, address=ADDRESS))
    captured: list[torch.Tensor] = []

    def capture(content: torch.Tensor, eligible: torch.Tensor, knots: torch.Tensor, amount: float) -> torch.Tensor:
        assert amount == 0.5
        captured.append(eligible.clone())
        return content

    monkeypatch.setattr(copula, "perturb", capture)
    inputs = TensorInput(
        state=torch.tensor([State.valued, State.null, State.masked, State.valued]),
        content=torch.tensor([2.0, 0.0, 0.0, float("inf")]),
        batch_size=[4],
    )

    embedder.train()
    embedder(inputs)

    assert len(captured) == 1
    assert captured[0].tolist() == [True, False, False, False]


def test_number_jitter_runs_only_in_training_mode(monkeypatch: pytest.MonkeyPatch):
    schema = build_schema(jitter=0.5)
    embedder = ranked(Embedder(schema=schema, address=ADDRESS))
    field = encoding(rows=[[2.0]], schema=schema, strata=Strata.train)
    calls: list[torch.Tensor] = []

    def capture(content: torch.Tensor, eligible: torch.Tensor, knots: torch.Tensor, amount: float) -> torch.Tensor:
        calls.append(content.clone())
        return content

    monkeypatch.setattr(copula, "perturb", capture)

    embedder.train()
    embedder.embed(field)
    embedder.eval()
    embedder.embed(field)

    assert len(calls) == 1


def test_number_jitter_waits_for_the_quantile_table():
    schema = build_schema(jitter=3.0)
    embedder = Embedder(schema=schema, address=ADDRESS)
    field = encoding(rows=[[14.0]], schema=schema, strata=Strata.train)
    before = torch.random.get_rng_state().clone()

    embedder.train()
    embedder.embed(field)

    assert cast(copula.Distribution, embedder.distribution).knots is None
    assert torch.equal(torch.random.get_rng_state(), before)


def test_number_without_jitter_learns_no_distribution():
    embedder = Embedder(schema=build_schema(), address=ADDRESS)

    assert embedder.distribution is None


def test_number_jitter_is_configuration_not_checkpoint_state():
    schema = build_schema(jitter=1.5)
    embedder = Embedder(schema=schema, address=ADDRESS)

    assert embedder.jitter == 1.5
    assert not any("jitter" in name for name in embedder.state_dict())
    assert not any("jitter" in name for name, _ in embedder.named_buffers())


def test_number_jitter_mutation_rebuilds_runtime_configuration():
    model = rf.Model(preset="small", amount=rf.Number(jitter=0.1), d_model=8)
    address = rf.Address("/", "amount")

    model.update(lambda node: node.address == address, jitter=0.8)

    request = model.schema.requests[address]
    embedder = model.nodes[address].embedder
    assert request.jitter == 0.8
    assert embedder.jitter == request.jitter


class TrackingModule:
    def __init__(self, schema: Schema, embedder: Embedder, decoder: Decoder):
        self.schema = schema
        self.nodes = {ADDRESS: SimpleNamespace(embedder=embedder, decoder=decoder)}

    def track(self, names: tuple[str, ...], value: torch.Tensor) -> torch.Tensor:
        return value


def test_number_loss_does_not_mutate_counter():
    schema = build_schema(task=rf.reconstruct())

    field = encoding(
        rows=[[1.0, None], [2.0]],
        schema=schema,
        strata=Strata.train,
    )
    embedder = Embedder(schema=schema, address=ADDRESS)
    decoder = Decoder(schema=schema, address=ADDRESS)
    module = TrackingModule(schema=schema, embedder=embedder, decoder=decoder)

    prediction = Prediction(
        address=ADDRESS,
        payload=TensorDict(
            {
                TensorKey.state: torch.zeros(*field.state.shape, len(State)),
                TensorKey.content: torch.zeros(*field.content.shape, 1),
                "scaled": torch.zeros(*field.content.shape, 1),
            },
            batch_size=field.batch_size,
        ),
    )

    loss(module=module, prediction=prediction, batch=field, strata=Strata.train)

    expected_counts = torch.ones(len(State), dtype=torch.int64)
    assert torch.equal(embedder.counter.counts, expected_counts)


@pytest.mark.integration
@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_number_evaluation_metrics_count_valued_targets_across_unequal_batches(batch_size, tmp_path):
    model = rf.Model(preset="small", d_model=8, target=rf.Number(predict=True))
    decoder = model.nodes["/target"].decoder
    with torch.no_grad():
        decoder.regression.weight.zero_()
        decoder.regression.bias.zero_()
    rows = pa.table({"target": pa.array([3.0, 4.0, None], type=pa.float32())})
    data = rf.ArrowDataModule(model, validate=rows)
    values = model.validate(
        data,
        batch_size=batch_size,
        accelerator="cpu",
        devices=1,
        precision="32-true",
        enable_progress_bar=False,
        default_root_dir=tmp_path,
    )[0]
    assert values[".target/validate.mae.content"] == pytest.approx(3.5)
    assert values[".target/validate.rmse.content"] == pytest.approx((25 / 2) ** 0.5)


def test_number_null_targets_train_state_without_fabricating_numeric_errors():
    schema = build_schema(task=rf.reconstruct())
    field = encoding(rows=[[None]], schema=schema, strata=Strata.train)
    embedder = Embedder(schema=schema, address=ADDRESS)
    decoder = Decoder(schema=schema, address=ADDRESS)
    module = TrackingModule(schema=schema, embedder=embedder, decoder=decoder)
    scaled = torch.full((*field.state.shape, 1), math.log1p(100.0), requires_grad=True)
    prediction = Prediction(
        address=ADDRESS,
        payload=TensorDict(
            {
                TensorKey.state: torch.zeros(*field.state.shape, len(State), requires_grad=True),
                TensorKey.content: torch.full((*field.state.shape, 1), 100.0),
                "scaled": scaled,
            },
            batch_size=field.batch_size,
        ),
    )
    value = loss(module=module, prediction=prediction, batch=field, strata=Strata.train)
    assert torch.isfinite(value)
    value.backward()
    assert scaled.grad is not None
    assert torch.count_nonzero(scaled.grad) == 0


def test_number_normalizer_ignores_nonfinite_values_when_updating():
    normalizer = GlobalOnlineNormalizer()
    normalizer.train()
    inputs = torch.tensor([1.0, float("inf"), float("-inf"), float("nan")])
    mask = torch.ones_like(inputs, dtype=torch.bool)

    output = normalizer(inputs=inputs, mask=mask)

    assert torch.isfinite(normalizer.mean).all()
    assert torch.isfinite(normalizer.var).all()
    assert normalizer.count.item() == 1
    assert torch.isfinite(output[0])
    assert torch.isinf(output[1])
    assert torch.isinf(output[2])
    assert torch.isnan(output[3])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.integration)])
@pytest.mark.parametrize("layout", ["flat", "transposed", "scalar", "empty"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_number_normalizer_preserves_masked_values_and_input_gradients_without_updates(
    device: str, layout: str, dtype: torch.dtype
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    # A model-wide cast moves the statistics but keeps them float64; outputs keep the input dtype.
    normalizer = GlobalOnlineNormalizer(epsilon=0.0).to(device=device, dtype=dtype).train()
    assert normalizer.mean.dtype == normalizer.var.dtype == torch.float64
    normalizer.mean.fill_(2.0)
    normalizer.var.fill_(9.0)
    inputs = torch.tensor([8.0, -3.0, float("nan"), float("inf"), float("-inf"), 5.0], device=device, dtype=dtype)
    mask = torch.tensor([True, False, True, True, False, True], device=device)
    expected = torch.tensor([2.0, -3.0, float("nan"), float("inf"), float("-inf"), 1.0], device=device, dtype=dtype)
    slopes = torch.tensor([1 / 3, 1.0, 1.0, 1.0, 1.0, 1 / 3], device=device, dtype=dtype)
    if layout == "transposed":
        inputs, mask, expected, slopes = [value.reshape(2, 3).T for value in (inputs, mask, expected, slopes)]
        assert not inputs.is_contiguous()
    elif layout == "empty":
        inputs, mask, expected, slopes = [value[:0] for value in (inputs, mask, expected, slopes)]
    elif layout == "scalar":
        inputs, mask, expected, slopes = [value[0] for value in (inputs, mask, expected, slopes)]
    original = inputs.clone()
    inputs.requires_grad_()

    output = normalizer(inputs=inputs, mask=mask, update=False)
    weights = torch.arange(1, inputs.numel() + 1, dtype=inputs.dtype, device=device).reshape(inputs.shape)
    (gradient,) = torch.autograd.grad(output, inputs, grad_outputs=weights)

    torch.testing.assert_close(output, expected, equal_nan=True)
    torch.testing.assert_close(inputs, original, equal_nan=True)
    torch.testing.assert_close(gradient, weights * slopes)
    assert torch.isfinite(gradient).all()
    assert normalizer.mean.item() == 2.0
    assert normalizer.var.item() == 9.0
    assert normalizer.count.item() == 0


def test_number_normalizer_learns_precomputed_finite_moments():
    normalizer = GlobalOnlineNormalizer()
    observation = moments(torch.tensor([1.0, 3.0, float("nan"), float("inf")]))

    normalizer.learn(observation)

    assert normalizer.count.item() == 2
    assert normalizer.mean.item() == pytest.approx(2.0)
    assert normalizer.var.item() == pytest.approx(1.0)


@pytest.mark.parametrize("values", [[1.0, 3.0], [], [float("nan"), float("inf")]])
def test_number_moments_keep_float64_statistics_and_int64_counts(values):
    observation = moments(torch.tensor(values, dtype=torch.float64))
    assert observation["count"].dtype == torch.int64
    assert observation["mean"].dtype == observation["var"].dtype == torch.float64
    assert observation.batch_size == torch.Size([])
    assert all(torch.isfinite(observation[key]).all() for key in ("count", "mean", "var"))


def test_number_float64_variance_preserves_small_differences_at_large_offsets():
    values = torch.tensor([1_000_000.0, 1_000_002.0, 1_000_004.0, 1_000_006.0])
    normalizer = GlobalOnlineNormalizer()
    normalizer.learn(moments(values[:2]))
    normalizer.learn(moments(values[2:]))
    assert normalizer.mean.item() == 1_000_003.0
    assert normalizer.var.item() == pytest.approx(5.0)
    assert normalizer.count.item() == 4
    assert normalizer.mean.dtype == normalizer.var.dtype == torch.float64


def test_number_constant_large_values_do_not_overflow_squared_sums():
    normalizer = GlobalOnlineNormalizer()
    normalizer.update(torch.full((4,), 1e30))
    assert torch.isfinite(normalizer.mean).all()
    assert normalizer.var.item() == 0.0


def test_number_observes_large_integers_in_float64():
    configured = rf.Model(preset="small", amount=rf.Number, d_model=8, batch_size=2)
    records = pa.table({"amount": [16_777_217, 16_777_219]})
    datamodule = rf.ArrowDataModule(configured, train=records, shuffle=False)
    encoded = next(iter(datamodule.train_dataloader()))
    observation = encoded.observations["/amount"][TensorKey.content]
    assert observation["mean"].dtype == torch.float64
    assert observation["count"].dtype == torch.int64
    assert observation["mean"].item() == records["amount"].to_numpy().astype("float64").mean().item()


def test_number_embedder_clamps_unsafe_fourier_inputs_and_warns():
    schema = build_schema()
    embedder = Embedder(schema=schema, address=ADDRESS)
    bound = embedder.max_fourier_input.detach()
    content = torch.stack(
        [
            bound.mul(2),
            bound.mul(-3),
            torch.tensor(float("inf")),
            torch.tensor(float("nan")),
            bound.mul(4),
        ]
    )
    state = torch.tensor(
        [
            State.valued,
            State.valued,
            State.valued,
            State.valued,
            State.padded,
        ],
        dtype=torch.int64,
    )
    records = BufferingHandler(capacity=10)
    records.setLevel("WARNING")
    logger.logger.addHandler(records)

    try:
        clamped = embedder.clamp(content=content, state=state)
    finally:
        logger.logger.removeHandler(records)

    events = [getattr(record, CONTEXT) for record in records.buffer]
    messages = [record.getMessage() for record in records.buffer]

    assert torch.isfinite(clamped).all()
    assert torch.allclose(clamped[:3], torch.stack([bound, -bound, bound]))
    assert clamped[3].item() == 0.0
    assert clamped[4].item() == bound.item()
    assert any("number Fourier inputs exceed safe range" in message for message in messages)
    assert any(
        event.get("component") == "encoding"
        and event.get("field_type") == "number"
        and event.get("address") == ADDRESS
        and event.get("count") == 5
        and event.get("valued_count") == 4
        and event.get("nonfinite_count") == 2
        for event in events
    )


def test_number_embedder_outputs_finite_payload_for_extreme_outliers():
    schema = build_schema()
    field = encoding(
        rows=[[1.0, 2.0]],
        schema=schema,
        strata=Strata.train,
    )
    field.content[0, 0, 0] = float("inf")

    embedder = Embedder(schema=schema, address=ADDRESS)
    embedder.train()
    parcel = embedder.embed(field)

    for normalizer in embedder.normalizers.values():
        assert torch.isfinite(normalizer.mean).all()
        assert torch.isfinite(normalizer.var).all()
    assert torch.isfinite(parcel.payload).all()


def test_number_write_emits_flat_arrow_content():
    schema = build_schema()
    state_logits = torch.zeros(2, 1, len(State))
    state_logits[0, 0, State.valued.value] = 10.0
    state_logits[1, 0, State.null.value] = 10.0
    prediction = Prediction(
        address=ADDRESS,
        payload=TensorDict(
            {
                TensorKey.state: state_logits,
                TensorKey.content: torch.tensor([[[1.5]], [[2.5]]]),
            },
            batch_size=[2],
        ),
    )

    module = SimpleNamespace(schema=schema)
    datatype = output_type(module, ADDRESS)
    output = write(module=module, prediction=prediction, datatype=datatype)

    assert output.type == datatype
    assert output.field(TensorKey.content.name).to_pylist() == [1.5, 2.5]


def log_model(**options) -> rf.Model:
    return rf.Model(preset="small", d_model=8, batch_size=2, amount=rf.Number(**options))


def log_prediction(field, scaled: torch.Tensor) -> Prediction:
    """A decoder-shaped payload: source-unit content plus the log-unit lane the loss reads."""
    state = torch.full((*field.state.shape, len(State)), -50.0)
    state[..., State.valued.value] = 50.0
    content = scaled.sign() * scaled.abs().expm1()
    return Prediction(
        address=rf.Address("amount"),
        payload=TensorDict(
            {TensorKey.state: state, TensorKey.content: content, "scaled": scaled}, batch_size=field.batch_size
        ),
    )


@pytest.mark.parametrize("mask", [False, True], ids=["input", "target"])
def test_number_values_stay_in_source_units_and_the_readout_learns_the_log_scale(mask):
    model = log_model(predict=mask)
    table = arrow_table([{"amount": 0.0}, {"amount": 99.0}, {"amount": -99.0}])

    field = model.encode(table, strata="train")[rf.Address("amount")]

    source = torch.tensor([0.0, 99.0, -99.0], dtype=torch.float64)
    torch.testing.assert_close((field.targets[TensorKey.content] if mask else field.content).flatten(), source)
    stats = rf.Number.normalization(model, "amount")
    assert stats["count"] == 3 and stats["mean"] == pytest.approx(0.0, abs=1e-6)
    assert stats["std"] == pytest.approx(math.sqrt(2 * 99.0**2 / 3), rel=1e-4)
    assert model.schema.requests[rf.Address("amount")].log is True
    if mask:
        decoder = model.nodes[rf.Address("amount")].decoder
        assert decoder.normalizer.count.item() == 3
        assert decoder.normalizer.var.item() == pytest.approx(2 * math.log1p(99.0) ** 2 / 3, rel=1e-5)


def test_number_mse_and_huber_train_in_source_units():
    assert rf.Number(objective="mse").log is False and rf.Number(objective="huber").log is False
    model = rf.Model(preset="small", d_model=8, batch_size=2, amount=rf.Number(objective="mse", predict=True))
    decoder = model.nodes[rf.Address("amount")].decoder
    assert decoder.log is False
    with torch.no_grad():
        decoder.regression.weight.zero_()
        decoder.regression.bias.zero_()
        decoder.normalizer.mean.fill_(10.0)

    payload = decoder.decode(torch.zeros(3, model.schema.d_model))

    torch.testing.assert_close(payload[TensorKey.content].flatten(), torch.full((3,), 10.0, dtype=torch.float64))
    torch.testing.assert_close(payload["scaled"].flatten(), torch.full((3,), 10.0, dtype=torch.float64))


def test_number_readout_starts_at_the_training_mean():
    model = log_model(predict=True)
    model.encode(arrow_table([{"amount": 99.0}, {"amount": 99.0}]), strata="train")
    decoder = model.nodes[rf.Address("amount")].decoder
    with torch.no_grad():
        decoder.regression.weight.zero_()
        decoder.regression.bias.zero_()

    payload = decoder.decode(torch.zeros(2, model.schema.d_model))

    assert decoder.normalizer.mean.item() == pytest.approx(math.log1p(99.0), rel=1e-6)
    torch.testing.assert_close(
        payload[TensorKey.content].flatten(), torch.full((2,), 99.0, dtype=torch.float64), rtol=1e-5, atol=1e-3
    )


def test_number_mae_loss_adds_the_source_unit_error(monkeypatch):
    model = log_model(predict=True)
    field = model.encode(arrow_table([{"amount": 9.0}, {"amount": 99.0}]), strata="train")[rf.Address("amount")]
    tracked = {}
    monkeypatch.setattr(model, "track", lambda names, value: tracked.__setitem__(names[-2:], value) or value)
    # The first row is exact; the second overshoots by one log unit, inside the bounded source-unit term.
    predicted = log_prediction(field, torch.tensor([[math.log1p(9.0)], [math.log1p(99.0) + 1.0]]))

    rf.LEAF_TYPES["number"].loss(model, predicted, field, rf.Strata.train)

    decoder = model.nodes[rf.Address("amount")].decoder
    std = decoder.normalizer.scale.item()
    raw = model.nodes[rf.Address("amount")].embedder.normalizers["raw"]
    raw_std = raw.scale.item()
    expected = (1.0 / std + abs(math.expm1(math.log1p(99.0) + 1.0) - 99.0) / raw_std) / 2
    assert float(tracked[Metric.loss, TensorKey.content]) == pytest.approx(expected, rel=1e-4)
    assert float(tracked[Metric.mae, TensorKey.content]) == pytest.approx(
        abs(math.expm1(math.log1p(99.0) + 1.0) - 99.0) / 2, rel=1e-4
    )


def test_number_embedder_and_readout_stay_wide_under_autocast():
    schema = build_schema()
    embedder = Embedder(schema=schema, address=ADDRESS).eval()
    field = encoding(rows=[[8.0, 12.0]], schema=schema, strata=Strata.predict)
    model = log_model(predict=True)
    decoder = model.nodes[rf.Address("amount")].decoder

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        parcel = embedder.embed(field)
        payload = decoder.decode(torch.zeros(3, model.schema.d_model))

    assert parcel.payload.dtype == torch.float32
    assert payload["scaled"].dtype == torch.float64 and payload[TensorKey.content].dtype == torch.float64


def test_number_observes_moments_for_both_scales_and_the_readout_scale():
    model = rf.Model(preset="small", d_model=8, batch_size=2, amount=rf.Number)
    table = arrow_table([{"amount": 0.0}, {"amount": 99.0}, {"amount": -99.0}])

    model.encode(table, strata="train")

    embedder = model.nodes[rf.Address("amount")].embedder
    raw, log = embedder.normalizers["raw"], embedder.normalizers["log"]
    assert raw.count.item() == log.count.item() == 3
    assert raw.mean.item() == pytest.approx(0.0, abs=1e-6) and log.mean.item() == pytest.approx(0.0, abs=1e-6)
    assert raw.var.item() == pytest.approx(2 * 99.0**2 / 3, rel=1e-5)
    assert log.var.item() == pytest.approx(2 * math.log1p(99.0) ** 2 / 3, rel=1e-5)
    assert rf.Number.normalization(model, "amount")["variance"] == pytest.approx(raw.var.item(), rel=1e-6)


def test_number_log_lane_embeds_standardized_compressed_values():
    schema = build_schema()
    field = encoding(rows=[[8.0, 12.0]], schema=schema, strata=Strata.predict)
    embedder = Embedder(schema=schema, address=ADDRESS).eval()
    embedder.normalizers["log"].mean.fill_(2.0)
    embedder.normalizers["log"].var.fill_(0.25)

    parcel = embedder.embed(field)

    assert embedder.linear.in_features == 4 * embedder.weights.numel()
    assert parcel.payload[0, 0, 0, -1].item() == pytest.approx((math.log1p(8.0) - 2.0) / 0.5, abs=1e-3)
    assert parcel.payload[0, 0, 1, -1].item() == pytest.approx((math.log1p(12.0) - 2.0) / 0.5, abs=1e-3)


def test_number_rejects_more_lanes_than_model_width():
    schema = rf.Schema.from_tree(
        amount=rf.Number, d_model=1, mixer=None, n_heads=2, attention=False, reduction=rf.Mean()
    )
    with pytest.raises(ValueError, match="one payload channel per lane"):
        Embedder(schema=schema, address="/amount")


def test_number_jitter_perturbs_the_source_value_once_for_every_lane(monkeypatch: pytest.MonkeyPatch):
    schema = build_schema(jitter=3.0)
    embedder = ranked(Embedder(schema=schema, address=ADDRESS))
    embedder.normalizers["raw"].mean.fill_(10.0)
    embedder.normalizers["raw"].var.fill_(4.0)
    field = encoding(rows=[[14.0]], schema=schema, strata=Strata.train)
    calls: list[torch.Tensor] = []

    def add_three(content: torch.Tensor, eligible: torch.Tensor, knots: torch.Tensor, amount: float) -> torch.Tensor:
        calls.append(content.clone())
        return content + eligible.to(dtype=content.dtype).mul(3.0)

    monkeypatch.setattr(copula, "perturb", add_three)
    embedder.train()
    parcel = embedder.embed(field)

    # One perturbation in source units (14 -> 17) feeds both lanes.
    assert len(calls) == 1 and calls[0].item() == pytest.approx(14.0, abs=1e-5)
    assert parcel.payload[0, 0, 0, -2].item() == pytest.approx(3.5, abs=1e-4)
    assert parcel.payload[0, 0, 0, -1].item() == pytest.approx(math.log1p(17.0), abs=1e-3)


def test_number_log_scale_metrics_and_output_return_to_source_units(monkeypatch):
    model = log_model(predict=True)
    field = model.encode(arrow_table([{"amount": 99.0}, {"amount": 9.0}]), strata="train")[rf.Address("amount")]
    tracked = {}
    monkeypatch.setattr(model, "track", lambda names, value: tracked.__setitem__(names[-2:], value) or value)
    predicted = log_prediction(field, torch.tensor([[math.log1p(199.0)], [math.log1p(9.0)]]))

    rf.LEAF_TYPES["number"].loss(model, predicted, field, rf.Strata.train)

    assert float(tracked[Metric.mae, TensorKey.content]) == pytest.approx(50.0, rel=1e-4)
    output = rf.LEAF_TYPES["number"].write(
        model, predicted, rf.LEAF_TYPES["number"].output(model, rf.Address("amount"))
    )
    assert output.field("content").to_pylist() == pytest.approx([199.0, 9.0], rel=1e-5)


def test_number_decoder_emits_source_units_and_a_training_scale_lane():
    model = log_model(predict=True)
    decoder = model.nodes[rf.Address("amount")].decoder
    with torch.no_grad():
        decoder.regression.weight.zero_()
        decoder.regression.bias.zero_()
        decoder.normalizer.mean.fill_(math.log1p(99.0))
        decoder.normalizer.var.fill_(0.0)

    payload = decoder.decode(torch.zeros(3, model.schema.d_model))

    torch.testing.assert_close(
        payload[TensorKey.content].flatten(), torch.full((3,), 99.0, dtype=torch.float64), rtol=1e-5, atol=1e-3
    )
    torch.testing.assert_close(payload["scaled"].flatten(), torch.full((3,), math.log1p(99.0), dtype=torch.float64))
    assert not payload[TensorKey.content].requires_grad and payload["scaled"].requires_grad


def test_number_nan_tensorizes_as_the_other_state():
    model = log_model(predict=False)
    rows = arrow_table([{"amount": 9.0}, {"amount": float("nan")}, {"amount": None}, {"amount": float("inf")}])
    field = model.encode(rows, strata="train")[rf.Address("amount")]

    assert field.state.flatten().tolist() == [State.valued, State.other, State.null, State.valued]
    assert field.content.dtype == torch.float64
    assert field.content.flatten().tolist() == [9.0, 0.0, 0.0, math.inf]


def test_number_nan_and_infinite_targets_are_not_regressed(monkeypatch):
    model = log_model(predict=True)
    rows = arrow_table([{"amount": 9.0}, {"amount": 99.0}, {"amount": float("nan")}, {"amount": float("inf")}])
    field = model.encode(rows, strata="train")[rf.Address("amount")]
    assert field.targets[TensorKey.state].flatten().tolist() == [State.valued] * 2 + [State.other, State.valued]
    tracked = {}
    monkeypatch.setattr(model, "track", lambda names, value: tracked.__setitem__(names[-2:], value) or value)
    # Only the exact finite rows are regression targets; the others would otherwise contribute enormous errors.
    scaled = torch.tensor([[math.log1p(9.0)], [math.log1p(99.0)], [50.0], [-50.0]], dtype=torch.float64)
    predicted = log_prediction(field, scaled)

    rf.LEAF_TYPES["number"].loss(model, predicted, field, rf.Strata.train)

    assert float(tracked[Metric.loss, TensorKey.content]) == pytest.approx(0.0, abs=1e-9)
    assert float(tracked[Metric.mae, TensorKey.content]) == pytest.approx(0.0, abs=1e-9)


def test_number_observation_counts_nan_as_other_and_excludes_it_from_moments():
    configured = rf.Model(preset="small", amount=rf.Number, d_model=8, batch_size=3)
    records = pa.table({"amount": pa.array([1.0, float("nan"), 3.0])})
    datamodule = rf.ArrowDataModule(configured, train=records, shuffle=False)
    encoded = next(iter(datamodule.train_dataloader()))
    observation = encoded.observations["/amount"]

    counts = observation[TensorKey.state].tolist()
    assert counts[State.valued] == 2 and counts[State.other] == 1
    assert observation[TensorKey.content]["count"].item() == 2
    assert observation[TensorKey.content]["mean"].item() == pytest.approx(2.0)


def test_number_keeps_float64_source_values_at_large_offsets():
    model = log_model(predict=True)
    rows = arrow_table([{"amount": 1e9 + 3.0}, {"amount": 1e9 + 5.0}])
    field = model.encode(rows, strata="train")[rf.Address("amount")]

    assert field.targets[TensorKey.content].dtype == torch.float64
    assert field.targets[TensorKey.content].flatten().tolist() == [1e9 + 3.0, 1e9 + 5.0]


def test_number_rejects_integers_beyond_float64_exactness():
    model = log_model(predict=False)
    with pytest.raises(ValueError, match=r"number field at '/amount' holds int64 values.*2\^53"):
        model.encode(arrow_table([{"amount": 2**53 + 1}]), strata="train")


def test_number_moments_stay_finite_beyond_float32_range():
    values = torch.tensor([1e20, 3e20, -2e20], dtype=torch.float64)
    observation = moments(values)

    assert torch.isfinite(observation["var"]).all()
    assert observation["var"].item() == pytest.approx(values.var(correction=0).item(), rel=1e-12)


def test_number_scale_floor_is_relative_to_the_mean():
    constant = GlobalOnlineNormalizer()
    constant.learn(moments(torch.tensor([1e6, 1e6, 1e6])))
    assert constant.var.item() == 0.0
    assert constant.scale.item() == pytest.approx(1e-12 * (1e6 + 1))
    assert constant(torch.tensor([1e6]), mask=torch.tensor([True]), update=False).item() == 0.0

    narrow = GlobalOnlineNormalizer()
    narrow.learn(moments(torch.tensor([1e6 - 3.0, 1e6 + 3.0])))
    assert narrow.scale.item() == pytest.approx(3.0)
    assert narrow(torch.tensor([1e6 + 3.0]), mask=torch.tensor([True]), update=False).item() == pytest.approx(1.0)


@pytest.mark.integration
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_number_normalizer_keeps_float32_statistics_on_mps():
    normalizer = GlobalOnlineNormalizer().to("mps")
    assert normalizer.mean.dtype == normalizer.var.dtype == torch.float32
    assert normalizer.mean.device.type == "mps"

    normalizer.learn(moments(torch.tensor([1.0, 3.0], dtype=torch.float64)))

    assert normalizer.count.item() == 2
    assert normalizer.mean.item() == pytest.approx(2.0)


HURDLE = rf.Address("/", "amount")
SENTINELS = pa.table({"amount": [5.0, -1.0, None, 7.0]})


def hurdled(**options) -> rf.Model:
    return rf.Model(preset="small", d_model=8, amount=rf.Number(**{"hurdle": -1, **options}))


def named(name: str):
    return lambda node: getattr(node, "name", None) == name


def logged(action) -> list[str]:
    """Return the hurdle warnings logged while ``action`` runs."""
    records = BufferingHandler(capacity=100)
    records.setLevel("WARNING")
    logger.logger.addHandler(records)
    try:
        action()
    finally:
        logger.logger.removeHandler(records)
    return [record.getMessage() for record in records.buffer if "hurdle=" in record.getMessage()]


def leaf(checkpoint: dict, name: str) -> dict:
    return next(entry for entry in checkpoint["schema"]["fields"]["fields"] if entry["name"] == name)


@pytest.mark.parametrize("strata", [Strata.train, Strata.predict])
def test_number_hurdle_reads_sentinels_as_null_in_every_stratum(strata):
    field = hurdled().encode(SENTINELS, strata=strata)[HURDLE]

    assert field.state.flatten().tolist() == [State.valued, State.null, State.null, State.valued]
    assert field.content.flatten().tolist() == [5.0, 0.0, 0.0, 7.0]


def test_number_hurdle_sentinels_reach_the_counter_as_nulls():
    schema = rf.Schema.from_tree(d_model=8, n_heads=2, amount=rf.Number(hurdle=-1))
    sources = coalesce(SENTINELS, schema=schema, strata=Strata.train).fields[HURDLE]

    _, observation, _ = Encoding.new(sources, schema=schema, context=Context())

    counts = cast(TensorDict, observation)[TensorKey.state].tolist()
    assert counts[State.null] == 2
    assert counts[State.valued] == 2


def test_number_hurdle_sentinels_are_excluded_from_normalization():
    plain = rf.Model(preset="small", d_model=8, amount=rf.Number)
    plain.encode(SENTINELS, strata=Strata.train)
    model = hurdled()
    model.encode(SENTINELS, strata=Strata.train)

    statistics = rf.Number.normalization(model, HURDLE)
    assert statistics["count"] == 2
    assert statistics["mean"] == pytest.approx(6.0)
    assert rf.Number.normalization(plain, HURDLE)["count"] == 3


def test_number_hurdle_matches_a_dictionary_encoded_column():
    table = pa.table({"amount": pa.array([5.0, -1.0, None, 7.0]).dictionary_encode()})
    field = hurdled().encode(table, strata=Strata.train)[HURDLE]

    assert field.state.flatten().tolist() == [State.valued, State.null, State.null, State.valued]
    assert field.content.flatten().tolist() == [5.0, 0.0, 0.0, 7.0]


def test_number_hurdle_tuple_matches_every_sentinel():
    table = pa.table({"amount": [5, -1, 999, 7]})
    field = hurdled(hurdle=(-1, 999)).encode(table)[HURDLE]

    assert field.state.flatten().tolist() == [State.valued, State.null, State.null, State.valued]


def test_number_hurdle_absent_from_the_data_changes_nothing():
    table = pa.table({"amount": [5.0, 6.0, None]})
    plain = rf.Model(preset="small", d_model=8, amount=rf.Number).encode(table)[HURDLE]
    screened = hurdled().encode(table)[HURDLE]

    assert torch.equal(screened.state, plain.state)
    assert torch.equal(screened.content, plain.content)


def test_number_without_hurdle_keeps_negative_values_valued():
    assert rf.Number().hurdle is None
    field = rf.Model(preset="small", d_model=8, amount=rf.Number).encode(pa.table({"amount": [-1.0]}))[HURDLE]
    assert field.state.flatten().tolist() == [State.valued]


@pytest.mark.parametrize(
    "value", [math.inf, -math.inf, math.nan, True, (), "x"], ids=["inf", "-inf", "nan", "bool", "empty", "string"]
)
def test_number_hurdle_rejects_values_that_cannot_be_sentinels(value):
    with pytest.raises(pydantic.ValidationError, match="Number hurdle"):
        rf.Number(hurdle=value)


def test_number_hurdle_with_nullable_false_is_rejected_at_construction():
    with pytest.raises(pydantic.ValidationError, match=r"Number sets hurdle=-1 and nullable=False"):
        rf.Number(hurdle=-1, nullable=False)


def test_number_hurdle_with_nullable_false_is_rejected_from_yaml(tmp_path: Path):
    path = tmp_path / "model.yaml"
    declaration = {"type": "number", "hurdle": -1, "nullable": False}
    path.write_text(yaml.safe_dump({"preset": "small", "d_model": 8, "fields": {"amount": declaration}}))

    with pytest.raises(ValueError, match=r"Number sets hurdle=-1 and nullable=False"):
        rf.Model.from_yaml(path)


def test_number_hurdle_with_nullable_false_is_rejected_from_a_checkpoint(tmp_path: Path):
    path = tmp_path / "model.ckpt"
    hurdled().save(path)
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    leaf(checkpoint, "amount")["nullable"] = False
    torch.save(checkpoint, path)

    with pytest.raises(ValueError, match=r"nullable=False"):
        rf.Model.load(path)


@pytest.mark.parametrize("validate", [True, False])
def test_number_update_cannot_forbid_nulls_on_a_hurdle_field(validate: bool):
    model = hurdled()

    with pytest.raises(ValueError, match=r"Number sets hurdle=-1 and nullable=False"):
        model.update(named("amount"), validate=validate, nullable=False)

    assert model.schema.requests[HURDLE].nullable is True
    assert model.encode(SENTINELS)[HURDLE].state.flatten().tolist()[1] == State.null


@pytest.mark.parametrize("validate", [True, False])
def test_number_update_cannot_add_a_hurdle_to_a_field_that_forbids_nulls(validate: bool):
    model = rf.Model(preset="small", d_model=8, amount=rf.Number(nullable=False))

    with pytest.raises(ValueError, match=r"Number sets hurdle=-1 and nullable=False"):
        model.update(named("amount"), validate=validate, hurdle=-1)

    assert model.schema.requests[HURDLE].hurdle is None


def test_number_override_cannot_forbid_nulls_on_a_hurdle_field():
    model = hurdled()

    with pytest.raises(ValueError, match=r"nullable=False"):
        with model.override(named("amount"), validate=False, nullable=False):
            pytest.fail("override entered with a hurdle on a field that forbids nulls")

    assert model.schema.requests[HURDLE].nullable is True


def test_number_extend_cannot_add_a_hurdle_field_that_forbids_nulls():
    model = rf.Model(preset="small", d_model=8, amount=rf.Number)

    with pytest.raises(ValueError, match=r"nullable=False"):
        model.extend(lambda node: node.address == "/", risk=rf.Number(hurdle=-1, nullable=False))

    assert rf.Address("/", "risk") not in model.schema.requests


@pytest.mark.parametrize("value", [-1, (-1, 999.5)], ids=["single", "tuple"])
def test_number_hurdle_round_trips_through_schema_yaml_and_checkpoint(value, tmp_path: Path):
    model = hurdled(hurdle=value)

    schema = Schema.model_validate_json(model.schema.model_dump_json(round_trip=True))
    assert schema.requests[HURDLE].hurdle == value

    declaration = model.schema.requests[HURDLE].model_dump(mode="json", exclude={"name"})
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"preset": "small", "d_model": 8, "fields": {"amount": declaration}}))
    assert rf.Model.from_yaml(path).schema.requests[HURDLE].hurdle == value

    checkpoint = tmp_path / "model.ckpt"
    model.save(checkpoint)
    restored = rf.Model.load(checkpoint)
    assert restored.schema.requests[HURDLE].hurdle == value
    assert torch.equal(restored.encode(SENTINELS)[HURDLE].state, model.encode(SENTINELS)[HURDLE].state)


def test_number_checkpoint_saved_before_hurdle_existed_still_loads(tmp_path: Path):
    model = rf.Model(preset="small", d_model=8, amount=rf.Number)
    model.encode(SENTINELS, strata=Strata.train)
    path = tmp_path / "model.ckpt"
    model.save(path)
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    assert leaf(checkpoint, "amount").pop("hurdle") is None
    torch.save(checkpoint, path)

    restored = rf.Model.load(path)

    assert restored.schema.requests[HURDLE].hurdle is None
    assert rf.Number.normalization(restored, HURDLE) == rf.Number.normalization(model, HURDLE)
    assert restored.encode(SENTINELS)[HURDLE].state.flatten().tolist()[1] == State.valued


def test_number_hurdle_warns_once_when_the_model_is_built():
    messages = logged(hurdled)

    assert messages == [
        "leaf type 'number' field 'amount' reads values equal to -1 as null (hurdle=-1); "
        "they are excluded from statistics and answers and predicted as the null state."
    ]
    assert logged(lambda: rf.Model(preset="small", d_model=8, amount=rf.Number)) == []


def test_number_hurdle_warning_follows_its_own_field_only(tmp_path: Path):
    expected = [
        "leaf type 'number' field 'amount' reads values equal to -1 as null (hurdle=-1); "
        "they are excluded from statistics and answers and predicted as the null state."
    ]
    model = None

    def build():
        nonlocal model
        model = rf.Model(preset="small", d_model=8, amount=rf.Number(hurdle=-1), plain=rf.Number)

    def rejected():
        with pytest.raises(ValueError, match="nullable=False"):
            built.update(named("amount"), nullable=False)

    assert logged(lambda: rf.Number(hurdle=-1)) == []
    assert logged(build) == expected
    built = cast(rf.Model, model)
    assert logged(lambda: built.update(named("plain"), n_bands=4)) == []
    assert logged(lambda: built.extend(lambda node: node.address == "/", risk=rf.Number)) == []
    assert logged(lambda: built.delete(named("risk"))) == []
    assert logged(lambda: built.reset(named("plain"))) == []
    assert logged(rejected) == []
    assert logged(lambda: built.update(named("amount"), n_bands=4)) == expected
    path = tmp_path / "model.ckpt"
    built.save(path)
    assert logged(lambda: rf.Model.load(path)) == expected


@pytest.fixture
def numeric_leaf():
    """Build test-local third-party Numeric leaf types that reuse Number's components."""
    created: list[str] = []

    def build(sentinels: object | None) -> type[Numeric]:
        leaf_type = LeafType(
            f"measure_{uuid.uuid4().hex[:8]}",
            types=(int | float,),
            callbacks=LEAF_TYPES["number"].callback_factories,
        )
        created.append(leaf_type.name)

        class Request(Numeric):
            type: str = leaf_type.name

        class Screened(Request):
            # A subclass opts into screening by overriding the protocol method.
            def sentinels(self) -> object | None:
                return sentinels

        constructor = Request if sentinels is None else Screened
        leaf_type.register(Component.Request, constructor)
        for role, component in LEAF_TYPES["number"].components.items():
            if role != Component.Request:
                leaf_type.register(role, component)
        return constructor

    try:
        yield build
    finally:
        for name in created:
            LEAF_TYPES.pop(name, None)


def test_numeric_subclass_without_sentinels_is_never_screened(numeric_leaf):
    Request = numeric_leaf(None)
    model = None

    def build():
        nonlocal model
        model = rf.Model(preset="small", d_model=8, amount=Request())

    assert logged(build) == []
    field = cast(rf.Model, model).encode(SENTINELS, strata=Strata.train)[HURDLE]
    assert field.state.flatten().tolist() == [State.valued, State.valued, State.null, State.valued]
    assert field.content.flatten().tolist() == [5.0, -1.0, 0.0, 7.0]


def test_numeric_subclass_overriding_sentinels_is_screened_and_warned(numeric_leaf):
    Request = numeric_leaf(-1)
    model = None

    def build():
        nonlocal model
        model = rf.Model(preset="small", d_model=8, amount=Request())

    messages = logged(build)
    assert messages == [
        f"leaf type '{Request().type}' field 'amount' reads values equal to -1 as null (hurdle=-1); "
        "they are excluded from statistics and answers and predicted as the null state."
    ]
    field = cast(rf.Model, model).encode(SENTINELS, strata=Strata.train)[HURDLE]
    assert field.state.flatten().tolist() == [State.valued, State.null, State.null, State.valued]
    assert field.content.flatten().tolist() == [5.0, 0.0, 0.0, 7.0]


@pytest.mark.integration
def test_number_hurdle_trains_one_batch_and_predicts():
    torch.manual_seed(7)
    model = rf.Model(preset="small", d_model=8, amount=rf.Number(hurdle=-1), label=rf.Number(predict=True))
    table = pa.table({"amount": [5.0, -1.0, 3.0, -1.0], "label": [1.0, 2.0, 3.0, 4.0]})
    data = rf.ArrowDataModule(
        model=model, train=table, validate=table, num_workers=0, persistent_workers=False, pin_memory=False
    )

    model.fit(
        data,
        batch_size=4,
        early_stopping=False,
        rollback=False,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        precision="32-true",
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )

    # Exactly two values reach the statistics: ArrowDataModule rebatches the four rows into one batch of
    # batch_size=4 (data/modules/arrow.py rebatch), that one training batch's observation is learned once
    # (model/runtime.py step -> learn), observe keeps only valued values, validation and prediction carry no
    # observations, and fit without a preset adds no averaging callback (model/root.py fit).
    assert rf.Number.normalization(model, HURDLE)["count"] == 2
    predicted = model.predict(table.drop(["label"]))
    assert len(predicted) == 4


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (math.inf, "cannot contain an infinite value"),
        (-math.inf, "cannot contain an infinite value"),
        (math.nan, "cannot contain NaN"),
        (True, "cannot contain a boolean"),
        ((), "must list at least one sentinel"),
        ([-1], "must be stored as a tuple, got the list [-1]"),
        ("x", "got the string 'x'"),
    ],
    ids=["inf", "-inf", "nan", "bool", "empty", "list", "string"],
)
def test_number_update_without_validation_still_rejects_invalid_hurdles(value, shown, tmp_path: Path):
    model = hurdled()

    with pytest.raises(ValueError) as raised:
        model.update(named("amount"), validate=False, hurdle=value)

    assert str(raised.value).startswith("Number hurdle") and shown in str(raised.value)
    assert model.schema.requests[HURDLE].hurdle == -1
    assert model.encode(SENTINELS)[HURDLE].state.flatten().tolist()[1] == State.null
    path = tmp_path / "model.ckpt"
    model.save(path)
    assert rf.Model.load(path).schema.requests[HURDLE].hurdle == -1


@pytest.mark.parametrize("value", [-1, (-1, 999)], ids=["single", "tuple"])
def test_number_update_without_validation_accepts_valid_hurdles(value):
    model = rf.Model(preset="small", d_model=8, amount=rf.Number)

    model.update(named("amount"), validate=False, hurdle=value)

    assert model.schema.requests[HURDLE].hurdle == value
    assert model.encode(SENTINELS)[HURDLE].state.flatten().tolist()[1] == State.null
