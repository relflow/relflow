import math

import lightning.pytorch as pl
import numpy as np
import pyarrow as pa
import pydantic
import pytest
import torch

import relflow as rf
from relflow.tensorfields.shared import copula
from relflow.tensorfields.shared.digest import Digest
from relflow.tensorfields.shared.jitter import Jitter

ADD = 0.05
# Affine jitter on a normal field: triangular noise of half-width ADD standard deviations.
AFFINE_SD = ADD / math.sqrt(6)
# Expected |ΔF| for that noise on a normal field: E[φ(Z)] · E|ε| = 1/(2√π) · ADD/3.
NORMAL_RANK_SHIFT = ADD / 3 / (2 * math.sqrt(math.pi))


def knots_for(values: np.ndarray) -> torch.Tensor:
    distribution = copula.Distribution()
    for chunk in np.array_split(values, 8):
        distribution.learn(copula.summarize(torch.from_numpy(chunk)))
    knots = distribution.table(torch.device("cpu"), torch.float64)
    assert knots is not None
    return knots


def jittered(values: np.ndarray, knots: torch.Tensor, jitter: Jitter = Jitter(add=ADD, method="copula")):
    content = torch.from_numpy(values)
    return copula.perturb(content, torch.ones_like(content, dtype=torch.bool), knots, jitter).numpy()


def rank(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(reference), values) / len(reference)


def test__jitter_method__default__is_affine_and_rejects_unknown_methods():
    assert Jitter().method == "affine"
    assert Jitter(add=0.1, method="copula").method == "copula"
    with pytest.raises(pydantic.ValidationError):
        Jitter(method="lognormal")


def test__copula_enabled__configured_method__applies_only_with_noise():
    assert not copula.enabled(Jitter(add=ADD))
    assert copula.enabled(Jitter(add=ADD, method="copula"))
    assert copula.enabled(Jitter(multiply=ADD, method="copula"))
    assert not copula.enabled(Jitter(method="copula"))


def test__copula_perturb__normal_field__matches_affine_jitter():
    torch.manual_seed(0)
    values = np.random.default_rng(0).normal(50.0, 10.0, 200_000)
    moved = jittered(values, knots_for(values))
    delta = moved - values
    central = np.abs(values - 50.0) < 20.0

    assert np.std(delta[central]) == pytest.approx(AFFINE_SD * 10.0, rel=0.1)
    assert np.abs(delta[central]).max() <= ADD * 10.0 * 1.2
    assert abs(np.mean(delta)) < 0.01


def test__copula_perturb__heavy_tail_with_placeholders__moves_values_proportionately():
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    values = np.concatenate([np.exp(rng.normal(8.0, 2.3, 200_000)), np.full(20, 1e12)])
    rng.shuffle(values)
    moved = jittered(values, knots_for(values))
    typical = (values > 100) & (values < 1e6)

    assert moved.min() >= values.min() and moved.max() <= values.max()
    assert np.quantile(np.abs(moved[typical] / values[typical] - 1), 0.99) < 0.5
    shift = np.abs(rank(moved, values) - rank(values, values))
    assert shift.mean() == pytest.approx(NORMAL_RANK_SHIFT, rel=0.25)


def test__copula_perturb__point_mass__stays_put():
    torch.manual_seed(2)
    rng = np.random.default_rng(2)
    values = np.where(rng.random(100_000) < 0.1, 0.0, np.exp(rng.normal(8.0, 2.0, 100_000)))
    moved = jittered(values, knots_for(values))

    assert np.mean(moved[values == 0] == 0) > 0.99
    assert np.mean(moved[values > 0] != values[values > 0]) > 0.99


def test__copula_perturb__out_of_range_or_ineligible__unchanged():
    knots = torch.linspace(0.0, 10.0, copula.KNOTS, dtype=torch.float64)
    content = torch.tensor([-1.0, 5.0, 11.0, 5.0, float("inf"), float("nan")], dtype=torch.float64)
    eligible = torch.tensor([True, True, True, False, True, True])
    torch.manual_seed(3)

    moved = copula.perturb(content, eligible, knots, Jitter(add=ADD, method="copula"))

    assert moved[[0, 2, 3, 4]].tolist() == [-1.0, 11.0, 5.0, float("inf")]
    assert math.isnan(moved[5].item())
    assert moved[1].item() != 5.0 and abs(moved[1].item() - 5.0) < 1.0


def test__copula_distribution__few_values__has_no_table_yet():
    distribution = copula.Distribution()
    distribution.learn(copula.summarize(torch.arange(copula.MIN_COUNT - 1, dtype=torch.float64)))
    assert distribution.table(torch.device("cpu"), torch.float64) is None
    distribution.learn(copula.summarize(torch.tensor([1.0], dtype=torch.float64)))
    table = distribution.table(torch.device("cpu"), torch.float64)
    assert table is not None and table.numel() == copula.KNOTS
    assert table[0].item() == 0.0 and table[-1].item() == copula.MIN_COUNT - 2


def test__copula_summary__matches_a_direct_digest():
    values = np.random.default_rng(4).exponential(3.0, 10_000)
    direct = Digest(copula.COMPRESSION)
    direct.update(pa.array(values))
    summary = copula.summarize(torch.from_numpy(values))

    assert int(summary["weight"].sum()) == direct.count == len(values)
    assert summary["mean"].numpy().tolist() == direct.centroids["mean"].to_pylist()


@pytest.mark.integration
def test__number_copula_jitter__lightning_training__learns_table_and_trains():
    torch.manual_seed(5)
    configured = rf.Model(
        preset="small",
        d_model=16,
        batch_size=64,
        x=rf.Number(jitter=Jitter(add=ADD, method="copula")),
        y=rf.Number(predict=True),
    )
    rng = np.random.default_rng(5)
    x = np.concatenate([np.exp(rng.normal(5.0, 2.0, 190)), np.full(2, 1e12)])
    train = pa.table({"x": x, "y": np.log1p(x)})
    embedder = configured.nodes[rf.Address("x")].embedder
    assert embedder.distribution is not None
    losses: list[torch.Tensor] = []

    class Audit(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            losses.append(outputs["loss"].detach().clone())

    data = rf.ArrowDataModule(
        model=configured,
        train=train,
        validate=train,
        shuffle=False,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    configured.fit(
        data,
        learning_rate=0.01,
        weight_decay=0.0,
        fused=False,
        early_stopping=False,
        rollback=False,
        precision="32-true",
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=3,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[Audit()],
    )

    assert len(losses) == 3 and all(torch.isfinite(loss) for loss in losses)
    assert embedder.distribution.digest.count == len(x)
    table = embedder.distribution.table(torch.device("cpu"), torch.float64)
    assert table is not None
    assert table[0].item() == pytest.approx(x.min()) and table[-1].item() == pytest.approx(x.max())
