import pydantic
import pytest
import torch

import relflow as rf
from relflow.leaves.shared import jitter


def test_jitter_is_a_float_option_without_a_configuration_class():
    assert not hasattr(rf, "Jitter")
    assert rf.Number().jitter == 0.0
    assert rf.Number(jitter=0.1).jitter == 0.1
    assert rf.Vector(n_dim=2, jitter=1).jitter == 1.0


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True, False, "0.1x", {"add": 0.1}])
def test_jitter_rejects_values_that_are_not_finite_nonnegative_numbers(value: object):
    with pytest.raises(pydantic.ValidationError, match="jitter"):
        rf.Number(jitter=value)


def test_perturb_adds_triangular_noise_bounded_by_the_amount(monkeypatch: pytest.MonkeyPatch):
    inputs = torch.tensor([2.0, 4.0])
    draws = iter((torch.full_like(inputs, 0.75), torch.full_like(inputs, 0.25)))

    monkeypatch.setattr(torch, "rand_like", lambda reference, *args, **kwargs: next(draws))

    output = jitter.perturb(inputs, torch.ones_like(inputs, dtype=torch.bool), 2.0)

    assert torch.allclose(output, torch.tensor([3.0, 5.0]))
    with pytest.raises(StopIteration):
        next(draws)


def test_perturb_changes_only_selected_values(monkeypatch: pytest.MonkeyPatch):
    inputs = torch.tensor([2.0, 4.0, 6.0])
    draws = iter((torch.ones(1), torch.zeros(1)))

    monkeypatch.setattr(torch, "rand_like", lambda values: next(draws).to(values))

    output = jitter.perturb(inputs, torch.tensor([True, False, False]), 0.5)

    assert output[1:].equal(inputs[1:])
    assert output[0] == 2.5


def test_zero_amount_does_not_advance_rng():
    inputs = torch.tensor([2.0, 4.0])
    before = torch.random.get_rng_state().clone()

    output = jitter.perturb(inputs, torch.ones_like(inputs, dtype=torch.bool), 0.0)

    assert output is inputs
    assert torch.equal(torch.random.get_rng_state(), before)


def test_perturb_stays_within_the_amount():
    torch.manual_seed(0)
    inputs = torch.zeros(10_000)

    output = jitter.perturb(inputs, torch.ones_like(inputs, dtype=torch.bool), 0.3)

    assert output.abs().max() <= 0.3
    assert output.abs().max() > 0.25
