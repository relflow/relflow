import pytest
import torch

import relflow as rf
from relflow.architecture.convolution import ConvMixer, padding


def reach(mixer: ConvMixer, *, length: int, at: int) -> tuple[int, int]:
    """First and last row whose input changes the output at one row."""
    torch.manual_seed(0)
    tokens = torch.randn(1, length, 8, requires_grad=True)
    mixer(tokens, present=None, positions=None, steps=None, packing=None)[:, at].sum().backward()
    touched = (tokens.grad.abs().sum(dim=-1)[0] > 0).nonzero().flatten()
    return int(touched.min()), int(touched.max())


@pytest.mark.parametrize("n_blocks", [1, 2, 6])
def test_bidirectional_receptive_field_is_four_times_depth_dilation(n_blocks):
    side = 2 * (2**n_blocks - 1)
    centre = side + 3
    mixer = ConvMixer(width=8, n_blocks=n_blocks, direction=rf.Direction.bidirectional)
    assert reach(mixer, length=2 * centre + 1, at=centre) == (centre - side, centre + side)


@pytest.mark.parametrize("n_blocks", [1, 3])
def test_causal_conv_sees_only_past_rows(n_blocks):
    back = 4 * (2**n_blocks - 1)
    at = back + 3
    mixer = ConvMixer(width=8, n_blocks=n_blocks, direction=rf.Direction.causal)
    assert reach(mixer, length=at + 10, at=at) == (at - back, at)


def test_missing_rows_are_zero_and_do_not_leak():
    torch.manual_seed(2)
    mixer = ConvMixer(width=8, n_blocks=2, direction=rf.Direction.bidirectional)
    present = torch.ones(1, 9, dtype=torch.bool)
    present[0, 3] = False
    tokens = torch.randn(1, 9, 8)
    changed = tokens.clone()
    changed[0, 3] = torch.randn(8)
    kwargs = {"present": present, "positions": None, "steps": None, "packing": None}
    output = mixer(tokens, **kwargs)
    assert not output[0, 3].any()
    assert torch.equal(output, mixer(changed, **kwargs))


def test_every_direction_has_a_padding():
    assert set(padding) == set(rf.Direction)
