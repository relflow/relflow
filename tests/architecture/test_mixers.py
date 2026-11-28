import typing

import torch

import relflow as rf
from relflow.architecture.convolution import ConvMixer
from relflow.architecture.encoder import BranchEncoder, RotaryTransformerEncoderLayer
from relflow.architecture.mixers import TransformerMixer, mixers
from relflow.structs.mixer import Conv, MixerConfig


def test_every_mixer_setting_has_a_builder():
    union = typing.get_args(typing.get_args(MixerConfig)[0])
    assert set(mixers) == set(union)


def test_plain_branch_builds_todays_transformer_stack():
    schema = rf.Schema.from_tree(d_model=16, n_layers=2, n_heads=4, a=rf.Number, b=rf.Number)
    encoder = BranchEncoder(schema=schema, address="/")
    assert type(encoder.encoder) is TransformerMixer and len(encoder.encoder) == 2
    assert all(type(layer) is RotaryTransformerEncoderLayer for layer in encoder.encoder)


def test_attention_none_keeps_both_stacks_empty_under_the_transformer_mixer():
    schema = rf.Schema.from_tree(d_model=16, n_layers=1, n_heads=4, attention=None, a=rf.Number, b=rf.Number)
    encoder = BranchEncoder(schema=schema, address="/")
    assert len(encoder.encoder) == 0 and encoder.coordinate_encoder is None


def test_conv_setting_builds_a_conv_mixer_with_the_branch_direction():
    schema = rf.Schema.from_tree(
        d_model=8,
        n_layers=1,
        n_heads=2,
        events=rf.Branch(
            length=4, grain=rf.Steps(), mixer=Conv(n_blocks=2), direction=rf.Direction.causal, a=rf.Number
        ),
    )
    encoder = BranchEncoder(schema=schema, address=rf.Address("events"))
    assert type(encoder.encoder) is ConvMixer and len(encoder.encoder.blocks) == 2


def test_transformer_mixer_matches_layer_by_layer_application():
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    layers = [RotaryTransformerEncoderLayer(d_model=8, nhead=2, n_kv_heads=2, dropout=0.0) for _ in range(2)]
    mixer = TransformerMixer(layers).eval()
    tokens = torch.randn(3, 5, 8, generator=generator)
    present = torch.rand(3, 5, generator=generator) > 0.3
    expected = tokens
    for layer in layers:
        expected = layer(expected, present=present)
    actual = mixer(tokens, present=present, positions=None, steps=None, packing=None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def causal_stack(*, steps_grain: bool) -> TransformerMixer:
    torch.manual_seed(0)
    schema = rf.Schema.from_tree(
        d_model=8,
        n_layers=3,
        n_heads=2,
        events=rf.Branch(
            length=4,
            n_layers=3,
            grain=rf.Steps() if steps_grain else rf.Leaves(),
            direction=rf.Direction.causal,
            a=rf.Number,
        ),
    )
    stack = BranchEncoder(schema=schema, address=rf.Address("events")).encoder
    assert isinstance(stack, TransformerMixer) and len(stack) == 3
    return stack.eval()


def test_causal_stack_builds_the_visibility_mask_once_for_all_layers(monkeypatch):
    from relflow.architecture import attention

    calls = []
    original = attention.visible
    monkeypatch.setattr(attention, "visible", lambda *args, **kwargs: calls.append(1) or original(*args, **kwargs))
    stack = causal_stack(steps_grain=False)
    tokens = torch.randn(2, 6, 8)
    present = torch.ones(2, 6, dtype=torch.bool)
    stack(tokens, present=present, positions=None, steps=torch.tensor([0, 0, 1, 1, 2, 2]).expand(2, 6), packing=None)
    assert len(calls) == 1


def test_causal_steps_fast_path_matches_the_explicit_mask(monkeypatch):
    from relflow.architecture import attention

    explicit = causal_stack(steps_grain=False)
    fast = causal_stack(steps_grain=True)
    fast.load_state_dict(explicit.state_dict())
    tokens = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(1))
    present = torch.ones(2, 5, dtype=torch.bool)
    kwargs = {"present": present, "positions": None, "steps": torch.arange(5).expand(2, 5), "packing": None}
    expected = explicit(tokens, **kwargs)
    calls = []
    original = attention.visible
    monkeypatch.setattr(attention, "visible", lambda *args, **kw: calls.append(1) or original(*args, **kw))
    actual = fast(tokens, **kwargs)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert not calls
