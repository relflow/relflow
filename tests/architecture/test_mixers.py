import pydantic
import pytest
import torch

import relflow as rf
from relflow.architecture.convolution import ConvMixer
from relflow.architecture.encoder import BranchEncoder, RotaryTransformerEncoderLayer, TransformerMixer
from relflow.architecture.packed import pack, unpack
from relflow.structs.mixer import Conv


def test_plain_branch_builds_todays_transformer_stack():
    schema = rf.Schema.from_tree(d_model=16, mixer=rf.Transformer(n_layers=2), n_heads=4, a=rf.Number, b=rf.Number)
    encoder = BranchEncoder(schema=schema, address="/")
    assert type(encoder.encoder) is TransformerMixer and len(encoder.encoder) == 2
    assert all(type(layer) is RotaryTransformerEncoderLayer for layer in encoder.encoder)


def test_attention_none_disables_only_the_attention_between_fields():
    schema = rf.Schema.from_tree(d_model=16, n_heads=4, attention=None, a=rf.Number, b=rf.Number)
    encoder = BranchEncoder(schema=schema, address="/")
    assert len(encoder.encoder) == 1 and encoder.coordinate_encoder is None


def test_field_attention_and_the_transformer_mixer_share_heads_independently():
    schema = rf.Schema.from_tree(
        d_model=16, n_heads=4, attention="mqa", mixer=rf.Transformer(attention="gqa"), a=rf.Number, b=rf.Number
    )
    encoder = BranchEncoder(schema=schema, address="/")
    coordinate = encoder.coordinate_encoder
    assert isinstance(coordinate, RotaryTransformerEncoderLayer) and coordinate.attention.n_kv_heads == 1
    assert encoder.encoder[0].attention.n_kv_heads == 2


@pytest.mark.parametrize("fieldwise", [True, False])
def test_mixer_none_keeps_row_attention_but_builds_no_sequence_layers(fieldwise):
    schema = rf.Schema.from_tree(
        d_model=8,
        mixer=rf.Transformer(n_layers=2),
        n_heads=2,
        events=rf.Branch(length=4, fieldwise=fieldwise, mixer=None, a=rf.Number, b=rf.Number),
    )
    encoder = BranchEncoder(schema=schema, address=rf.Address("events"))
    assert type(encoder.encoder) is TransformerMixer and len(encoder.encoder) == 0
    assert encoder.coordinate_encoder is not None


def test_conv_setting_builds_a_conv_mixer_with_the_branch_direction():
    schema = rf.Schema.from_tree(
        d_model=8,
        n_heads=2,
        events=rf.Branch(length=4, fieldwise=False, mixer=Conv(n_blocks=2), direction=rf.Direction.causal, a=rf.Number),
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
    actual = mixer(tokens, present=present, positions=None, packing=None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def causal_stack() -> TransformerMixer:
    torch.manual_seed(0)
    schema = rf.Schema.from_tree(
        d_model=8,
        mixer=rf.Transformer(n_layers=3),
        n_heads=2,
        events=rf.Branch(
            length=4, mixer=rf.Transformer(n_layers=3), fieldwise=False, direction=rf.Direction.causal, a=rf.Number
        ),
    )
    stack = BranchEncoder(schema=schema, address=rf.Address("events")).encoder
    assert isinstance(stack, TransformerMixer) and len(stack) == 3
    return stack.eval()


def test_causal_stack_builds_the_visibility_mask_once_for_all_layers(monkeypatch):
    from relflow.architecture import encoder

    calls = []
    original = encoder.triangle
    monkeypatch.setattr(encoder, "triangle", lambda *args, **kwargs: calls.append(1) or original(*args, **kwargs))
    tokens = torch.randn(2, 6, 8)
    present = torch.ones(2, 6, dtype=torch.bool)
    present[0, 5] = False
    causal_stack()(tokens, present=present, positions=None, packing=None)
    assert len(calls) == 1


def test_causal_stack_matches_between_fast_padded_and_packed_layouts():
    stack = causal_stack()
    tokens = torch.randn(3, 5, 8, generator=torch.Generator().manual_seed(1))
    present = torch.tensor([[True] * 5, [True] * 3 + [False] * 2, [True] * 5])
    tokens = tokens.masked_fill(~present.unsqueeze(-1), 0.0)
    dense = stack(tokens, present=present, positions=None, packing=None)
    values, packing = pack(tokens, present, causal=True)
    packed = unpack(
        stack(values, present=None, positions=None, packing=packing), packing, tokens, present, tuple(stack)
    )
    torch.testing.assert_close(packed[present], dense[present], atol=1e-5, rtol=1e-5)
    fast = stack(tokens[[0]], present=None, positions=None, packing=None)
    torch.testing.assert_close(fast, dense[[0]], atol=1e-5, rtol=1e-5)


def test_transformer_heads_default_to_the_branch_and_override_only_the_mixer():
    schema = rf.Schema.from_tree(
        d_model=16, n_heads=4, mixer=rf.Transformer(n_heads=8, attention="gqa"), a=rf.Number, b=rf.Number
    )
    encoder = BranchEncoder(schema=schema, address="/")
    coordinate = encoder.coordinate_encoder
    assert isinstance(coordinate, RotaryTransformerEncoderLayer) and coordinate.attention.nhead == 4
    assert (encoder.encoder[0].attention.nhead, encoder.encoder[0].attention.n_kv_heads) == (8, 4)
    inherited = BranchEncoder(schema=rf.Schema.from_tree(d_model=16, n_heads=4, a=rf.Number), address="/")
    assert inherited.encoder[0].attention.nhead == 4


def test_transformer_heads_must_be_even_and_divide_the_model_width():
    with pytest.raises(pydantic.ValidationError, match="Transformer n_heads must be even"):
        rf.Transformer(n_heads=3)
    with pytest.raises(ValueError, match="Transformer requires n_heads to divide d_model"):
        rf.Schema.from_tree(d_model=12, n_heads=4, mixer=rf.Transformer(n_heads=8), a=rf.Number)
