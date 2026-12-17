import gzip

import numpy as np
import polars as pl
import pytest
import torch

import relflow as rf
from relflow.data.ragged import coalesce
from relflow.leaves import fast_text
from relflow.leaves.base import LEAF_TYPES
from relflow.leaves.fast_text import (
    INVARIANT_COUNT,
    Encoding,
    Table,
    bernstein,
    build_glove,
    compress,
    encode_texts,
    fit_bezier,
    hash_table,
    load_table,
    parameterize,
    save_table,
)
from relflow.schema.enums import State, Strata, TensorKey
from tests.support.arrow import table as arrow_table
from tests.support.leaves import tensorize


def test_public_registration_and_request_defaults():
    assert rf.FastText is LEAF_TYPES["fast_text"].Request
    assert "fast_text" in LEAF_TYPES
    request = rf.FastText()
    assert request.type == "fast_text"
    assert request.degree == 4
    assert request.dim == 32
    assert request.sif == 1e-3
    assert request.ridge == 1e-4
    assert request.alpha == 1.0
    assert request.pinned is False
    assert request.quadrature == 8
    assert request.invariants is True
    assert request.kinematics is False
    assert request.width == 5 * 32 + INVARIANT_COUNT


@pytest.mark.parametrize(
    "kwargs",
    [
        {"degree": 0},
        {"dim": 0},
        {"sif": 0.0},
        {"ridge": -1e-4},
        {"alpha": -0.1},
        {"alpha": 1.1},
        {"quadrature": 1},
        {"max_length": 0},
        {"vocab_size": 0},
        {"jitter": -0.1},
    ],
)
def test_request_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        rf.FastText(**kwargs)


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6])
def test_bernstein_partition_of_unity(degree):
    t = torch.linspace(0.0, 1.0, steps=51, dtype=torch.float32)
    basis = bernstein(t, degree)
    assert basis.shape == (51, degree + 1)
    assert (basis >= -1e-7).all()
    torch.testing.assert_close(basis.sum(dim=-1), torch.ones_like(t), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("degree", [2, 3, 4, 5])
@pytest.mark.parametrize("pinned", [False, True])
def test_exact_bezier_recovery_with_zero_ridge(degree, pinned):
    generator = torch.Generator().manual_seed(42 + degree)
    true_controls = torch.randn((3, degree + 1, 8), generator=generator, dtype=torch.float32)
    length = degree + 6
    t = torch.linspace(0.0, 1.0, steps=length, dtype=torch.float32).unsqueeze(0).expand(3, -1)
    basis = bernstein(t, degree)
    points = torch.einsum("nlk,nkd->nld", basis, true_controls)
    valid = torch.ones((3, length), dtype=torch.bool)
    lengths = torch.full((3,), length, dtype=torch.long)
    weights = torch.full((3, length), 1.0 / length, dtype=torch.float32)
    degenerate = torch.zeros(3, dtype=torch.bool)

    fitted, residual = fit_bezier(
        points,
        weights,
        t,
        valid,
        lengths,
        degenerate,
        degree=degree,
        ridge=0.0,
        pinned=pinned,
    )
    torch.testing.assert_close(fitted, true_controls, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(residual, torch.zeros(3), atol=1e-4, rtol=0.0)


def test_orientation_sensitivity_reverses_control_points_and_preserves_invariants():
    table = hash_table(vocab_size=2048, dim=16)
    forward = "alpha beta gamma delta epsilon zeta"
    backward = "zeta epsilon delta gamma beta alpha"

    features = encode_texts(
        [forward, backward],
        table,
        degree=4,
        sif=1e-3,
        ridge=1e-4,
        alpha=1.0,
        pinned=False,
        quadrature=12,
        max_length=32,
        kinematics=False,
        invariants=True,
    )
    c_fwd = features[0, : 5 * 16].reshape(5, 16)
    c_bwd = features[1, : 5 * 16].reshape(5, 16)
    inv_fwd = features[0, 5 * 16 :]
    inv_bwd = features[1, 5 * 16 :]

    # Reversing token order reverses control point order and negates net displacement vector.
    torch.testing.assert_close(c_bwd, torch.flip(c_fwd, dims=[0]), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(c_bwd[-1] - c_bwd[0], -(c_fwd[-1] - c_fwd[0]), atol=1e-4, rtol=1e-4)
    # All 9 scalar invariants are reversal-invariant.
    torch.testing.assert_close(inv_bwd, inv_fwd, atol=1e-4, rtol=1e-4)


def test_bfloat16_mixed_precision_stability():
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((128, 32)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    probs = torch.full((128,), 1.0 / 128, dtype=torch.float32)
    vocab = {f"w{i}": i for i in range(128)}

    bf16_table = Table(vectors=torch.from_numpy(raw).to(torch.bfloat16), frequencies=probs, vocab=vocab)
    fp32_table = Table(vectors=torch.from_numpy(raw), frequencies=probs, vocab=vocab)
    texts = ["w0 w1 w2 w3 w4 w5 w6 w7", "w10 w20 w30 w40 w50"]

    out_bf16 = encode_texts(
        texts,
        bf16_table,
        degree=4,
        sif=1e-3,
        ridge=1e-4,
        alpha=1.0,
        pinned=False,
        quadrature=8,
        max_length=32,
        kinematics=False,
        invariants=True,
    )
    out_fp32 = encode_texts(
        texts,
        fp32_table,
        degree=4,
        sif=1e-3,
        ridge=1e-4,
        alpha=1.0,
        pinned=False,
        quadrature=8,
        max_length=32,
        kinematics=False,
        invariants=True,
    )
    rel_error = (out_bf16 - out_fp32).norm() / out_fp32.norm()
    assert float(rel_error) < 0.02


def test_parameterization_modes_differ_appropriately():
    # Three points where step 1 is short (length 1) and step 2 is long (length 9).
    points = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]]], dtype=torch.float32)
    valid = torch.ones((1, 3), dtype=torch.bool)
    lengths = torch.tensor([3], dtype=torch.long)

    t_uniform, deg_u = parameterize(points, valid, lengths, alpha=0.0)
    t_centripetal, deg_c = parameterize(points, valid, lengths, alpha=0.5)
    t_chord, deg_l = parameterize(points, valid, lengths, alpha=1.0)

    assert not (deg_u.any() or deg_c.any() or deg_l.any())
    torch.testing.assert_close(t_uniform[0], torch.tensor([0.0, 0.5, 1.0]))
    torch.testing.assert_close(t_centripetal[0], torch.tensor([0.0, 0.25, 1.0]))
    torch.testing.assert_close(t_chord[0], torch.tensor([0.0, 0.1, 1.0]))


def test_edge_cases_empty_single_oov_repeated_and_short_sequences():
    vectors = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.bfloat16,
    )
    table = Table(
        vectors=vectors,
        frequencies=torch.tensor([0.5, 0.3, 0.2], dtype=torch.float32),
        vocab={"cat": 0, "dog": 1, "bird": 2},
    )
    texts = [
        "",  # L = 0 empty
        "unknown oov words",  # L = 0 all-OOV
        "cat",  # L = 1 single token
        "cat cat cat cat",  # degenerate repeated token
        "cat dog",  # L = 2 <= K = 4
    ]
    out = encode_texts(
        texts,
        table,
        degree=4,
        sif=1e-3,
        ridge=1e-4,
        alpha=1.0,
        pinned=False,
        quadrature=8,
        max_length=16,
        kinematics=True,
        invariants=True,
    )
    assert torch.isfinite(out).all()
    assert out.shape == (5, (5 + 4 + 3) * 4 + INVARIANT_COUNT)

    # Empty and all-OOV have zero controls and is_empty == 1.0.
    for row in (0, 1):
        torch.testing.assert_close(out[row, : 5 * 4], torch.zeros(20))
        assert float(out[row, -1]) == 1.0

    # Single token and repeated identical token have constant control points p0 and zero arc length / residual.
    p0 = vectors[0].float().repeat(5)
    for row in (2, 3):
        torch.testing.assert_close(out[row, : 5 * 4], p0)
        assert float(out[row, -1]) == 0.0
        # displacement, arc_length, tortuosity, curv_mean, curv_max, curv_std, residual are all 0.
        torch.testing.assert_close(out[row, -INVARIANT_COUNT:-2], torch.zeros(7), atol=1e-6, rtol=0.0)

    # Short sequence L = 2 <= K = 4 is finite and non-empty.
    assert float(out[4, -1]) == 0.0
    assert float(out[4, -INVARIANT_COUNT]) > 0.0  # non-zero displacement


def test_glove_compression_and_npz_artifact_roundtrip(tmp_path):
    rng = np.random.default_rng(123)
    vocab_words = [f"tok{i}" for i in range(40)]
    raw_vectors = rng.standard_normal((40, 16)).astype(np.float32)

    glove_path = tmp_path / "mini_glove.txt.gz"
    with gzip.open(glove_path, "wt", encoding="utf-8") as handle:
        for word, vec in zip(vocab_words, raw_vectors, strict=True):
            values = " ".join(f"{x:.6f}" for x in vec)
            handle.write(f"{word} {values}\n")

    table = build_glove(glove_path, dim=8)
    assert table.vectors.dtype == torch.bfloat16
    assert table.vectors.shape == (40, 8)
    assert table.explained_variance is not None
    assert table.explained_variance.shape == (8,)
    assert float(table.explained_variance.sum()) <= 1.0001
    assert table.vocab is not None and len(table.vocab) == 40
    # Zipfian prior assigns higher frequency to earlier tokens.
    assert float(table.frequencies[0]) > float(table.frequencies[-1])

    artifact_path = tmp_path / "mini_glove_pca8.npz"
    save_table(table, artifact_path)
    reloaded = load_table(artifact_path, dim=8)

    assert reloaded.vectors.dtype == torch.bfloat16
    assert torch.equal(reloaded.vectors.view(torch.uint16), table.vectors.view(torch.uint16))
    torch.testing.assert_close(reloaded.frequencies, table.frequencies)
    assert reloaded.vocab == table.vocab

    # Verify Request(embeddings=...) loads and encodes via the artifact.
    model = rf.Model(
        d_model=16,
        n_heads=4,
        mixer=rf.Transformer(n_layers=1),
        note=rf.FastText(embeddings=str(artifact_path), dim=8, degree=3),
        label=rf.Category(predict=True),
    )
    frame = pl.DataFrame({"note": ["tok0 tok1 tok2 tok3", None], "label": ["a", "b"]})
    encoded = model.encode(frame, strata=Strata.predict)
    assert encoded["/note"].content.shape == (2, 1, 4 * 8 + INVARIANT_COUNT)


def test_compress_validation_and_weighted_pca():
    rng = np.random.default_rng(0)
    mat = rng.standard_normal((20, 10)).astype(np.float32)
    freqs = np.linspace(1.0, 20.0, 20, dtype=np.float32)
    vectors, mean, components, explained = compress(mat, dim=4, frequencies=freqs)
    assert vectors.dtype == torch.bfloat16
    assert vectors.shape == (20, 4)
    assert mean.shape == (10,)
    assert components.shape == (4, 10)
    assert explained.shape == (4,)

    with pytest.raises(ValueError, match="target dim"):
        compress(mat, dim=12)


def test_model_training_reconstruction_jitter_and_prediction():
    model = rf.Model(
        d_model=16,
        n_heads=4,
        mixer=rf.Transformer(n_layers=1),
        body=rf.FastText(
            degree=3,
            dim=16,
            vocab_size=512,
            jitter=0.05,
            embed=True,
            task=rf.reconstruct(rate=1.0),
        ),
        label=rf.Category(predict=True),
    )
    frame = pl.DataFrame(
        {
            "body": [
                "rapid trajectory through semantic space",
                "another short sentence here",
                None,
                "",
            ],
            "label": ["pos", "neg", "pos", "neg"],
        }
    )

    batch = model.encode(frame, strata=Strata.train)
    assert batch["/body"].content.shape == (4, 1, 4 * 16 + INVARIANT_COUNT)
    assert batch["/body"].targets[TensorKey.state].squeeze(-1).tolist() == [
        State.valued.value,
        State.valued.value,
        State.null.value,
        State.valued.value,
    ]

    model.train()
    outputs = model(batch, strata=Strata.train)
    total_loss = sum(
        LEAF_TYPES[model.schema.requests[pred.address].type].loss(model, pred, batch[pred.address], Strata.train)
        for pred in outputs
    )
    assert isinstance(total_loss, torch.Tensor)
    assert torch.isfinite(total_loss)
    total_loss.backward()

    # Check embed=True prediction output and Category prediction.
    model.eval()
    result = model.predict(frame.drop("label"))
    assert isinstance(result, pl.DataFrame)
    assert len(result) == 4
    assert "representations" in result.columns
    assert "predictions" in result.columns


def test_nested_branch_and_dictionary_encoded_arrow_strings():
    schema = rf.Schema.from_tree(
        d_model=16,
        n_heads=4,
        items=rf.Branch(
            length=2,
            body=rf.FastText(degree=3, dim=8, vocab_size=256, invariants=False),
        ),
    )
    batch = arrow_table(
        [
            {"items": [{"body": "one two three"}, {"body": "one two three"}]},
            {"items": [{"body": None}, {"body": "four five"}]},
        ]
    )
    projection = coalesce(batch, schema=schema, strata=Strata.predict).fields["/items/body"]
    encoded = tensorize(Encoding, projection, schema=schema)
    assert encoded.content.shape == (2, 1, 2, 4 * 8)
    # Identical strings in row 0 produce identical trajectory encodings.
    torch.testing.assert_close(encoded.content[0, 0, 0], encoded.content[0, 0, 1])
    # Null slot in row 1 has zero content.
    torch.testing.assert_close(encoded.content[1, 0, 0], torch.zeros(4 * 8))


def test_schema_yaml_roundtrip(tmp_path):
    path = tmp_path / "fast_text.yaml"
    path.write_text(
        "\n".join(
            [
                "d_model: 16",
                "n_heads: 4",
                "fields:",
                "  body:",
                "    type: fast_text",
                "    degree: 5",
                "    dim: 16",
                "    sif: 0.002",
                "    ridge: 0.001",
                "    alpha: 0.5",
                "    pinned: true",
                "    kinematics: true",
                "  label:",
                "    type: category",
                "    predict: true",
            ]
        ),
        encoding="utf-8",
    )
    loaded = rf.Model.from_yaml(path)
    req = loaded.schema.requests["/body"]
    assert isinstance(req, fast_text.Request)
    assert req.degree == 5
    assert req.dim == 16
    assert req.sif == 2e-3
    assert req.ridge == 1e-3
    assert req.alpha == 0.5
    assert req.pinned is True
    assert req.kinematics is True
