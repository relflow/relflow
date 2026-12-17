"""Fixed-degree K least-squares Bézier semantic trajectory encoding for text fields.

Glossary
--------
- ``Table``: Frozen ``bfloat16`` token embedding lookup matrix ``(V, d)`` paired with
  unigram token probabilities ``p(w)`` and an optional explicit vocabulary.
- ``points``: Retrieved token sequence ``P`` upcast to ``float32`` with shape ``(N, L, d)``.
- ``controls``: Fitted degree-``K`` Bézier control polygon ``C_hat`` of shape ``(N, K + 1, d)``.
- ``hodographs``: Analytical first- and second-derivative control polygons (velocity and
  acceleration).
- ``invariants``: Nine scalar geometric summaries per document (net displacement, curve arc
  length, tortuosity, curvature mean/max/std, weighted fit residual, effective SIF length,
  and empty-sequence indicator).
"""

from __future__ import annotations

import functools
import gzip
import math
import re
import threading
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self, Unpack, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pydantic
import torch
from beartype import beartype
from tensordict import TensorDict, tensorclass

from relflow.data.ragged import RaggedField
from relflow.leaves.base import (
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
from relflow.leaves.shared import jitter
from relflow.leaves.shared.counter import Counter, CounterUpdateCallback
from relflow.leaves.shared.frozen import Objective, observe
from relflow.leaves.shared.jitter import Amount
from relflow.leaves.shared.reconstruction import Errors, Metrics, Scores, errors
from relflow.schema.enums import Component, Metric, State, Strata, TensorKey
from relflow.schema.packages import Parcel, Prediction
from relflow.schema.tree import Address, FieldOptions

if TYPE_CHECKING:
    from relflow.data.ragged import Sources
    from relflow.model.root import Model
    from relflow.schema.experiment import Schema
    from relflow.schema.structure import Branch


fast_text: LeafType = LeafType(
    name="fast_text",
    types=(str,),
    callbacks=(CounterUpdateCallback, Metrics),
)

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
HASH_TABLE_SEED = 0x5246_4245
DEGENERATE_ARC = 1e-8
INVARIANT_COUNT = 9


@fast_text.register(Component.Request)
class Request(RequestBase):
    """Text represented as a fixed-degree Bézier semantic trajectory.

    Each string is tokenized and mapped through a frozen ``bfloat16`` token
    table (either a compressed GloVe PCA artifact via ``embeddings`` or a
    deterministic built-in hash table), upcast to ``float32``, weighted by
    Smooth Inverse Frequency (``sif``), parameterized along the semantic path
    (``alpha=1.0`` chord-length, ``0.5`` centripetal, ``0.0`` uniform), and
    fitted via regularized weighted least squares to a degree-``degree`` Bézier
    curve. The flattened control points plus optional analytical hodographs
    (``kinematics``) and Gauss-Legendre geometric invariants (``invariants``)
    form a fixed-width representation projected into model space.
    """

    model_config = pydantic.ConfigDict(str_strip_whitespace=True)

    type: Literal["fast_text"] = "fast_text"
    degree: Annotated[int, pydantic.Field(ge=1, default=4)] = 4
    dim: Annotated[int, pydantic.Field(gt=0, default=32)] = 32
    sif: Annotated[float, pydantic.Field(gt=0.0, allow_inf_nan=False, default=1e-3)] = 1e-3
    ridge: Annotated[float, pydantic.Field(ge=0.0, allow_inf_nan=False, default=1e-4)] = 1e-4
    alpha: Annotated[float, pydantic.Field(ge=0.0, le=1.0, allow_inf_nan=False, default=1.0)] = 1.0
    pinned: pydantic.StrictBool = False
    quadrature: Annotated[int, pydantic.Field(ge=2, default=8)] = 8
    max_length: Annotated[int, pydantic.Field(gt=0, default=256)] = 256
    invariants: pydantic.StrictBool = True
    kinematics: pydantic.StrictBool = False
    embeddings: Annotated[str, pydantic.Field(min_length=1)] | None = None
    vocab_size: Annotated[int, pydantic.Field(gt=0, default=65536)] = 65536
    rms: pydantic.StrictBool = True
    objective: Objective = Objective.l2
    jitter: Amount = 0.0

    @property
    def width(self) -> int:
        return feature_width_from(
            degree=self.degree,
            dim=self.dim,
            kinematics=self.kinematics,
            invariants=self.invariants,
        )

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            degree: int = 4,
            dim: int = 32,
            sif: float = 1e-3,
            ridge: float = 1e-4,
            alpha: float = 1.0,
            pinned: bool = False,
            quadrature: int = 8,
            max_length: int = 256,
            invariants: bool = True,
            kinematics: bool = False,
            embeddings: str | None = None,
            vocab_size: int = 65536,
            rms: bool = True,
            objective: Objective | Literal["l1", "l2"] = Objective.l2,
            jitter: float = ...,
            type: Literal["fast_text"] = "fast_text",
            **options: Unpack[FieldOptions],
        ) -> None: ...


TABLE_LOCK = threading.RLock()
TABLES: dict[tuple[str | None, int, int], Table] = {}


@dataclass(frozen=True, slots=True)
class Table:
    """Frozen bfloat16 token table and unigram frequencies for trajectory encoding."""

    vectors: torch.Tensor
    """Static ``(V, dim)`` token lookup matrix stored in ``torch.bfloat16``."""

    frequencies: torch.Tensor
    """Unigram token probabilities ``p(w)`` of shape ``(V,)`` in ``torch.float32``."""

    vocab: dict[str, int] | None = None
    """Token-to-row index mapping for explicit vocabularies, or ``None`` for hashed tables."""

    explained_variance: np.ndarray | None = None
    """PCA explained variance ratios when compressed from a higher-dimensional table."""

    @property
    def dim(self) -> int:
        return int(self.vectors.size(1))

    @property
    def size(self) -> int:
        return int(self.vectors.size(0))


def compress(
    matrix: np.ndarray,
    *,
    dim: int,
    frequencies: np.ndarray | None = None,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """Mean-center, apply (optionally frequency-weighted) PCA to ``dim``, and cast to bfloat16."""
    data = np.asarray(matrix, dtype=np.float32)
    if data.ndim != 2 or data.shape[0] == 0:
        raise ValueError(f"embedding matrix must be non-empty 2D, got shape {data.shape}")
    if dim <= 0 or dim > data.shape[1]:
        raise ValueError(f"target dim {dim} must be in [1, {data.shape[1]}]")

    if frequencies is not None:
        weights = np.asarray(frequencies, dtype=np.float32)
        if weights.shape != (data.shape[0],):
            raise ValueError(f"frequencies shape {weights.shape} does not match vocabulary size {data.shape[0]}")
        total = float(weights.sum())
        probs = weights / total if total > 0 else np.full(data.shape[0], 1.0 / data.shape[0], dtype=np.float32)
        mean = (probs[:, None] * data).sum(axis=0, dtype=np.float32)
        centered = data - mean
        weighted = centered * np.sqrt(probs, dtype=np.float32)[:, None]
    else:
        mean = data.mean(axis=0, dtype=np.float32)
        centered = data - mean
        weighted = centered / math.sqrt(max(data.shape[0], 1))

    _, singular_values, vt = np.linalg.svd(weighted, full_matrices=False)
    variances = singular_values.astype(np.float64) ** 2
    total_var = float(variances.sum())
    explained = (variances[:dim] / total_var).astype(np.float32) if total_var > 0 else np.zeros(dim, dtype=np.float32)
    components = vt[:dim].astype(np.float32)
    projected = centered @ components.T
    vectors = torch.from_numpy(np.ascontiguousarray(projected)).to(dtype=torch.bfloat16)
    return vectors, mean, components, explained


def build_glove(
    path: str | Path,
    *,
    dim: int = 32,
    vocab_size: int | None = None,
    frequencies: Mapping[str, float] | None = None,
) -> Table:
    """Load a GloVe text table, compress to ``dim`` via PCA, and store vectors in bfloat16."""
    source = Path(path)
    opener = gzip.open if source.suffix == ".gz" else open
    tokens: list[str] = []
    rows: list[np.ndarray] = []
    width: int | None = None

    with opener(source, "rt", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip().split(" ")
            if len(parts) < 2:
                continue
            token = parts[0]
            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue
            if width is None:
                width = int(vector.shape[0])
            elif vector.shape[0] != width:
                continue
            tokens.append(token)
            rows.append(vector)
            if vocab_size is not None and len(tokens) >= vocab_size:
                break

    if not rows:
        raise ValueError(f"no valid embedding rows found in '{source}'")

    matrix = np.stack(rows, axis=0)
    if frequencies is not None:
        raw_freqs = np.asarray([max(float(frequencies.get(tok, 0.0)), 0.0) for tok in tokens], dtype=np.float32)
        total = float(raw_freqs.sum())
        probs = raw_freqs / total if total > 0 else np.full(len(tokens), 1.0 / len(tokens), dtype=np.float32)
    else:
        # GloVe vocabularies are ordered by descending corpus frequency; use a Zipfian prior.
        ranks = np.arange(1, len(tokens) + 1, dtype=np.float32)
        inv = 1.0 / ranks
        probs = inv / float(inv.sum())

    if matrix.shape[1] == dim:
        vectors = torch.from_numpy(np.ascontiguousarray(matrix)).to(dtype=torch.bfloat16)
        explained = None
    else:
        vectors, _, _, explained = compress(matrix, dim=dim, frequencies=probs)

    vocab = {token: index for index, token in enumerate(tokens)}
    return Table(
        vectors=vectors,
        frequencies=torch.from_numpy(probs),
        vocab=vocab,
        explained_variance=explained,
    )


def save_table(table: Table, path: str | Path) -> None:
    """Persist a compressed bfloat16 ``Table`` bundle to an ``.npz`` archive."""
    destination = Path(path)
    raw = table.vectors.detach().cpu().contiguous().view(torch.uint16).numpy()
    payload: dict[str, np.ndarray] = {
        "vectors_bf16": raw,
        "frequencies": table.frequencies.detach().cpu().numpy().astype(np.float32),
    }
    if table.vocab is not None:
        ordered = [token for token, _ in sorted(table.vocab.items(), key=lambda item: item[1])]
        payload["vocab"] = np.asarray(ordered, dtype=str)
    if table.explained_variance is not None:
        payload["explained_variance"] = np.asarray(table.explained_variance, dtype=np.float32)
    np.savez(destination, **payload)  # pyrefly: ignore [bad-argument-type]


def load_table(
    path: str | Path,
    *,
    dim: int | None = None,
    vocab_size: int | None = None,
) -> Table:
    """Load a compressed ``.npz`` artifact bundle or raw GloVe ``.txt``/``.txt.gz`` table."""
    source = Path(path)
    if source.suffix == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            raw = np.ascontiguousarray(archive["vectors_bf16"], dtype=np.uint16)
            vectors = torch.from_numpy(raw).view(torch.bfloat16)
            if dim is not None and vectors.size(1) != dim:
                raise ValueError(f"fast_text artifact '{source}' has dim {vectors.size(1)}; expected {dim}")
            freqs = torch.from_numpy(np.ascontiguousarray(archive["frequencies"], dtype=np.float32))
            vocab = (
                {str(token): index for index, token in enumerate(archive["vocab"].tolist())}
                if "vocab" in archive.files
                else None
            )
            explained = (
                np.asarray(archive["explained_variance"], dtype=np.float32)
                if "explained_variance" in archive.files
                else None
            )
        return Table(vectors=vectors, frequencies=freqs, vocab=vocab, explained_variance=explained)

    target_dim = 32 if dim is None else dim
    return build_glove(source, dim=target_dim, vocab_size=vocab_size)


def hash_table(vocab_size: int, dim: int) -> Table:
    """Build a deterministic frozen bfloat16 lookup table when no external file is configured."""
    generator = torch.Generator().manual_seed(HASH_TABLE_SEED ^ (vocab_size << 8) ^ dim)
    raw = torch.randn((vocab_size, dim), generator=generator, dtype=torch.float32)
    raw = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    vectors = raw.to(dtype=torch.bfloat16)
    frequencies = torch.full((vocab_size,), 1.0 / vocab_size, dtype=torch.float32)
    return Table(vectors=vectors, frequencies=frequencies, vocab=None)


def resolve_table(embeddings: str | None, dim: int, vocab_size: int) -> Table:
    """Return a cached ``Table`` for the requested artifact or deterministic hash table."""
    key = (embeddings, dim, vocab_size)
    with TABLE_LOCK:
        cached = TABLES.get(key)
        if cached is not None:
            return cached
        table = (
            hash_table(vocab_size, dim)
            if embeddings is None
            else load_table(embeddings, dim=dim, vocab_size=vocab_size)
        )
        TABLES[key] = table
        return table


def tokenize(text: str, *, max_length: int) -> list[str]:
    """Lowercase word and punctuation tokenization, truncated to ``max_length``."""
    return TOKEN_PATTERN.findall(text.lower())[:max_length]


def map_tokens(texts: Sequence[str], table: Table, *, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize and map strings into padded ``(N, L)`` token indices and boolean masks."""
    sequences: list[list[int]] = []
    vocab = table.vocab
    size = table.size
    for text in texts:
        tokens = tokenize(text, max_length=max_length)
        if vocab is not None:
            ids = [vocab[token] for token in tokens if token in vocab]
        else:
            ids = [zlib.crc32(token.encode("utf-8")) % size for token in tokens]
        sequences.append(ids)

    max_len = max((len(seq) for seq in sequences), default=0)
    count = len(sequences)
    if max_len == 0:
        return (
            torch.zeros((count, 0), dtype=torch.long),
            torch.zeros((count, 0), dtype=torch.bool),
        )

    padded = torch.zeros((count, max_len), dtype=torch.long)
    valid = torch.zeros((count, max_len), dtype=torch.bool)
    for row, seq in enumerate(sequences):
        if seq:
            padded[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            valid[row, : len(seq)] = True
    return padded, valid


@functools.lru_cache(maxsize=32)
def quadrature_rule(nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Legendre nodes and weights mapped from ``[-1, 1]`` to ``[0, 1]``."""
    xi, wi = np.polynomial.legendre.leggauss(nodes)
    t = torch.from_numpy((0.5 * (xi + 1.0)).astype(np.float32))
    w = torch.from_numpy((0.5 * wi).astype(np.float32))
    return t, w


def bernstein(t: torch.Tensor, degree: int) -> torch.Tensor:
    """Evaluate the degree-``degree`` Bernstein basis at parameters ``t`` in ``[0, 1]``."""
    k = torch.arange(degree + 1, device=t.device, dtype=torch.float32)
    coeffs = torch.tensor(
        [math.comb(degree, j) for j in range(degree + 1)],
        device=t.device,
        dtype=torch.float32,
    )
    t_col = t.unsqueeze(-1)
    return coeffs * (1.0 - t_col).pow(degree - k) * t_col.pow(k)


def parameterize(
    points: torch.Tensor,
    valid: torch.Tensor,
    lengths: torch.Tensor,
    *,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute chord-length (``alpha=1``), centripetal (``alpha=0.5``), or uniform (``alpha=0``) parameters."""
    batch_size, width = valid.shape
    device = points.device
    if width == 0:
        return (
            torch.zeros((batch_size, 0), dtype=torch.float32, device=device),
            torch.zeros(batch_size, dtype=torch.bool, device=device),
        )
    if width == 1:
        return (
            torch.zeros((batch_size, 1), dtype=torch.float32, device=device),
            torch.zeros(batch_size, dtype=torch.bool, device=device),
        )

    step_valid = valid[:, 1:]
    diffs = points[:, 1:] - points[:, :-1]
    deltas = torch.linalg.vector_norm(diffs, dim=-1) * step_valid
    arc_total = deltas.sum(dim=1)
    degenerate = (lengths >= 2) & (arc_total < DEGENERATE_ARC)

    if alpha == 0.0:
        increments = step_valid.to(torch.float32)
    elif alpha == 1.0:
        increments = deltas
    else:
        increments = deltas.clamp_min(0.0).pow(alpha) * step_valid

    zeros = torch.zeros((batch_size, 1), dtype=torch.float32, device=device)
    cumulative = torch.cat((zeros, increments.cumsum(dim=1)), dim=1)
    last_index = (lengths - 1).clamp_min(0).unsqueeze(1)
    total = cumulative.gather(1, last_index).squeeze(1)

    positions = torch.arange(width, dtype=torch.float32, device=device).unsqueeze(0)
    denom = (lengths - 1).clamp_min(1).to(torch.float32).unsqueeze(1)
    uniform = (positions / denom).clamp(0.0, 1.0)

    fallback = (total < DEGENERATE_ARC) | (lengths < 2)
    scaled = cumulative / total.clamp_min(1e-12).unsqueeze(1)
    t = torch.where(fallback.unsqueeze(1), uniform, scaled).clamp(0.0, 1.0)
    return t * valid, degenerate


def solve_normal_equations(
    basis: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    ridge: float,
) -> torch.Tensor:
    """Solve ``(T^T W T + ridge * I) C = T^T W P`` in float32 via Cholesky with lstsq fallback."""
    weighted_basis = basis * weights.unsqueeze(-1)
    lhs = torch.einsum("nlk,nlm->nkm", basis, weighted_basis)
    rhs = torch.einsum("nlk,nld->nkd", weighted_basis, targets)
    size = lhs.size(-1)
    if ridge > 0.0:
        eye = torch.eye(size, dtype=torch.float32, device=lhs.device).unsqueeze(0)
        lhs = lhs + ridge * eye

    chol, info = torch.linalg.cholesky_ex(lhs)
    if (info == 0).all():
        return torch.cholesky_solve(rhs, chol)

    solution = torch.empty_like(rhs)
    good = info == 0
    if good.any():
        solution[good] = torch.cholesky_solve(rhs[good], chol[good])
    bad = ~good
    if bad.any():
        solution[bad] = torch.linalg.lstsq(lhs[bad], rhs[bad]).solution
    return solution


def fit_bezier(
    points: torch.Tensor,
    weights: torch.Tensor,
    t: torch.Tensor,
    valid: torch.Tensor,
    lengths: torch.Tensor,
    degenerate: torch.Tensor,
    *,
    degree: int,
    ridge: float = 1e-4,
    pinned: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit degree-``degree`` Bézier control points and weighted residuals for a batch of sequences."""
    batch_size, width, dim = points.shape
    device = points.device
    empty = lengths == 0
    constant = (lengths == 1) | degenerate

    if width == 0:
        return (
            torch.zeros((batch_size, degree + 1, dim), dtype=torch.float32, device=device),
            torch.zeros(batch_size, dtype=torch.float32, device=device),
        )

    basis = bernstein(t, degree) * valid.unsqueeze(-1)

    if pinned:
        p0 = points[:, 0]
        last_index = (lengths - 1).clamp_min(0).view(batch_size, 1, 1).expand(batch_size, 1, dim)
        p_last = points.gather(1, last_index).squeeze(1)
        if degree == 1:
            controls = torch.stack((p0, p_last), dim=1)
        else:
            adjusted = (
                points - basis[:, :, 0:1] * p0.unsqueeze(1) - basis[:, :, degree : degree + 1] * p_last.unsqueeze(1)
            )
            interior = solve_normal_equations(basis[:, :, 1:degree], adjusted, weights, ridge=ridge)
            controls = torch.cat((p0.unsqueeze(1), interior, p_last.unsqueeze(1)), dim=1)
    else:
        controls = solve_normal_equations(basis, points, weights, ridge=ridge)

    if empty.any():
        controls[empty] = 0.0
    if constant.any():
        controls[constant] = points[constant, 0:1].expand(-1, degree + 1, -1)

    reconstructed = torch.einsum("nlk,nkd->nld", basis, controls)
    sq_error = (reconstructed - points).square().sum(dim=-1)
    residual = (weights * sq_error).sum(dim=1).clamp_min(0.0).sqrt()
    residual = residual.masked_fill(empty | constant, 0.0)
    return controls, residual


def extract_features(
    controls: torch.Tensor,
    residual: torch.Tensor,
    effective_length: torch.Tensor,
    empty: torch.Tensor,
    *,
    degree: int,
    quadrature: int = 8,
    kinematics: bool = False,
    invariants: bool = True,
) -> torch.Tensor:
    """Flatten control points and append optional hodographs and geometric invariants."""
    batch_size = controls.size(0)
    device = controls.device
    parts: list[torch.Tensor] = [controls.reshape(batch_size, -1)]

    vel_controls = degree * (controls[:, 1:] - controls[:, :-1])
    acc_controls = (
        degree * (degree - 1) * (controls[:, 2:] - 2.0 * controls[:, 1:-1] + controls[:, :-2]) if degree >= 2 else None
    )

    if kinematics:
        parts.append(vel_controls.reshape(batch_size, -1))
        if acc_controls is not None:
            parts.append(acc_controls.reshape(batch_size, -1))

    if invariants:
        nodes, q_weights = quadrature_rule(quadrature)
        nodes = nodes.to(device=device)
        q_weights = q_weights.to(device=device)

        vel_basis = bernstein(nodes, degree - 1)
        vel_eval = torch.einsum("qk,nkd->nqd", vel_basis, vel_controls)
        speed = torch.linalg.vector_norm(vel_eval, dim=-1)
        arc_length = (speed * q_weights.unsqueeze(0)).sum(dim=1)

        displacement = torch.linalg.vector_norm(controls[:, -1] - controls[:, 0], dim=-1)
        tortuosity = arc_length / (displacement + 1e-6)

        if acc_controls is not None:
            acc_basis = bernstein(nodes, degree - 2)
            acc_eval = torch.einsum("qk,nkd->nqd", acc_basis, acc_controls)
            acc_norm = torch.linalg.vector_norm(acc_eval, dim=-1)
            curv_mean = (acc_norm * q_weights.unsqueeze(0)).sum(dim=1)
            curv_max = acc_norm.max(dim=1).values
            curv_var = ((acc_norm - curv_mean.unsqueeze(1)).square() * q_weights.unsqueeze(0)).sum(dim=1)
            curv_std = curv_var.clamp_min(0.0).sqrt()
        else:
            zeros = torch.zeros(batch_size, dtype=torch.float32, device=device)
            curv_mean = curv_max = curv_std = zeros

        inv = torch.stack(
            (
                displacement,
                arc_length,
                tortuosity,
                curv_mean,
                curv_max,
                curv_std,
                residual,
                effective_length,
                empty.to(dtype=torch.float32),
            ),
            dim=1,
        )
        parts.append(inv)

    return torch.cat(parts, dim=1)


def encode_texts(
    texts: Sequence[str],
    table: Table,
    *,
    degree: int,
    sif: float,
    ridge: float,
    alpha: float,
    pinned: bool,
    quadrature: int,
    max_length: int,
    kinematics: bool,
    invariants: bool,
) -> torch.Tensor:
    """Map raw strings through bfloat16 lookup, SIF weighting, Bézier fit, and feature extraction."""
    if not texts:
        width = feature_width_from(degree=degree, dim=table.dim, kinematics=kinematics, invariants=invariants)
        return torch.empty((0, width), dtype=torch.float32)

    ids, valid = map_tokens(texts, table, max_length=max_length)
    lengths = valid.sum(dim=1)

    # Mixed-precision boundary: keep static table in bfloat16, upcast document tensor to float32.
    if ids.size(1) > 0:
        points = table.vectors[ids].to(dtype=torch.float32) * valid.unsqueeze(-1)
        probs = table.frequencies[ids]
        raw_weights = (sif / (sif + probs)) * valid
        effective_length = raw_weights.sum(dim=1)
        weights = raw_weights / effective_length.clamp_min(1e-12).unsqueeze(1)
    else:
        points = torch.zeros((len(texts), 0, table.dim), dtype=torch.float32)
        effective_length = torch.zeros(len(texts), dtype=torch.float32)
        weights = torch.zeros((len(texts), 0), dtype=torch.float32)

    t, degenerate = parameterize(points, valid, lengths, alpha=alpha)
    controls, residual = fit_bezier(
        points,
        weights,
        t,
        valid,
        lengths,
        degenerate,
        degree=degree,
        ridge=ridge,
        pinned=pinned,
    )
    return extract_features(
        controls,
        residual,
        effective_length,
        lengths == 0,
        degree=degree,
        quadrature=quadrature,
        kinematics=kinematics,
        invariants=invariants,
    )


def feature_width_from(*, degree: int, dim: int, kinematics: bool, invariants: bool) -> int:
    """Total float32 feature width produced for one text observation."""
    width = (degree + 1) * dim
    if kinematics:
        width += degree * dim
        if degree >= 2:
            width += (degree - 1) * dim
    if invariants:
        width += INVARIANT_COUNT
    return width


fast_text.register(Component.observe, observe)


@fast_text.register(Component.Encoding)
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
        address = sources.address
        routed, context, observation, binding = resolve(sources, schema=schema, context=context)
        input, target = routed.split()
        present, trainable, inferred = masks(routed)
        request: Request = cast(Request, schema.requests[address])
        width = request.width
        table = (
            context.state
            if isinstance(context.state, Table)
            else resolve_table(request.embeddings, request.dim, request.vocab_size)
        )

        def encode(field: RaggedField) -> torch.Tensor:
            if not len(field.values):
                return torch.zeros((*field.shape, width), dtype=torch.float32)

            values = field.values
            if pa.types.is_dictionary(values.type):
                values = values.cast(cast(pa.DictionaryType, values.type).value_type)
            dictionary = pc.dictionary_encode(values)
            if isinstance(dictionary, pa.ChunkedArray):
                dictionary = dictionary.combine_chunks()
            dictionary = cast(pa.DictionaryArray, dictionary)
            unique_texts = cast(list[str], dictionary.dictionary.to_pylist())
            inverse = dictionary.indices.to_numpy(zero_copy_only=False)

            unique_features = encode_texts(
                unique_texts,
                table,
                degree=request.degree,
                sif=request.sif,
                ridge=request.ridge,
                alpha=request.alpha,
                pinned=request.pinned,
                quadrature=request.quadrature,
                max_length=request.max_length,
                kinematics=request.kinematics,
                invariants=request.invariants,
            ).numpy()
            placed = field.place(unique_features[inverse], fill=0.0, value_shape=(width,))
            return torch.from_numpy(placed)

        result = cls(
            state=torch.from_numpy(input.dense),
            content=encode(input),
            present=present,
            trainable=trainable,
            inferred=inferred,
            targets=TensorDict(
                {
                    TensorKey.state: torch.from_numpy(target.dense),
                    TensorKey.content: encode(target),
                }
                if sources.needs_targets(schema)
                else {},
                batch_size=input.shape,
            ),
            batch_size=input.batch_size,
        )
        return result, observation, binding


@fast_text.register(Component.Embedder)
class Embedder(EmbedderBase):
    def __init__(self, schema: Schema, address: Address):
        super().__init__(schema=schema, address=address)

        request: Request = cast(Request, schema.requests[address])
        self.origin: Address = address
        self.destination: Address = cast("Branch", request.parent).address
        self.width: int = request.width
        self.jitter: float = request.jitter
        self.table: Table = resolve_table(request.embeddings, request.dim, request.vocab_size)
        self.input_norm: torch.nn.Module = (
            torch.nn.RMSNorm(self.width, eps=1e-12, elementwise_affine=False) if request.rms else torch.nn.Identity()
        )
        self.embeddings = torch.nn.Embedding(
            num_embeddings=len(State),
            embedding_dim=schema.d_model,
        )
        self.counter = Counter(address=address, size=len(State))
        self.linear = torch.nn.Sequential(
            torch.nn.Linear(in_features=self.width, out_features=schema.d_model),
            torch.nn.GELU(approximate="tanh"),
        )

    @property
    def context(self) -> Table:
        return self.table

    @beartype
    def forward(self, inputs: TensorInput) -> Parcel:
        N, *dims = inputs.state.shape
        D = math.prod((N, *dims))

        state = inputs.state.reshape(D)
        valued = state.eq(State.valued.value).unsqueeze(-1)
        encoded = self.input_norm(cast(torch.Tensor, inputs.content).reshape(D, self.width))
        if self.training:
            eligible = valued & torch.isfinite(encoded)
            encoded = jitter.perturb(encoded, eligible, self.jitter)
        projected = self.linear(encoded) * valued
        embeddings = self.embeddings(state)

        return Parcel(
            payload=(embeddings + projected).reshape(N, *dims, -1),
            present=torch.ones(N, dtype=torch.bool, device=embeddings.device),
            origin=self.origin,
            destination=self.destination,
            batch_size=N,
        )


@fast_text.register(Component.learn)
def learn(
    module: Model,
    observation: TensorDict,
    *,
    address: Address,
    strata: Strata,
) -> None:
    """Apply pristine field-state counts to the model resource."""
    if strata != Strata.train:
        raise ValueError(f"field learner at '{address}' requires train strata, got {strata}")
    embedder = cast(Embedder, module.nodes[address].embedder)
    embedder.counter.learn(cast(torch.Tensor, observation[TensorKey.state]))


@fast_text.register(Component.Decoder)
class Decoder(DecoderBase):
    coordinatewise = True

    def __init__(self, schema: Schema, address: Address):
        super().__init__(schema=schema, address=address)

        request: Request = cast(Request, schema.requests[address])
        self.classification = torch.nn.Linear(
            in_features=schema.d_model,
            out_features=len(State),
        )
        self.linear = torch.nn.Linear(
            in_features=schema.d_model,
            out_features=request.width,
        )
        self.metrics = Scores(address, Errors)

    @beartype
    def decode(self, pooled: torch.Tensor) -> TensorDict:
        return TensorDict(
            source={
                TensorKey.state: self.classification(pooled),
                TensorKey.content: self.linear(pooled),
            }
        )


@fast_text.register(Component.loss)
def loss(
    module: Model,
    prediction: Prediction,
    batch: EncodingBase,
    strata: Strata,
) -> torch.Tensor:
    address: Address = prediction.address
    request: Request = cast(Request, module.schema.requests[address])
    embedder: Embedder = cast(Embedder, module.nodes[address].embedder)
    decoder: Decoder = cast(Decoder, module.nodes[address].decoder)

    trainable = batch.trainable.reshape(-1)
    state_targets = cast(torch.Tensor, batch.targets[TensorKey.state]).reshape(-1)
    state_inputs = cast(torch.Tensor, prediction.payload[TensorKey.state]).reshape(-1, len(State))

    total: torch.Tensor = module.track(
        (address, strata, Metric.loss, TensorKey.state),
        value=(
            torch.nn.functional.cross_entropy(
                input=state_inputs,
                target=state_targets,
                weight=embedder.counter.weight,
                reduction="none",
            )
            .masked_select(trainable)
            .mean()
        ),
    )

    module.track(
        (address, strata, Metric.accuracy, TensorKey.state),
        value=state_inputs.argmax(dim=1).eq(state_targets).masked_select(trainable).float().mean(),
    )

    valued = trainable & state_targets.eq(State.valued.value)
    inputs = cast(torch.Tensor, prediction.payload[TensorKey.content]).reshape(-1, embedder.width)
    targets = cast(torch.Tensor, batch.targets[TensorKey.content]).reshape(-1, embedder.width)
    predicted = inputs[valued]
    observed = targets[valued]
    if predicted.numel():
        total += module.track(
            (address, strata, Metric.loss, TensorKey.content),
            value=request.objective.loss(predicted.subtract(observed)),
        )

    decoder.metrics.record(module, strata, *errors(predicted, observed))

    return total
