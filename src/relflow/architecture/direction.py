"""Direction rules that decide which rows of a branch sequence one token may see."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Protocol

import torch

from relflow.structs.enums import Direction


class Rule(Protocol):
    """Turn a sequence length into an attention mask, fixed once per branch at build time."""

    def __call__(self, *, length: int, device: torch.device) -> torch.Tensor | None:
        """Return ``None`` for padding only, else a Boolean ``(1, L, L)`` visibility mask.

        Args:
            length: Number of tokens ``L`` of the sequence.
            device: Device of the mask.
        """
        ...


def bidirectional(*, length: int, device: torch.device) -> None:
    """Let every token see every present token, as the standard encoder does.

    Args:
        length: Ignored; visibility depends on padding only.
        device: Ignored.

    Returns:
        ``None``, meaning padding only.
    """
    return None


def causal(*, length: int, device: torch.device) -> torch.Tensor:
    """Let a token see the tokens at or before its own.

    A causal branch has one token per row, so token order is row order.

    Args:
        length: Number of tokens ``L`` of the sequence.
        device: Device of the mask.

    Returns:
        A Boolean ``(1, L, L)`` lower triangle where ``[0, query, key]`` is true when ``key <= query``.
    """
    return torch.ones(length, length, dtype=torch.bool, device=device).tril().unsqueeze(0)


rules: Mapping[Direction, Rule] = MappingProxyType({Direction.bidirectional: bidirectional, Direction.causal: causal})

# Keyword arguments of SDPA by direction; a plain lower triangle is built by the kernel itself.
# A plain dict, because the compiler cannot trace a read-only mapping with enum keys.
kernel: dict[Direction, dict[str, Any]] = {Direction.bidirectional: {}, Direction.causal: {"is_causal": True}}

__all__ = ["Rule", "bidirectional", "causal", "kernel", "rules"]
