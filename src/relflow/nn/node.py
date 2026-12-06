from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from relflow.leaves.base import (
    LEAF_TYPES,
    DecoderBase,
    EmbedderBase,
    LeafType,
)
from relflow.nn.encoder import BranchEncoder
from relflow.schema.tree import Address, Node

if TYPE_CHECKING:
    from relflow.schema.experiment import Schema


class NodeModule(torch.nn.Module):
    """Install the leaf type modules or encoder owned by one bound schema node."""

    def __init__(self, schema: Schema, address: Address) -> None:
        super().__init__()

        if address in schema.requests:
            request: Node = schema.requests[address]
            leaf_type: LeafType = LEAF_TYPES[request.type]
            self.embedder: EmbedderBase = leaf_type.Embedder(schema=schema, address=address)
            if address in schema.objectives or address in schema.embed:
                self.decoder: DecoderBase = leaf_type.Decoder(schema=schema, address=address)
                self.decoder.attach(self.embedder.context)
            if address in schema.objectives:
                loss = leaf_type.loss
                if not callable(loss):
                    raise TypeError(f"leaf type '{leaf_type.name}' loss must be callable for objective '{address}'")

        elif address in schema.branches:
            self.encoder: BranchEncoder = BranchEncoder(schema=schema, address=address)

        else:
            raise ValueError("how did we get here?")
