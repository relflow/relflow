import torch

import relflow as rf
from relflow.architecture.direction import rules


def test_bidirectional_rule_keeps_padding_only():
    assert rules[rf.Direction.bidirectional](steps=torch.arange(4).expand(2, 4)) is None
