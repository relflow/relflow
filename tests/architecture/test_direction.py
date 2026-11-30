import torch

from relflow.architecture.direction import rules
from relflow.structs.enums import Direction


def test_every_direction_has_a_rule():
    assert set(rules) == set(Direction)


def test_bidirectional_rule_keeps_padding_only():
    assert rules[Direction.bidirectional](length=4, device=torch.device("cpu")) is None


def test_causal_rule_is_a_lower_triangle():
    allowed = rules[Direction.causal](length=3, device=torch.device("cpu"))
    assert allowed.tolist() == [[[True, False, False], [True, True, False], [True, True, True]]]
