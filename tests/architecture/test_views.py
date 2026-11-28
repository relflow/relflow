import torch

import relflow as rf
from relflow.architecture.views import crops, pairs

ROWS, SIZE, DEPTH = 3, 10, 4
LENGTHS = torch.tensor([10, 6, 0])


def cut(*, mask: float = 0.0, positions: bool = True):
    present = torch.arange(SIZE) < LENGTHS.unsqueeze(1)
    # The value of a token is its source row, so aligned rows can be compared.
    tokens = torch.arange(SIZE, dtype=torch.float32).reshape(1, SIZE, 1).expand(ROWS, SIZE, DEPTH) + 1.0
    torch.manual_seed(0)
    views = crops(
        tokens.masked_fill(~present.unsqueeze(-1), 0.0),
        present=present,
        positions=torch.arange(SIZE).expand(ROWS, SIZE) if positions else None,
        task=rf.contrast(width=4, overlap=0.5, mask=mask),
    )
    return tokens, present, views


def test_crops_hold_fixed_width_windows_of_one_history_and_mask_short_records():
    _, _, views = cut()
    assert views.tokens.shape == (2 * ROWS, 4, DEPTH) and views.present.shape == (2 * ROWS, 4)
    assert views.shift.tolist() == [2, 2, 0]
    # Rows keep their source order inside a crop.
    assert (views.tokens[0, 1:, 0] - views.tokens[0, :-1, 0] == 1).all()
    assert views.present[ROWS + 1].sum() <= LENGTHS[1]
    assert not views.present[2].any() and not views.present[2 + ROWS].any()


def test_a_record_shorter_than_the_width_is_marked_absent_not_padded():
    present = torch.zeros(1, 8, dtype=torch.bool)
    present[0, :3] = True
    views = crops(torch.ones(1, 8, DEPTH), present=present, positions=None, task=rf.contrast(width=5, mask=0.0))
    assert views.present.sum(dim=1).tolist() == [3, 3]
    assert views.positions is None


def test_masking_zeroes_tokens_but_keeps_them_present():
    _, _, views = cut(mask=0.5)
    zeroed = views.present & ~views.tokens.any(dim=-1)
    assert zeroed.any() and (views.present[views.tokens.any(dim=-1)]).all()
    assert cut(mask=0.0)[2].tokens.any(dim=-1).sum() == cut(mask=0.0)[2].present.sum()


def test_pairs_align_the_crops_on_the_same_source_row():
    _, _, views = cut()
    mixed = views.tokens * views.present.unsqueeze(-1)
    first, second, aligned = pairs(mixed, views=views)
    assert first.shape == (ROWS, 4, DEPTH) and aligned.shape == (ROWS, 4)
    assert torch.equal(first[aligned], second[aligned])
    assert aligned.sum(dim=1).tolist() == [2, 2, 0]
