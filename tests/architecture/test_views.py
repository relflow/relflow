import torch

import relflow as rf
from relflow.architecture.views import crops, draws, pairs
from relflow.structs.enums import Strata
from relflow.structs.tree import Address

ROWS, SIZE, DEPTH = 3, 10, 4
LENGTHS = torch.tensor([10, 6, 0])


def draw(ordinal: int = 0) -> torch.Generator:
    return draws(
        seed=0, strata=Strata.train, epoch=0, ordinal=ordinal, address=Address("/h"), device=torch.device("cpu")
    )


def cut(*, mask: float = 0.0, positions: bool = True):
    present = torch.arange(SIZE) < LENGTHS.unsqueeze(1)
    # The value of a token is its source row, so aligned rows can be compared.
    tokens = torch.arange(SIZE, dtype=torch.float32).reshape(1, SIZE, 1).expand(ROWS, SIZE, DEPTH) + 1.0
    views = crops(
        tokens=tokens.masked_fill(~present.unsqueeze(-1), 0.0),
        present=present,
        positions=torch.arange(SIZE).expand(ROWS, SIZE) if positions else None,
        task=rf.contrast(width=4, overlap=0.5, mask=mask),
        generator=draw(),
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
    views = crops(
        tokens=torch.ones(1, 8, DEPTH),
        present=present,
        positions=None,
        task=rf.contrast(width=5, mask=0.0),
        generator=draw(),
    )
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
    first, second, aligned = pairs(mixed=mixed, views=views)
    assert first.shape == (ROWS, 4, DEPTH) and aligned.shape == (ROWS, 4)
    assert torch.equal(first[aligned], second[aligned])
    assert aligned.sum(dim=1).tolist() == [2, 2, 0]


def test_draws_replay_for_a_batch_and_differ_between_batches_without_the_global_generator():
    state = torch.get_rng_state()
    assert torch.equal(torch.rand(5, generator=draw(1)), torch.rand(5, generator=draw(1)))
    assert not torch.equal(torch.rand(5, generator=draw(1)), torch.rand(5, generator=draw(2)))
    assert torch.equal(torch.get_rng_state(), state)
