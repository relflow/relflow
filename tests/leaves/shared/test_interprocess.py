"""Shared encoding contexts start one manager per process, and loaders share only what workers read live."""

import pyarrow as pa
import pytest

import relflow as rf
from relflow.leaves.shared import interprocess
from relflow.leaves.shared.vocabulary import OnlineVocabularyModel


class FakeManager:
    def __init__(self) -> None:
        self.shutdowns = 0

    def shutdown(self) -> None:
        self.shutdowns += 1


def test_holders_share_one_manager_until_the_last_release(monkeypatch: pytest.MonkeyPatch):
    started: list[FakeManager] = []
    monkeypatch.setattr(interprocess, "Manager", lambda: started.append(FakeManager()) or started[-1])

    first = interprocess.acquire()
    second = interprocess.acquire()
    interprocess.release()

    assert first is second and len(started) == 1 and first.shutdowns == 0
    interprocess.release()
    assert first.shutdowns == 1 and interprocess.current is None
    with pytest.raises(RuntimeError, match="more often than it was acquired"):
        interprocess.release()


def model() -> rf.Model:
    return rf.Model(preset="small", d_model=8, city=rf.Category, tags=rf.Set, label=rf.Boolean(predict=True))


def rows() -> pa.Table:
    return pa.table({"city": ["a", "b"] * 4, "tags": [["x"], ["y", "z"]] * 4, "label": [True, False] * 4})


def test_worker_loaders_leave_batch_isolated_vocabularies_local(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(interprocess, "acquire", lambda: pytest.fail("no context needs a shared manager"))
    module = model()
    data = rf.ArrowDataModule(model=module, train=rows(), num_workers=2, persistent_workers=False)

    data.train_dataloader()

    assert not any(vocabulary.is_shared for vocabulary in OnlineVocabularyModel.from_model(module).values())


@pytest.mark.integration
def test_context_readers_share_every_context_through_one_manager():
    module = rf.Model(
        preset="small", d_model=8, city=rf.Category, tags=rf.Set, score=rf.Quantile, label=rf.Boolean(predict=True)
    )

    @rf.preprocess
    def known(frame, *, encoding_context):
        assert rf.Category.vocabulary(encoding_context, "/city") is not None
        return frame

    table = rows().append_column("score", pa.array([float(value) for value in range(8)]))
    data = rf.ArrowDataModule(model=module, train=table, preprocessor=known, num_workers=2, persistent_workers=False)

    data.train_dataloader()
    vocabularies = list(OnlineVocabularyModel.from_model(module).values())
    quantile = module.interprocess_encoding_context[rf.Address("score")]
    try:
        assert all(vocabulary.is_shared for vocabulary in vocabularies)
        assert {id(vocabulary.manager) for vocabulary in vocabularies} == {id(quantile.manager)}
        assert interprocess.current is quantile.manager and interprocess.holders == 3
    finally:
        for vocabulary in vocabularies:
            vocabulary.freeze()
        quantile.freeze()
    assert interprocess.current is None and interprocess.holders == 0
