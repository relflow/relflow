"""Shared tensorfield construction for focused extension tests."""

from dataclasses import replace

import pyarrow as pa

from relflow.data.ragged import Sources
from relflow.leaves.base import Context, TensorFieldBase
from relflow.leaves.shared.vocabulary import VocabularyBatch, VocabularyState, canonical
from relflow.schema.enums import Strata
from relflow.schema.experiment import Schema


def tensorize(
    tensorfield: type[TensorFieldBase],
    sources: Sources,
    *,
    schema: Schema,
    context: Context = Context(),
) -> TensorFieldBase:
    """Exercise one field with the caller's salt, encoding against the caller's vocabulary.

    Training admits the batch's unseen labels into that vocabulary, as binding
    the batch would, and the vocabulary's labels become the batch dictionary;
    evaluation labels outside it encode as unavailable.
    """
    state = context.state
    if isinstance(state, VocabularyState):
        if sources.strata == Strata.train:
            labels = state.batch(sources.single().pristine.values)[0].labels.to_pylist()
            with state.lock:
                state.master.extend(label for label in labels if label not in state.master)
        dictionary = canonical(pa.array(list(state.master)))
        context = replace(context, state=VocabularyBatch(labels=dictionary, strip=state.strip, cased=state.cased))
    field, _, _ = tensorfield.new(sources, schema=schema, context=context)
    return field


__all__ = ["tensorize"]
