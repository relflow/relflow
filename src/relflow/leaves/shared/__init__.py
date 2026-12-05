"""Shared tensorfield helper implementations.

This package contains runtime helpers used by tensorfield extensions, such as
online vocabularies, counters, and their Lightning callbacks. These helpers are
extension implementation details. They may be reused by multiple tensorfield
extensions, but they should not become a second public architecture layer.

Rules for adding helpers here:

1. Keep ownership inside tensorfields.
   Helpers in `tensorfields.shared` should support tensorfield extensions. They
   should not require `architecture`, `data`, `inference`, or orchestration code
   to understand a concrete helper such as `VocabularyState` or `Counter`.

2. Do not leak extension-specific helpers downstream.
   Downstream modules may call generic lifecycle methods on encoding context
   resources, but they must not import helper-specific operations. Prefer a
   generic data-layer hook like
   `share_interprocess_encoding_context(...)`, which duck-types an optional
   `share()` method on each context resource.

3. Use narrow optional protocols for cross-layer behavior.
   `BatchContext.batch(...)` isolates worker encoding from live model resources;
   the extension's registered `bind` component resolves that batch before forward.
   Contexts may expose `share()` for opt-in multiprocessing-safe storage. A
   context whose worker encoding reads only the batch's own data declares
   `isolated = True`; loaders then share it only when a preprocessor requests
   `encoding_context`. Extension-specific operations belong in the helper module
   or its registered component, not in data/root code.

4. Keep multiprocessing lazy and loop-scoped.
   Helper construction must be cheap and local. Creating a `Model` with a
   tensorfield must not start `multiprocessing.Manager`, shared memory, worker
   processes, network connections, or other process-global resources. Activate
   multiprocessing for mutable learned state only when a train dataloader needs
   worker sharing, and return that state to local storage when the fit loop ends.
   Shared state acquires the process's one manager from `interprocess.acquire()`
   and releases it on return, so a model with many fields starts one server.
   An immutable derived-artifact cache may lazily start its local owner at first
   access and share that owner with loader workers through the context protocol.

5. Preserve inference and notebook ergonomics.
   Prediction, validation, docs, notebooks, and realtime serving should work
   without multiprocessing. Loaded or freshly constructed models should use
   local, frozen/read-optimized helper state unless a training loop explicitly
   opts into shared mutable state. Derived-artifact caches may retain a local
   owner for safe read-through caching; cache contents are disposable and do not
   become learned checkpoint state.

6. Keep synchronization extension-owned.
   Batch admission belongs in the extension's `bind` component; loop-level
   synchronization belongs in callbacks registered by the extension. Both may
   inspect concrete helper types. Data modules and the root model only invoke
   generic protocols and attach callbacks through the extension registry.

7. Avoid generic registries for one-off behavior.
   Add a shared abstraction only when multiple tensorfields can use it or when
   a lifecycle hook is truly generic. If the behavior is specific to one
   tensorfield, keep it in that extension module.

8. Make serialization explicit.
   Helper state that affects inference must be included in the owning module's
   checkpoint state. Nonpersistent process resources, batch dictionaries, locks,
   and cached snapshots should be rebuilt or discarded on load.

9. Test the boundary, not only the behavior.
   Tests for helpers should assert that model construction does not activate
   multiprocessing, that train worker paths opt in when needed, that predict
   paths avoid mutable learned-state sharing, and that downstream packages do not import concrete
   helper-specific functions.
"""

from __future__ import annotations

from relflow.leaves.shared.counter import Counter, CounterUpdateCallback
from relflow.leaves.shared.vocabulary import (
    OnlineVocabularyModel,
    VocabularyState,
    VocabularySyncCallback,
)

__all__ = [
    "Counter",
    "CounterUpdateCallback",
    "OnlineVocabularyModel",
    "VocabularyState",
    "VocabularySyncCallback",
]
