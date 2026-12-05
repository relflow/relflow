"""Public `relflow` SDK surface.

The top-level package exports the constructors and helpers used by most
applications: `Model(...)` for model construction, tensorfield
request constructors such as `Category` and `Number`, data modules, schema
mutation predicates, and the `@preprocess` and `@postprocess` decorators.
"""

from typing import TYPE_CHECKING, Any

from lightning.pytorch.callbacks import EarlyStopping

from relflow import presets as presets
from relflow._version import __version__
from relflow.data.modules import (
    ArrowDataModule,
    ArrowInput,
    CustomDataModule,
    DuckDBDataModule,
    PolarsDataModule,
    StratumConfig,
    SyntheticDataModule,
)
from relflow.data.processors import (
    Postprocessor,
    PostprocessorInput,
    Preprocessor,
    PreprocessorInput,
    PreprocessorProvider,
    PreprocessorResult,
    postprocess,
    preprocess,
)
from relflow.data.ragged import RaggedField
from relflow.data.sources import source
from relflow.inference.callback import Writer
from relflow.inspection import check, inspect
from relflow.leaves import (
    TENSORFIELDS,
    BatchContext,
    Context,
    DecoderBase,
    EmbedderBase,
    Extension,
    RequestBase,
    TensorFieldBase,
    TensorInput,
)
from relflow.leaves.audio import Request as Audio
from relflow.leaves.boolean import Request as Boolean
from relflow.leaves.category import Request as Category
from relflow.leaves.coordinates import Request as Coordinates
from relflow.leaves.duration import Request as Duration
from relflow.leaves.enum import Request as Enum
from relflow.leaves.group import Request as Group
from relflow.leaves.hashable import Request as Hash
from relflow.leaves.image import Request as Image
from relflow.leaves.number import Request as Number
from relflow.leaves.ordinal import Request as Ordinal
from relflow.leaves.period import Request as Period
from relflow.leaves.quantile import Request as Quantile
from relflow.leaves.set import Request as Set
from relflow.leaves.shared.jitter import Jitter
from relflow.leaves.shared.vocabulary import VocabularySyncCallback
from relflow.leaves.text import Request as Text
from relflow.leaves.vector import Request as Vector
from relflow.leaves.video import Request as Video
from relflow.model.checkpoint import RollbackCheckpoint
from relflow.model.mutations import MutationLockCallback, RuntimePlacementCallback
from relflow.model.root import (
    Model,
    OptimizerConfig,
    Scheduler,
    SchedulerConfig,
    SchedulerOptions,
)
from relflow.schema.enums import (
    Component,
    Metric,
    Overflow,
    OverflowInput,
    State,
    Strata,
    StrataInput,
    TensorKey,
)
from relflow.schema.experiment import (
    NodeAttribute,
    NodePredicate,
    NodeSelector,
    Schema,
    SchemaField,
    TreeFieldInput,
    predicate,
    where,
)
from relflow.schema.mixer import Conv, Transformer
from relflow.schema.reduction import Attention, Mean, ReductionConfig
from relflow.schema.structure import Branch
from relflow.schema.tasks import Contrast, Forecast, Reconstruction, Task, contrast, forecast, reconstruct
from relflow.schema.tree import Address, HideInput, Leaf
from relflow.schema.twigs import Index, Twig
from relflow.training.averaging import EMA
from relflow.training.optimizers import adamw

if TYPE_CHECKING:
    from relflow.inference.deployment import (  # noqa: F401
        Accelerator,
        Deployment,
        Input,
        JSONBackend,
        ModelSource,
        UpdateOperation,
    )

# Serving names resolve lazily through ``__getattr__`` and stay out of ``__all__``
# so star imports succeed without the serving extra.
_SERVING_EXPORTS = {
    "Accelerator",
    "Deployment",
    "Input",
    "JSONBackend",
    "ModelSource",
    "UpdateOperation",
}


def __getattr__(name: str) -> Any:
    if name not in _SERVING_EXPORTS:
        raise AttributeError(f"module 'relflow' has no attribute {name!r}")

    try:
        from relflow.inference import deployment
    except ModuleNotFoundError as error:
        if error.name in {"fastapi", "orjson", "pydantic_settings", "uvicorn"}:
            raise ModuleNotFoundError(
                f"relflow.{name} requires the serving extra; install with `uv add 'relflow[serving]'`."
            ) from error
        raise

    value = getattr(deployment, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_SERVING_EXPORTS])


__all__ = [
    "__version__",
    "Address",
    "Attention",
    "Audio",
    "Branch",
    "BatchContext",
    "Boolean",
    "ArrowDataModule",
    "ArrowInput",
    "Category",
    "Component",
    "Context",
    "Conv",
    "Coordinates",
    "CustomDataModule",
    "DuckDBDataModule",
    "Enum",
    "EarlyStopping",
    "EMA",
    "DecoderBase",
    "EmbedderBase",
    "Group",
    "Hash",
    "Schema",
    "Image",
    "Index",
    "Jitter",
    "Leaf",
    "Metric",
    "Task",
    "Reconstruction",
    "reconstruct",
    "Forecast",
    "forecast",
    "Contrast",
    "contrast",
    "HideInput",
    "Mean",
    "Model",
    "MutationLockCallback",
    "NodeAttribute",
    "NodePredicate",
    "NodeSelector",
    "Number",
    "Ordinal",
    "Duration",
    "Quantile",
    "OptimizerConfig",
    "Overflow",
    "OverflowInput",
    "Extension",
    "Period",
    "PolarsDataModule",
    "Postprocessor",
    "PostprocessorInput",
    "Preprocessor",
    "PreprocessorInput",
    "PreprocessorProvider",
    "PreprocessorResult",
    "RaggedField",
    "RequestBase",
    "ReductionConfig",
    "RollbackCheckpoint",
    "RuntimePlacementCallback",
    "Set",
    "SchedulerConfig",
    "Scheduler",
    "SchedulerOptions",
    "SchemaField",
    "SyntheticDataModule",
    "Strata",
    "StrataInput",
    "StratumConfig",
    "TENSORFIELDS",
    "TensorFieldBase",
    "TensorInput",
    "TensorKey",
    "Text",
    "State",
    "Transformer",
    "TreeFieldInput",
    "Twig",
    "Vector",
    "Video",
    "VocabularySyncCallback",
    "Writer",
    "adamw",
    "check",
    "inspect",
    "predicate",
    "postprocess",
    "preprocess",
    "presets",
    "where",
    "source",
]
