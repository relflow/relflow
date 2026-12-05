"""Public data modules over one Arrow-backed loader."""

from __future__ import annotations

from relflow.data.geometry import Retain
from relflow.data.modules.arrow import ArrowDataModule, ArrowInput, ArrowSource, ArrowStream, ArrowUnit
from relflow.data.modules.base import StratumConfig
from relflow.data.modules.custom import CustomDataModule
from relflow.data.modules.duckdb import DuckDBDataModule
from relflow.data.modules.polars import PolarsDataModule
from relflow.data.modules.synthetic import SyntheticDataModule

__all__ = [
    "ArrowDataModule",
    "ArrowInput",
    "ArrowSource",
    "ArrowStream",
    "ArrowUnit",
    "CustomDataModule",
    "DuckDBDataModule",
    "PolarsDataModule",
    "Retain",
    "StratumConfig",
    "SyntheticDataModule",
]
