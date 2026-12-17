"""Import every built-in leaf type so each registers itself."""

from relflow.leaves import audio as audio
from relflow.leaves import boolean as boolean
from relflow.leaves import category as category
from relflow.leaves import coordinates as coordinates
from relflow.leaves import duration as duration
from relflow.leaves import enum as enum
from relflow.leaves import fast_text as fast_text
from relflow.leaves import group as group
from relflow.leaves import hashable as hashable
from relflow.leaves import image as image
from relflow.leaves import number as number
from relflow.leaves import ordinal as ordinal
from relflow.leaves import period as period
from relflow.leaves import quantile as quantile
from relflow.leaves import set as set
from relflow.leaves import text as text
from relflow.leaves import vector as vector
from relflow.leaves import video as video

__all__ = [
    "audio",
    "boolean",
    "category",
    "coordinates",
    "duration",
    "enum",
    "fast_text",
    "group",
    "hashable",
    "image",
    "number",
    "ordinal",
    "period",
    "quantile",
    "set",
    "text",
    "vector",
    "video",
]
