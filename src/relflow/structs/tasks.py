"""Learning task declarations, their ownership of answers and their compatibility."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import singledispatch
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, Self, TypeAlias, TypeVar, override

import pydantic

from relflow.structs.enums import Overflow, Token

if TYPE_CHECKING:
    from relflow.structs.structure import Branch
    from relflow.structs.tree import Address


def check_probability(value: Any) -> float:
    if not isinstance(value, float):
        raise TypeError(f"expected a float probability, got {value!r}")
    return value


Probability: TypeAlias = Annotated[float, pydantic.Field(ge=0.0, le=1.0), pydantic.BeforeValidator(check_probability)]


def check_ignore(value: Any) -> tuple[str, ...]:
    names = (value,) if isinstance(value, str) else value
    if not isinstance(names, (tuple, list)) or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"ignore requires a direct child name or tuple of names, got {value!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"ignore requires distinct direct child names, got {value!r}")
    return tuple(names)


Names: TypeAlias = Annotated[tuple[str, ...], pydantic.BeforeValidator(check_ignore)]


@dataclass(frozen=True, slots=True)
class Selection:
    """One action on selected field positions in the Arrow data pipeline.

    ``last=k`` selects the final ``k`` rows of each collection in every stratum, so a branch reads ``k`` rows beyond
    its ``length``. At prediction those are the trailing rows in which every ``only`` child is null. ``known``
    children must hold values there. ``last=0`` selects no final rows.
    """

    action: Literal["hide", "predict", "reconstruct"]
    query: str | None = None
    rate: float | None = None
    span: int | None = None
    ignore: tuple[str, ...] = ()
    ablate: bool = False
    fields: int | None = None
    only: tuple[str, ...] = ()
    last: int = 0
    known: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        """Direct children this selection refers to."""
        return (*self.ignore, *self.only, *self.known)

    @property
    def scoped(self) -> bool:
        """Whether ``ignore`` or ``only`` limits the direct children this selection reaches."""
        return bool(self.ignore or self.only)

    def covers(self, *, name: str | None) -> bool:
        """Return whether a direct child receives this selection; ``only`` narrows it, ``ignore`` exempts."""
        return name not in self.ignore and (not self.only or name in self.only)

    @property
    def sampled(self) -> bool:
        return self.rate is not None or self.fields is not None

    @property
    def skips_input(self) -> bool:
        return self.action == "predict" or self.ablate


TaskType = TypeVar("TaskType", bound="Task")
DECLARATIONS: dict[str, type[Task]] = {}


class Task(pydantic.BaseModel):
    """A typed learning objective. Both tasks must accept a proposed combination."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")
    kind: str
    # Tasks sharing an objective can use the same pristine answer and per-leaf loss.
    shared_objective: ClassVar[str | None] = None

    @staticmethod
    def register(declaration: type[TaskType]) -> type[TaskType]:
        """Register a distinct serialized kind so the task's contract survives schema copies."""
        kind = declaration.model_fields["kind"].default
        if not isinstance(kind, str) or not kind or kind == "supervised":
            raise ValueError("an explicit task needs a distinct string kind; supervised is reserved for predict=True")
        if kind in DECLARATIONS and DECLARATIONS[kind] is not declaration:
            raise ValueError(f"task kind {kind!r} is already registered")
        DECLARATIONS[kind] = declaration
        return declaration

    def conflict(self, other: Task, *, shared: frozenset[str]) -> str | None:
        """Return a reason to reject the pair. By default each task owns its answers exclusively."""
        if self.shared_objective is not None and self.shared_objective == other.shared_objective:
            return None
        return "both tasks claim the same answers" if shared else None

    def validate_placement(self, *, site: Literal["root", "branch", "leaf"], address: str | None) -> None:
        """Check the node kind and, once bound, its absolute schema address.

        A reusable leaf is checked with ``address=None`` before it has a parent.
        Building or editing the tree checks each declaration at its full address.
        """

    def validate_branch(self, *, branch: Branch) -> None:
        """Check the bounds and direct children of the branch that declares this task.

        Args:
            branch: The branch that declares this task.

        Raises:
            ValueError: The branch or its children cannot carry the task.
        """

    @property
    def extra_rows(self) -> int:
        """Rows the declaring branch reads beyond its ``length``."""
        return 0


@singledispatch
def selection(task: Task) -> Selection | None:
    """Compile an implemented task for the field pipeline independently of its compatibility contract."""
    raise ValueError(f"task {task.kind!r} has no execution implementation for field objectives")


@singledispatch
def hidden(task: Task) -> Selection | None:
    """Compile the hide rule a task needs beside its answers; most tasks need none."""
    return None


class Supervised(Task):
    """One implicit task for all predict=True declarations in a model."""

    kind: Literal["supervised"] = "supervised"


@selection.register
def supervise(task: Supervised) -> Selection:
    return Selection("predict")


SUPERVISED = Supervised()


@Task.register
class Reconstruction(Task):
    """Beta self-supervised task that learns to recover selected input values."""

    kind: Literal["reconstruct"] = "reconstruct"
    shared_objective: ClassVar[str | None] = "reconstruct"
    rate: Probability | None = None
    query: str | None = None
    span: Annotated[pydantic.StrictInt, pydantic.Field(gt=0)] | None = None
    ignore: Names = ()
    ablate: pydantic.StrictBool = False
    fields: Annotated[pydantic.StrictInt, pydantic.Field(gt=0)] | None = None

    @pydantic.model_validator(mode="after")
    def check_selection(self) -> Self:
        if self.span is not None and self.rate is None:
            raise ValueError("reconstruct(span=...) requires a rate for sampling row spans")
        if self.query is not None:
            from relflow.data.query import compile

            compile(self.query)
        return self

    def validate_placement(self, *, site: Literal["root", "branch", "leaf"], address: str | None) -> None:
        if site == "leaf":
            leaf = f"leaf '{address}'" if address is not None else "a leaf"
            if self.fields is not None or self.ignore:
                option = "fields" if self.fields is not None else "ignore"
                raise ValueError(
                    f"reconstruct({option}=...) requires a branch or model with child fields. Received {leaf}."
                )
            if self.span is not None:
                raise ValueError(f"reconstruct(span=...) requires a child branch with repeated rows. Received {leaf}.")
        if site == "root" and self.span is not None:
            raise ValueError("reconstruct(span=...) selects repeated child branch rows; the model root is a singleton")


@selection.register
def reconstruct_fields(task: Reconstruction) -> Selection | None:
    if task.rate == 0.0:
        return None
    return Selection(
        "reconstruct",
        task.query,
        None if task.rate == 1.0 else task.rate,
        task.span,
        task.ignore,
        ablate=task.ablate,
        fields=task.fields,
    )


def reconstruct(
    *,
    rate: float | None = None,
    query: str | None = None,
    span: int | None = None,
    ignore: str | tuple[str, ...] = (),
    ablate: bool = False,
    fields: int | None = None,
) -> Reconstruction:
    """Create an opt-in self-supervised reconstruction task (beta).

    Select observations by Boolean query, sampling probability, or a run of child branch rows.
    Omit selectors to reconstruct every observation. A branch can exempt direct children by name.
    With ``ablate=True``, selected coordinates leave the encoder and keep their original positions as answers.
    On a model or branch, ``fields=N`` samples up to N distinct active descendant leaves per batch.
    The selected leaves share the owner's row selection. Other leaves remain available as context.
    """
    if isinstance(ignore, list):
        raise TypeError("reconstruct(ignore=...) expects a direct child name or a tuple of names")
    return Reconstruction(
        rate=rate,
        query=query,
        span=span,
        ignore=(ignore,) if isinstance(ignore, str) else ignore,
        ablate=ablate,
        fields=fields,
    )


@Task.register
class Forecast(Task):
    """Predict the most recent rows of a child branch from the rows before them."""

    kind: Literal["forecast"] = "forecast"
    horizon: Annotated[pydantic.StrictInt, pydantic.Field(gt=0)]
    targets: tuple[str, ...]
    known: tuple[str, ...] = ()

    @pydantic.field_validator("targets", "known", mode="before")
    @classmethod
    def check_names(cls, value: Any, info: pydantic.ValidationInfo) -> tuple[str, ...]:
        """Coerce a child name or a sequence of names to a tuple of names.

        Args:
            value: One name or a tuple or list of names.
            info: Validation context that names the field.

        Returns:
            The names as a tuple.

        Raises:
            ValueError: A name is not a nonempty string.
        """
        names = (value,) if isinstance(value, str) else value
        if not isinstance(names, (tuple, list)) or any(not isinstance(name, str) or not name for name in names):
            message = f"forecast({info.field_name}=...) requires a direct child name or tuple of names, got {value!r}"
            raise ValueError(message)
        return tuple(names)

    @pydantic.model_validator(mode="after")
    def check_roles(self) -> Self:
        """Require at least one target and children that appear in one role only.

        Returns:
            The validated task.

        Raises:
            ValueError: ``targets`` is empty, a role repeats a name, or a name is both a target and known.
        """
        if not self.targets:
            message = "forecast(targets=...) requires at least one direct child name to predict"
            raise ValueError(message)
        for role in ("targets", "known"):
            names = getattr(self, role)
            if len(set(names)) != len(names):
                message = f"forecast({role}=...) requires distinct direct child names, got {names!r}"
                raise ValueError(message)
        both = sorted(set(self.targets) & set(self.known))
        if both:
            message = (
                f"forecast children {both} are both targets and known; a known covariate stays visible in the "
                "forecast rows, so list each child in only one of targets and known"
            )
            raise ValueError(message)
        return self

    @override
    def validate_placement(self, *, site: Literal["root", "branch", "leaf"], address: str | None) -> None:
        if site == "branch":
            return
        owner = "the model root" if site == "root" else f"leaf '{address}'"
        message = (
            f"forecast(...) requires a child branch with repeated rows, received {owner}; "
            "declare it on a Branch(length=...) that holds the history"
        )
        raise ValueError(message)

    @property
    @override
    def extra_rows(self) -> int:
        return self.horizon

    @override
    def validate_branch(self, *, branch: Branch) -> None:
        from relflow.data.query import origin
        from relflow.structs.tree import Leaf

        where = f"branch '{branch.address or branch.name}'"
        if branch.length is None or branch.overflow not in (Overflow.tail, Overflow.random):
            message = (
                f"{where} declares forecast(...), which reads the most recent rows; set a finite length with "
                f'overflow="tail" or "random", got length={branch.length!r} overflow={branch.overflow!r}'
            )
            raise ValueError(message)
        children = {child.name: child for child in branch.fields}
        leaves = sorted(str(name) for name, child in children.items() if isinstance(child, Leaf))
        wrong = [
            (role, name)
            for role in ("targets", "known")
            for name in getattr(self, role)
            if not isinstance(children.get(name), Leaf)
        ]
        if wrong:
            role, name = wrong[0]
            message = f"{where} forecast {role} must be direct leaf children, got {name!r}; choose from {leaves}"
            raise ValueError(message)
        ancestral = [
            (child, expression)
            for child in children.values()
            if isinstance(child, Leaf) and child.name in (*self.targets, *self.known)
            for expression in child.queries()
            if origin(expression, address=str(child.address))[0]
        ]
        if ancestral:
            leaf, expression = ancestral[0]
            message = (
                f"leaf '{leaf.address}' reads {expression!r} from an ancestor row; a forecast target or known "
                "covariate must read its own row, so derive the value in a Preprocessor"
            )
            raise ValueError(message)
        if sum(isinstance(task, Forecast) for task in branch.declared_tasks) > 1:
            message = f"{where} declares more than one forecast(...); use one forecast per branch"
            raise ValueError(message)


@selection.register
def forecast_rows(task: Forecast) -> Selection:
    """Compile the reconstruct rule that answers the targets in the trailing ``horizon`` rows.

    Args:
        task: Forecast declaration.

    Returns:
        The selection of the answers.
    """
    return Selection("reconstruct", only=task.targets, last=task.horizon, known=task.known)


@hidden.register
def forecast_context(task: Forecast) -> Selection:
    """Compile the hide rule for the trailing ``horizon`` rows, sparing the targets and known children.

    Args:
        task: Forecast declaration.

    Returns:
        The selection of the hidden observations.
    """
    return Selection("hide", ignore=(*task.targets, *task.known), last=task.horizon)


def forecast(*, horizon: int, targets: str | tuple[str, ...], known: str | tuple[str, ...] = ()) -> Forecast:
    """Create a task that predicts the most recent ``horizon`` rows of a child branch.

    The branch needs a finite ``length`` and ``overflow="tail"`` or ``"random"``. Training, validation and test read
    ``length + horizon`` rows per collection and hide every leaf in the last ``horizon`` rows except the ``known``
    children; only ``targets`` are supervised. At prediction the future rows are the trailing rows whose targets are
    all null, at most ``horizon``, with ``known`` values present.

    Args:
        horizon: Number of final rows to predict.
        targets: Direct leaf child, or children, to predict.
        known: Direct leaf children that stay visible in the forecast rows.

    Returns:
        The forecast task.
    """
    return Forecast(horizon=horizon, targets=targets, known=known)


@Task.register
class Contrast(Task):
    """Learn the rows of a step branch by contrasting two crops of each history during training."""

    kind: Literal["contrast"] = "contrast"
    width: Annotated[pydantic.StrictInt, pydantic.Field(gt=0)] | None = None
    overlap: Annotated[float, pydantic.Field(gt=0.0, lt=1.0)] = 0.5
    mask: Annotated[float, pydantic.Field(ge=0.0, lt=1.0)] = 0.5
    weight: Annotated[float, pydantic.Field(gt=0.0)] = 1.0

    def fitting(self, rows: int | None) -> int:
        """Return the widest crop whose two windows fit in ``rows`` rows at this overlap, at most 128 rows."""
        if rows is None:
            return 128
        return max(1, min(128, math.floor(rows / (2 - self.overlap))))

    @override
    def validate_placement(self, *, site: Literal["root", "branch", "leaf"], address: str | None) -> None:
        if site == "branch":
            return
        owner = "the model root" if site == "root" else f"leaf '{address}'"
        message = (
            f"contrast(...) requires a child branch with tokens='rows', received {owner}; "
            "declare it on a Branch(length=..., tokens='rows') that holds the history"
        )
        raise ValueError(message)

    @override
    def validate_branch(self, *, branch: Branch) -> None:
        where = f"branch '{branch.address or branch.name}'"
        if branch.tokens is not Token.rows:
            message = (
                f"{where} declares contrast(...), which crops one token per row; "
                f"set tokens='rows', got tokens={str(branch.tokens)!r}"
            )
            raise ValueError(message)
        if sum(isinstance(task, Contrast) for task in branch.declared_tasks) > 1:
            message = f"{where} declares more than one contrast(...); use one contrast per branch"
            raise ValueError(message)


@selection.register
def contrast_rows(task: Contrast) -> None:
    """Contrast hides and answers nothing in the data pipeline, so it compiles no field selection."""
    return None


def contrast(*, width: int | None = None, overlap: float = 0.5, mask: float = 0.5, weight: float = 1.0) -> Contrast:
    """Create a task that contrasts two crops of the history of a step branch.

    Training encodes two windows of ``width`` rows of every record through the branch sequence mixer, pulls the
    same row of both windows together and pushes other rows and other records apart, at every time scale. The full
    record still reaches the parent branch and decoders. A record shorter than ``width`` is masked, not padded
    with data. Records are compared only within the batch of each device.

    Args:
        width: Rows in each crop. ``None`` takes the widest two crops that fit in the capacity of the branch at
            this overlap, at most 128 rows.
        overlap: Fraction of the width the two crops share at least, strictly between 0 and 1.
        mask: Probability that a row is hidden in a crop, from 0 inclusive to 1 exclusive. Each crop draws its own
            hidden rows, so matching rows cannot be found by comparing raw inputs.
        weight: Factor applied to the loss against the other objectives.

    Returns:
        The contrast task.
    """
    return Contrast(width=width, overlap=overlap, mask=mask, weight=weight)


def restore_task(value: Any) -> Task:
    """Restore the concrete declaration from its persisted kind at the schema boundary."""
    if isinstance(value, Task) and DECLARATIONS.get(value.kind) is type(value):
        return value
    kind = value.get("kind") if isinstance(value, Mapping) else value
    if isinstance(kind, str) and kind in DECLARATIONS:
        return DECLARATIONS[kind].model_validate(value)
    raise ValueError(
        f"unknown explicit task kind {kind!r}. Choose from {sorted(DECLARATIONS)} or declare predict=True for supervision"
    )


TaskValue: TypeAlias = Annotated[pydantic.SerializeAsAny[Task], pydantic.BeforeValidator(restore_task)]
TaskInput: TypeAlias = TaskValue | tuple[TaskValue, ...] | None


@dataclass(frozen=True, slots=True)
class BoundTask:
    """A task with the schema addresses that declare it and the active leaves it teaches."""

    task: Task
    owners: tuple[Address, ...]
    targets: tuple[Address, ...]


def validate(tasks: tuple[BoundTask, ...]) -> None:
    """Skip mutually compatible standard contracts. A custom contract can veto any peer."""
    if len(tasks) < 2:
        return
    groups: dict[str | None, list[tuple[BoundTask, frozenset[str]]]] = {}
    for right in tasks:
        group = right.task.shared_objective if type(right.task).conflict is Task.conflict else None
        targets: frozenset[str] = frozenset(right.targets)
        for other_group, peers in groups.items():
            if group is not None and group == other_group:
                continue
            for left, left_targets in peers:
                shared = left_targets & targets
                reason = left.task.conflict(right.task, shared=shared) or right.task.conflict(left.task, shared=shared)
                if reason:
                    overlaps = f" at {', '.join(sorted(shared))}" if shared else ""
                    raise ValueError(
                        f"task conflict between {left.task.kind} on {', '.join(left.owners)} and "
                        f"{right.task.kind} on {', '.join(right.owners)}: {reason}{overlaps}"
                    )
        groups.setdefault(group, []).append((right, targets))
