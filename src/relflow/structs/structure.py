"""Structured schema nodes that group tensorfield requests."""

from __future__ import annotations

import builtins
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self, TypeAlias, cast

import pydantic

from relflow.structs import declaration
from relflow.structs.enums import (
    AttentionInput,
    AttentionMode,
    Direction,
    DirectionInput,
    Overflow,
    OverflowInput,
    Token,
    TokenInput,
)
from relflow.structs.mixer import Conv, MixerConfig, Transformer
from relflow.structs.reduction import Attention, ReductionConfig
from relflow.structs.tasks import Contrast, Names, TaskInput, selection
from relflow.structs.tree import Field, HideInput, Leaf, Node, Rate, selections
from relflow.structs.twigs import TWIGS, Twig
from relflow.tensorfields import extensions as _extensions  # noqa: F401
from relflow.tensorfields.base import TENSORFIELDS

__all__ = ["Branch", "RequestTypes", "OMITTED"]

RequestTypes: TypeAlias = Leaf

OMITTED = object()


def where(branch: Branch) -> str:
    """Quote the address or name of a branch for an error message, or nothing for an unnamed definition."""
    label = branch.address or branch.name
    return f" '{label}'" if label else ""


def bounds(branch: Branch) -> None:
    """Keep a collection cap and its overflow policy as one configuration."""

    if branch.length is not None and (
        not isinstance(branch.length, int) or isinstance(branch.length, bool) or branch.length < 1
    ):
        raise ValueError(
            f"branch '{branch.address or branch.name}' length must be a positive integer or None, got {branch.length!r}"
        )
    if branch.length is None:
        if branch.overflow is not None:
            raise ValueError(
                f"unbounded branch{where(branch)} cannot configure overflow={branch.overflow!r}; "
                "set a finite length or remove the overflow policy"
            )
    elif branch.overflow is None:
        branch.overflow = Overflow.tail


class BranchMeta(declaration.Declarations, type(Node)):
    """Collect branch children before Pydantic processes configuration fields."""


class Branch(Field, metaclass=BranchMeta):
    """Repeated nested object group in a `relflow` schema.

    Parent keywords supply child names, such as ``amount=rf.Number``. Use a
    ``fields`` mapping for names that collide with configuration options.
    ``length=None`` retains every collection slot and resolves its width per
    batch. A positive integer caps the collection and enables ``overflow`` to
    choose which excess slots to retain. ``overflow="random"`` draws a full,
    contiguous window during training and keeps the tail during validation,
    testing, and prediction. Crops replay from the data seed, epoch, batch
    ordinal, branch address, and parent position within the batch; changing
    batching or row order can change them. ``reduction`` controls the context
    passed to the parent branch. An ``Index`` child positions the records in
    this branch's attention by their index values instead of their order.

    During inference, unbounded collections in untrusted input are a
    denial-of-service (DoS/DDoS) attack vector: requests can exhaust memory or
    compute. Use finite branch lengths and enforce request-size limits before
    parsing public requests. Batch size alone does not bound nested collections.

    ``tokens`` chooses what one sequence token stands for: ``"cells"`` keeps a
    token per leaf of every row and ``"rows"`` pools each row to one token.
    ``mixer`` chooses how the sequence mixes: ``rf.Transformer(n_layers=1)``,
    ``rf.Conv()``, which needs ``tokens="rows"``, or ``None``, which leaves the
    tokens unmixed. ``direction`` sets which
    rows a token may see, needs ``tokens="rows"`` when causal, and applies to
    child branches only. Use
    ``Branch.chronological(...)`` for ordered rows. Children named ``tokens``,
    ``mixer`` or ``direction`` go in ``fields``.

    ``attention`` sets the attention between the fields of one row, and
    ``attention=None`` disables it; the sequence mixer and the reduction keep
    their own settings. ``cross=True`` mixes this branch's fields with a rank-eight
    multiplicative cross. ``ffnx`` multiplies this node's feed-forward hidden width
    and defaults to 8 independently of its parent.
    ``hide`` hides selected rows across descendants, except direct children named by ``ignore``.
    ``ablate`` samples an entire child collection per parent during training.
    ``predict=True`` makes every active descendant leaf a supervised target.
    ``task=rf.reconstruct(...)`` opts into beta self-supervised training on selected descendant values.
    Subclasses may declare children in their class bodies; constructing those
    subclasses configures the enclosing branch without replacing children.
    A bare branch subclass uses its default options, just like a bare leaf class.
    """

    model_config = pydantic.ConfigDict(extra="forbid", validate_default=True)

    type: Annotated[Literal["branch"], pydantic.Field(default="branch")] = "branch"
    query: str | None = None
    attention: AttentionMode | None = AttentionMode.mha
    cross: pydantic.StrictBool = False
    length: Annotated[pydantic.StrictInt | None, pydantic.Field(gt=0)] = None
    overflow: Overflow | None = None
    reduction: ReductionConfig | None = pydantic.Field(default_factory=Attention)
    tokens: Token = Token.cells
    mixer: MixerConfig | None = pydantic.Field(default_factory=Transformer)
    direction: Direction = Direction.bidirectional
    ignore: Names = ()
    fields: list[
        Branch | pydantic.SerializeAsAny[pydantic.InstanceOf[Leaf]] | pydantic.SerializeAsAny[pydantic.InstanceOf[Twig]]
    ] = pydantic.Field(default_factory=list)

    def __init__(
        self,
        *,
        fields: Mapping[str, Branch | Leaf | Twig | builtins.type[Leaf] | builtins.type[Branch] | builtins.type[Twig]]
        | None = None,
        query: str | None = None,
        description: str | None = None,
        embed: bool = False,
        length: int | None = None,
        overflow: OverflowInput | None = None,
        attention: AttentionInput = cast(AttentionInput, OMITTED),
        cross: bool = cast(bool, OMITTED),
        n_heads: int = cast(int, OMITTED),
        ffnx: int = cast(int, OMITTED),
        reduction: ReductionConfig | None = cast(ReductionConfig | None, OMITTED),
        tokens: TokenInput = cast(TokenInput, OMITTED),
        mixer: MixerConfig | None = cast(MixerConfig, OMITTED),
        direction: DirectionInput = cast(DirectionInput, OMITTED),
        dropout: Rate | None = cast(Rate | None, OMITTED),
        hide: HideInput = (),
        ignore: str | tuple[str, ...] = (),
        ablate: float = 0.0,
        predict: bool = False,
        task: TaskInput = None,
        type: Literal["branch"] = "branch",
        **children: Branch | Leaf | Twig | builtins.type[Leaf] | builtins.type[Branch] | builtins.type[Twig],
    ) -> None:
        from relflow.structs.experiment import bind_fields

        fields = declaration.fields(builtins.type(self), fields, children)
        data: dict[str, Any] = dict(
            fields=bind_fields(fields, children),
            query=query,
            description=description,
            embed=embed,
            length=length,
            overflow=overflow,
            attention=attention,
            cross=cross,
            n_heads=n_heads,
            ffnx=ffnx,
            reduction=reduction,
            tokens=tokens,
            mixer=mixer,
            direction=direction,
            dropout=dropout,
            hide=hide,
            ignore=ignore,
            ablate=ablate,
            predict=predict,
            task=task,
            type=type,
        )
        # Pydantic owns ordinary defaults; omitted options remain available for
        # a model preset to fill without replacing explicit defaults or None.
        super().__init__(**{name: value for name, value in data.items() if value is not OMITTED})

    @classmethod
    def chronological(cls, *, length: int | None = None, **options: Any) -> Self:
        """Build a branch of ordered rows with time series defaults.

        The result is a plain ``Branch`` with one token per row
        (``tokens="rows"``), a dilated convolution mixer (``mixer=Conv()``),
        and causal rows (``direction=Direction.causal``). Like every bounded
        branch, it keeps the most recent rows when ``length`` is set. Every
        explicit option replaces its default.

        The causal default suits per-row targets. Classification and other
        whole-series targets need ``direction=rf.Direction.bidirectional``,
        because a causal branch lets no row see the rows after it.

        Args:
            length: Row cap, or ``None`` to keep every row.
            **options: Any other ``Branch`` option, child field or ``fields`` mapping.

        Returns:
            A plain ``Branch``.
        """
        defaults: dict[str, Any] = {"tokens": Token.rows, "mixer": Conv(), "direction": Direction.causal}
        return cls(length=length, **{**defaults, **options})

    @pydantic.field_validator("fields", mode="before")
    @classmethod
    def check_fields(cls, value: Any, info: pydantic.ValidationInfo) -> Any:
        """Resolve serialized leaf requests against the live extension registry."""

        if not isinstance(value, (list, tuple)):
            return value

        fields: list[Any] = []
        for field in value:
            if type(field) is Leaf:
                from relflow.structs.experiment import bind_tree_field

                fields.append(bind_tree_field(cast(str, field.name), field))
                continue
            if not isinstance(field, Mapping):
                fields.append(field)
                continue

            payload = dict(field)
            field_type = payload.get("type")
            if field_type == "branch":
                fields.append(Branch.model_validate(payload, context=info.context))
                continue
            if isinstance(field_type, str) and field_type in TWIGS:
                fields.append(TWIGS[field_type].model_validate(payload))
                continue
            if not isinstance(field_type, str) or field_type not in TENSORFIELDS:
                raise ValueError(f"unknown tensor field type: {field_type}")

            fields.append(TENSORFIELDS[field_type].Request.model_validate(payload, context=info.context))

        return fields

    @pydantic.model_validator(mode="after")
    def check_overflow(self) -> Self:
        bounds(self)
        return self

    @pydantic.model_validator(mode="after")
    def check_implied(self) -> Self:
        """Fill the options that other options imply when they are left unset.

        A Conv mixer, a causal direction and a contrast task each need one token per row, so they imply
        ``tokens="rows"``. A Conv without ``n_blocks`` takes the fewest blocks that see the whole capacity, and a
        contrast without ``width`` takes the widest two crops that fit in it.

        Returns:
            The branch.
        """
        contrast = self.contrast
        if "tokens" not in self.model_fields_set and (
            isinstance(self.mixer, Conv) or self.direction is Direction.causal or contrast is not None
        ):
            self.tokens = Token.rows
        if isinstance(self.mixer, Conv) and self.mixer.n_blocks is None:
            self.mixer = self.mixer.model_copy(update={"n_blocks": Conv.covering(self.capacity)})
        if contrast is not None and contrast.width is None:
            resolved = contrast.model_copy(update={"width": contrast.fitting(self.capacity)})
            if isinstance(self.task, tuple):
                self.task = tuple(resolved if task is contrast else task for task in self.task)
            else:
                self.task = resolved
        return self

    @pydantic.model_validator(mode="after")
    def check_query(self) -> Self:
        if self.query is not None:
            from relflow.data.query import compile

            compile(self.query)
        return self

    @pydantic.model_validator(mode="after")
    def check_rows(self) -> Self:
        """Require every child branch of a branch with row tokens to reduce, so each row pools to one token.

        Returns:
            The branch.

        Raises:
            ValueError: If a child branch has ``reduction=None``.
        """
        if self.tokens is not Token.rows:
            return self
        unreduced = next(
            (field for field in self.fields if isinstance(field, Branch) and field.reduction is None), None
        )
        if unreduced is not None:
            message = (
                f"branch{where(self)} sets tokens='rows', so each row pools to one token, but child "
                f"branch '{unreduced.name}' has reduction=None; set reduction=rf.Attention() or rf.Mean() on it"
            )
            raise ValueError(message)
        return self

    @pydantic.model_validator(mode="after")
    def check_conv(self) -> Self:
        """Require row tokens for a convolution mixer, which convolves over one token per row.

        Returns:
            The branch.

        Raises:
            ValueError: If the mixer is ``Conv`` and the tokens are not ``rows``.
        """
        if isinstance(self.mixer, Conv) and self.tokens is not Token.rows:
            message = (
                f"branch{where(self)} sets tokens='cells' and mixer=Conv(), which convolves over one token per row; "
                "set tokens='rows' or mixer=rf.Transformer()"
            )
            raise ValueError(message)
        return self

    @pydantic.model_validator(mode="after")
    def check_causal(self) -> Self:
        """Require row tokens for a causal direction, which orders one token per row.

        Returns:
            The branch.

        Raises:
            ValueError: If the direction is causal and the tokens are not ``rows``.
        """
        if self.direction is Direction.causal and self.tokens is not Token.rows:
            message = (
                f"branch{where(self)} sets tokens='cells' and direction='causal', which orders one token per row; "
                "set tokens='rows' or direction='bidirectional'"
            )
            raise ValueError(message)
        return self

    def model_post_init(self, __context: object) -> None:
        for field in self.fields:
            field.parent = self

    @property
    def capacity(self) -> int | None:
        """Rows a collection may hold: ``length`` plus the rows tasks read beyond it; ``None`` when unbounded."""
        if self.length is None:
            return None
        return self.length + sum(task.extra_rows for task in self.declared_tasks)

    @property
    def contrast(self) -> Contrast | None:
        """The contrast task declared on this branch, if any."""
        return next((task for task in self.declared_tasks if isinstance(task, Contrast)), None)

    @pydantic.model_validator(mode="after")
    def check_unique_child_names(self) -> Self:
        seen: set[str | None] = set()
        for field in self.fields:
            if field.name is None:
                raise ValueError("branch children require names; supply child keywords or a fields mapping")
            if field.name in seen:
                raise ValueError(f"duplicate field name: {field.name}")
            seen.add(field.name)

        self.validate_exemptions()
        return self

    def validate_exemptions(self) -> None:
        names = {field.name for field in self.fields}
        exemptions = set(self.ignore)
        for task in self.declared_tasks:
            if (rule := selection(task)) is not None:
                exemptions.update(rule.ignore)
        missing = sorted(exemptions - names)
        if missing:
            raise ValueError(
                f"branch '{self.name or '/'}' ignore names unknown direct children {missing}; choose from {sorted(str(name) for name in names)}"
            )

    def post_bind_validate(self) -> None:
        bounds(self)
        self.validate_exemptions()
        for task in self.declared_tasks:
            task.validate_placement(site="root" if self.address == "/" else "branch", address=self.address)
            task.validate_branch(branch=self)
        if self.ablate and self.address == "/":
            raise ValueError("ablate applies to a leaf or child branch; the model root is always present")
        if self.direction != Direction.bidirectional and self.address == "/":
            message = "direction applies to child branches; the model root holds one record"
            raise ValueError(message)
        if self.predict and self.address == "/":
            raise ValueError("predict=True requires a leaf or child branch; select the targets below the model root")
        if not selections(self):
            return None

        active_leaves = [
            descendant
            for descendant in getattr(self, "descendants", ())
            if isinstance(descendant, Leaf) and getattr(descendant, "active", True)
        ]
        if not active_leaves:
            raise ValueError(f"branch '{self.address}' requires active descendant leaves for hide, predict, or task")

        return None
