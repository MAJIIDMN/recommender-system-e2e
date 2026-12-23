"""Maps (stage, name) to a class, so a YAML file can choose implementations."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from inspect import signature
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_CLASSES: dict[tuple[str, str], type] = {}
# Importing these modules fills the registry.
_BUILTIN = (
    "recsys.data.movielens",
    "recsys.data.synthetic",
    "recsys.retrieval.index",
    "recsys.retrieval.popularity",
    "recsys.retrieval.item_cf",
    "recsys.retrieval.als",
    "recsys.retrieval.two_tower",
    "recsys.ranking.rankers",
    "recsys.rerank.diversity",
)


class SettingsError(ValueError):
    """A setting names something that does not exist or cannot work."""


class StageSpec(BaseModel):
    """`{impl: als, params: {factors: 64}}` in YAML."""

    model_config = ConfigDict(extra="forbid")
    impl: str
    params: dict[str, Any] = Field(default_factory=dict)


def register(stage: str, name: str) -> Callable[[type], type]:
    def add(cls: type) -> type:
        _CLASSES[stage, name] = cls
        return cls

    return add


def create(stage: str, spec: StageSpec, **defaults: Any) -> Any:
    """Build the implementation. `defaults` it has no parameter for are ignored."""
    for module in _BUILTIN:
        import_module(module)
    if (stage, spec.impl) not in _CLASSES:
        known = sorted(name for s, name in _CLASSES if s == stage)
        raise SettingsError(f"unknown {stage} {spec.impl!r}; choose from {', '.join(known)}")
    cls = _CLASSES[stage, spec.impl]
    accepted = {k: v for k, v in defaults.items() if k in signature(cls).parameters}
    try:
        return cls(**accepted | spec.params)
    except (TypeError, ValueError) as e:
        raise SettingsError(f"{stage} {spec.impl!r}: {e}") from e
