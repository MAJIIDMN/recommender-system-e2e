"""Run settings, loaded from YAML. Relative paths resolve against the working directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from recsys.core.registry import SettingsError, StageSpec


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Split(_Strict):
    """Cut points as shares of all events in time order."""

    val_from: float = Field(0.8, gt=0, lt=1)
    test_from: float = Field(0.9, gt=0, lt=1)
    ranker_windows: int = Field(3, ge=1, description="Label windows before validation.")
    window: float = Field(0.1, gt=0, lt=1, description="Length of each label window.")

    @model_validator(mode="after")
    def _ordered(self) -> Split:
        if self.val_from >= self.test_from:
            raise ValueError("split.val_from must come before split.test_from")
        if self.val_from - self.ranker_windows * self.window <= 0:
            raise ValueError("split: the ranker windows leave no events to train retrievers on")
        return self


class Retrieval(_Strict):
    sources: list[StageSpec] = Field(min_length=1)
    per_source: int = Field(200, ge=1, description="Candidates taken from each source.")


class Settings(_Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    seed: int = 0
    threads: int = Field(2, ge=1)
    positive_rating: float = Field(4, description="Ratings at or above this count as a like.")
    models_dir: Path = Path("models")
    source: StageSpec
    split: Split = Split()
    baselines: list[StageSpec] = Field(default_factory=list, description="Evaluated on their own.")
    retrieval: Retrieval
    ranker: StageSpec = StageSpec(impl="lambdarank")
    reranker: StageSpec = StageSpec(impl="none")


def _merge(base: dict[str, Any], top: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in top.items():
        both = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if both else value
    return merged


def load_settings(path: str | Path, overrides: list[str] | None = None) -> Settings:
    """Read YAML, then apply `key.path=value` overrides. Values are parsed as YAML."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    for text in overrides or []:
        key, sep, value = text.partition("=")
        if not sep or not key:
            raise SettingsError(f"override {text!r} is not key.path=value")
        nested: Any = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            nested = {part: nested}
        data = _merge(data, nested)
    return Settings.model_validate(data)
