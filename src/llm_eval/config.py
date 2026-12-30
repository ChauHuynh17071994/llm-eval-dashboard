"""YAML suite format: prompts, models, test cases, scorers and a price table.

A suite is the unit the runner evaluates: every prompt is run against every
model for every case, and each output is graded by the case's scorers.
"""

from __future__ import annotations

import hashlib
import json
import string
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PromptSpec(_Strict):
    """A prompt template. ``{name}`` placeholders are filled from the case vars."""

    id: str
    template: str
    system: str | None = None

    def placeholders(self) -> set[str]:
        names = {f for _, f, _, _ in string.Formatter().parse(self.template) if f}
        if self.system:
            names |= {f for _, f, _, _ in string.Formatter().parse(self.system) if f}
        return names

    def content_hash(self) -> str:
        """Short, stable hash of what is sent to the model (system + template).

        The prompt ``id`` is deliberately excluded: editing the text of a prompt
        changes its hash, renaming it does not.
        """
        payload = json.dumps({"system": self.system, "template": self.template}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def render(self, variables: dict[str, Any]) -> tuple[str | None, str]:
        system = self.system.format(**variables) if self.system else None
        return system, self.template.format(**variables)


class ModelSpec(_Strict):
    """A model to evaluate. ``provider`` selects the backend (``mock`` or ``anthropic``)."""

    id: str
    provider: str
    model: str
    max_tokens: int = Field(default=512, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    params: dict[str, Any] = Field(default_factory=dict)


class ScorerSpec(_Strict):
    """A scorer reference: ``type`` plus scorer-specific options."""

    type: str
    weight: float = Field(default=1.0, gt=0)
    options: dict[str, Any] = Field(default_factory=dict)


class Case(_Strict):
    id: str
    vars: dict[str, Any] = Field(default_factory=dict)
    expected: Any = None
    scorers: list[ScorerSpec] | None = None
    tags: list[str] = Field(default_factory=list)


class Price(_Strict):
    """USD per million tokens."""

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)


class Suite(_Strict):
    name: str
    description: str = ""
    prompts: list[PromptSpec] = Field(min_length=1)
    models: list[ModelSpec] = Field(min_length=1)
    cases: list[Case] = Field(min_length=1)
    scorers: list[ScorerSpec] = Field(default_factory=list)
    pricing: dict[str, Price] = Field(default_factory=dict)
    judge: ModelSpec | None = None
    """Model used by the ``llm_judge`` scorer. Without it, judge scores are skipped."""
    concurrency: int = Field(default=4, gt=0)

    @field_validator("prompts", "models", "cases")
    @classmethod
    def _unique_ids(cls, items: list[Any]) -> list[Any]:
        ids = [item.id for item in items]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate ids: {', '.join(dupes)}")
        return items

    @model_validator(mode="after")
    def _check_references(self) -> Suite:
        for case in self.cases:
            if not (case.scorers or self.scorers):
                raise ValueError(f"case {case.id!r} has no scorers and the suite has no defaults")
            for prompt in self.prompts:
                missing = prompt.placeholders() - case.vars.keys()
                if missing:
                    raise ValueError(
                        f"case {case.id!r} is missing vars {sorted(missing)} "
                        f"used by prompt {prompt.id!r}"
                    )
        return self

    def subset(self, tags: list[str] | None = None, case_ids: list[str] | None = None) -> Suite:
        """Copy of the suite with only the cases that have any of ``tags`` or one of ``case_ids``.

        Both filters are optional; given together a case must match both.
        Unknown case ids and an empty result raise ``ValueError``.
        """
        cases = self.cases
        if case_ids:
            unknown = set(case_ids) - {c.id for c in cases}
            if unknown:
                raise ValueError(f"unknown case ids: {', '.join(sorted(unknown))}")
            cases = [c for c in cases if c.id in case_ids]
        if tags:
            cases = [c for c in cases if set(c.tags) & set(tags)]
        if not cases:
            raise ValueError("no cases match the given --tag/--case filters")
        return self.model_copy(update={"cases": cases})

    def scorers_for(self, case: Case) -> list[ScorerSpec]:
        return case.scorers if case.scorers is not None else self.scorers


def load_suite(path: str | Path) -> Suite:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: suite file must contain a mapping")
    return Suite.model_validate(data)
