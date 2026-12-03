"""Scorers grade one model output against a case. Every score is in [0, 1]."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jsonschema


@dataclass(frozen=True)
class Score:
    scorer: str
    value: float
    passed: bool
    detail: str = ""


ScorerFn = Callable[[str, Any, dict[str, Any]], Score]


def _norm(text: str, options: dict[str, Any]) -> str:
    if options.get("strip", True):
        text = text.strip()
    if not options.get("case_sensitive", False):
        text = text.casefold()
    return text


def _as_list(expected: Any) -> list[str]:
    if expected is None:
        return []
    if isinstance(expected, list | tuple):
        return [str(e) for e in expected]
    return [str(expected)]


def exact_match(output: str, expected: Any, options: dict[str, Any]) -> Score:
    """Pass if the output equals the expected value (or any of a list of accepted values)."""
    accepted = _as_list(options.get("expected", expected))
    if not accepted:
        raise ValueError("exact_match needs an expected value")
    hit = _norm(output, options) in {_norm(a, options) for a in accepted}
    return Score("exact_match", float(hit), hit, "" if hit else f"expected one of {accepted}")


def contains(output: str, expected: Any, options: dict[str, Any]) -> Score:
    """Fraction of expected substrings found. ``mode: any`` passes on the first hit."""
    needles = _as_list(options.get("values", expected))
    if not needles:
        raise ValueError("contains needs expected substrings")
    haystack = _norm(output, options)
    found = [n for n in needles if _norm(n, options) in haystack]
    if options.get("mode", "all") == "any":
        passed = bool(found)
        value = float(passed)
    else:
        value = len(found) / len(needles)
        passed = value == 1.0
    missing = [n for n in needles if n not in found]
    return Score("contains", value, passed, "" if passed else f"missing {missing}")


def regex(output: str, expected: Any, options: dict[str, Any]) -> Score:
    """Pass if ``pattern`` (or the expected value) matches. ``fullmatch: true`` anchors it."""
    pattern = options.get("pattern", expected)
    if not pattern:
        raise ValueError("regex needs a pattern")
    flags = 0 if options.get("case_sensitive", False) else re.IGNORECASE
    compiled = re.compile(str(pattern), flags | re.DOTALL)
    text = output.strip()
    hit = bool(compiled.fullmatch(text) if options.get("fullmatch") else compiled.search(text))
    return Score("regex", float(hit), hit, "" if hit else f"no match for {pattern!r}")


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def parse_json_output(output: str) -> Any:
    """Parse JSON from a model output, tolerating a surrounding Markdown code fence."""
    text = output.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    return json.loads(text)


def json_schema(output: str, expected: Any, options: dict[str, Any]) -> Score:
    """Pass if the output parses as JSON and validates against ``schema``."""
    schema = options.get("schema")
    if not isinstance(schema, dict):
        raise ValueError("json_schema needs a 'schema' option")
    try:
        data = parse_json_output(output)
    except json.JSONDecodeError as exc:
        return Score("json_schema", 0.0, False, f"invalid JSON: {exc.msg}")
    errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(data), key=str)
    if errors:
        path = "/".join(str(p) for p in errors[0].absolute_path) or "<root>"
        return Score("json_schema", 0.0, False, f"{path}: {errors[0].message}")
    return Score("json_schema", 1.0, True)


SCORERS: dict[str, ScorerFn] = {
    "exact_match": exact_match,
    "contains": contains,
    "regex": regex,
    "json_schema": json_schema,
}


def get_scorer(name: str) -> ScorerFn:
    try:
        return SCORERS[name]
    except KeyError:
        raise ValueError(f"unknown scorer {name!r}; available: {sorted(SCORERS)}") from None
