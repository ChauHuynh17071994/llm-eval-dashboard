"""Scorers grade one model output against a case. Every score is in [0, 1]."""

from __future__ import annotations

import difflib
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


def _field_equal(got: Any, want: Any, options: dict[str, Any]) -> bool:
    if isinstance(want, int | float) and not isinstance(want, bool):
        try:
            return abs(float(got) - float(want)) <= float(options.get("tolerance", 0.0))
        except (TypeError, ValueError):
            return False
    if isinstance(want, str) and isinstance(got, str):
        return _norm(got, options) == _norm(want, options)
    return got == want


def json_fields(output: str, expected: Any, options: dict[str, Any]) -> Score:
    """Field-level accuracy: fraction of expected top-level fields the output gets right.

    Strings compare case-insensitively, numbers within ``tolerance``. Passes at
    ``pass_threshold`` (default 1.0, i.e. every field correct).
    """
    if not isinstance(expected, dict) or not expected:
        raise ValueError("json_fields needs an expected mapping of field -> value")
    try:
        data = parse_json_output(output)
    except json.JSONDecodeError as exc:
        return Score("json_fields", 0.0, False, f"invalid JSON: {exc.msg}")
    if not isinstance(data, dict):
        return Score("json_fields", 0.0, False, "output is not a JSON object")
    wrong = [k for k, v in expected.items() if not _field_equal(data.get(k), v, options)]
    value = 1 - len(wrong) / len(expected)
    passed = value >= float(options.get("pass_threshold", 1.0))
    return Score("json_fields", value, passed, f"wrong fields: {wrong}" if wrong else "")


def similarity(output: str, expected: Any, options: dict[str, Any]) -> Score:
    """Character-level similarity (difflib ratio, 0-1) to the closest accepted answer.

    For short free-text answers where wording varies a little ("Helsinki,
    Finland" vs "Helsinki Finland"). Passes at ``threshold`` (default 0.8).
    Whitespace runs are collapsed before comparing.
    """
    accepted = _as_list(options.get("expected", expected))
    if not accepted:
        raise ValueError("similarity needs an expected value")
    threshold = float(options.get("threshold", 0.8))

    def clean(text: str) -> str:
        return " ".join(_norm(text, options).split())

    got = clean(output)
    best_ratio, best = max(
        (difflib.SequenceMatcher(None, got, clean(a)).ratio(), a) for a in accepted
    )
    passed = best_ratio >= threshold
    detail = "" if passed else f"best {best_ratio:.2f} vs {best!r} (threshold {threshold})"
    return Score("similarity", best_ratio, passed, detail)


SCORERS: dict[str, ScorerFn] = {
    "exact_match": exact_match,
    "contains": contains,
    "regex": regex,
    "json_schema": json_schema,
    "json_fields": json_fields,
    "similarity": similarity,
}


def get_scorer(name: str) -> ScorerFn:
    try:
        return SCORERS[name]
    except KeyError:
        raise ValueError(f"unknown scorer {name!r}; available: {sorted(SCORERS)}") from None
