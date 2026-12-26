"""Confusion matrix and per-label precision/recall for label-style suites.

A label suite is one where every case's ``expected`` is a single string (a
class such as ``billing``). Results do not store expected values, so the
suite file supplies them by case id.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Suite
from .runner import RunResult

OTHER = "(other)"
"""Column for outputs that are not one of the suite's labels."""


def _norm(text: str) -> str:
    return text.strip().casefold()


@dataclass(frozen=True)
class LabelStats:
    label: str
    support: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True)
class ConfusionMatrix:
    prompt_id: str
    model_id: str
    labels: list[str]
    counts: dict[tuple[str, str], int]
    """(expected, predicted) -> number of cases; predicted may be ``OTHER``."""

    def count(self, expected: str, predicted: str) -> int:
        return self.counts.get((expected, predicted), 0)

    def label_stats(self) -> list[LabelStats]:
        out = []
        for label in self.labels:
            tp = self.count(label, label)
            support = sum(self.count(label, p) for p in self.labels + [OTHER])
            predicted = sum(self.count(e, label) for e in self.labels)
            precision = tp / predicted if predicted else None
            recall = tp / support if support else None
            if precision is None or recall is None or precision + recall == 0:
                f1 = None if precision is None or recall is None else 0.0
            else:
                f1 = 2 * precision * recall / (precision + recall)
            out.append(LabelStats(label, support, precision, recall, f1))
        return out

    def macro_f1(self) -> float:
        """Mean F1 over labels with support; a label never predicted counts as 0."""
        scores = [s.f1 or 0.0 for s in self.label_stats() if s.support]
        return sum(scores) / len(scores) if scores else 0.0


def label_map(suite: Suite) -> dict[str, str]:
    """case id -> expected label. Raises if the suite is not label-style."""
    labels = {}
    for case in suite.cases:
        if not isinstance(case.expected, str):
            raise ValueError(
                f"case {case.id!r}: confusion needs a single string label as 'expected'"
            )
        labels[case.id] = case.expected
    return labels


def confusion_matrices(run: RunResult, suite: Suite) -> list[ConfusionMatrix]:
    expected = label_map(suite)
    labels = sorted({_norm(v) for v in expected.values()})
    groups: dict[tuple[str, str], dict[tuple[str, str], int]] = {}
    for r in run.results:
        if r.case_id not in expected:
            continue
        want = _norm(expected[r.case_id])
        got = _norm(r.output)
        got = got if got in labels else OTHER
        counts = groups.setdefault((r.prompt_id, r.model_id), {})
        counts[(want, got)] = counts.get((want, got), 0) + 1
    return [
        ConfusionMatrix(prompt_id, model_id, labels, counts)
        for (prompt_id, model_id), counts in sorted(groups.items())
    ]


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def markdown_confusion(matrix: ConfusionMatrix) -> str:
    columns = matrix.labels + ([OTHER] if any(p == OTHER for _, p in matrix.counts) else [])
    lines = [
        f"### {matrix.prompt_id} / {matrix.model_id} (macro F1 {matrix.macro_f1():.2f})",
        "",
        "| expected \\ predicted | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for label in matrix.labels:
        cells = [str(matrix.count(label, p)) for p in columns]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "| label | support | precision | recall | F1 |", "|---|---:|---:|---:|---:|"]
    for s in matrix.label_stats():
        lines.append(
            f"| {s.label} | {s.support} | {_pct(s.precision)} | {_pct(s.recall)} | {_pct(s.f1)} |"
        )
    return "\n".join(lines) + "\n"
