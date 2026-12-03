"""Token cost calculation from the suite's price table (USD per million tokens)."""

from __future__ import annotations

from collections.abc import Mapping

from .config import Price


def completion_cost(
    pricing: Mapping[str, Price], model: str, input_tokens: int, output_tokens: int
) -> float | None:
    """Return the USD cost of one call, or ``None`` when the model has no price entry.

    ``None`` is deliberate: an unpriced model must show as unknown in reports,
    not as free.
    """
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts must be non-negative")
    price = pricing.get(model)
    if price is None:
        return None
    return (input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok) / 1_000_000


def total_cost(costs: list[float | None]) -> float | None:
    """Sum per-call costs; unknown if any call was unpriced."""
    if any(c is None for c in costs):
        return None
    return sum(c for c in costs if c is not None)
