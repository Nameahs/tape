"""Formatting shared by the terminal report and the dashboard. Kept free of pandas so it's cheap to import."""

from __future__ import annotations

import math


def fmt_metric(value: float | None, spec: str, suffix: str = "") -> str:
    """`value` formatted with `spec`, or "n/a" when the metric is undefined (None from JSON, or NaN)."""
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:{spec}}{suffix}"


def fmt_p(p: float) -> str:
    """A permutation p-value to three decimals, or four below 0.001: the smallest p from 2,000 shuffles is
    1/2,001, and printing it as 0.000 would read as an impossible zero."""
    return f"{p:.4f}" if p < 0.001 else f"{p:.3f}"
