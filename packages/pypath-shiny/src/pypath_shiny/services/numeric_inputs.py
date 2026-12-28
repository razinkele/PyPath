"""Numeric fields a user can clear.

A Shiny numeric input gives None while its field is empty, and whatever was
typed when that is outside the field's range: a browser does not hold typed
values to ``min`` and ``max``. Code behind a button must check before it
computes, because an error in a reactive effect ends the session.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class NumberField:
    """A numeric field's label and value, and the limits its use needs."""

    label: str
    value: object
    above: float | None = None  # the value must be greater than this
    at_least: float | None = None
    at_most: float | None = None
    whole: bool = False


def _is_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _listed(labels: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    if len(labels) == 1:
        return labels[0]
    return f"{', '.join(labels[:-1])} and {labels[-1]}"


def first_problem(fields: Iterable[NumberField]) -> str | None:
    """Why these fields cannot be computed with, or None when they can.

    Empty fields come first and are named together; a limit is reported only
    once every field holds a number.
    """
    fields = list(fields)
    empty = [f.label for f in fields if not _is_number(f.value)]
    if empty:
        return f"Enter a number for {_listed(empty)}."
    for f in fields:
        if f.whole and float(f.value) != int(f.value):
            return f"{f.label} must be a whole number."
        if f.above is not None and not f.value > f.above:
            return f"{f.label} must be above {f.above:g}."
        if f.at_least is not None and f.value < f.at_least:
            return f"{f.label} must be at least {f.at_least:g}."
        if f.at_most is not None and f.value > f.at_most:
            return f"{f.label} must be at most {f.at_most:g}."
    return None
