"""One verdict on a run's crash, for the toast and for the status card.

The core flags a crash in the first month a living group's biomass is below
its crash level, and names the groups that were below theirs then. Whether
such a group "recovered" is decided here, once: it ended the run above a
share of its own baseline biomass. An absolute level calls a naturally small
group lost when it is back where it started, and a large one recovered at a
fraction of a percent of its start.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

from pypath_shiny.config import THRESHOLDS

#: Groups named in a message before "+n more".
MAX_NAMED = 3


class CrashVerdict(NamedTuple):
    """The crash of one run: its year, the groups, and those that came back."""

    year: int
    crashed: tuple[str, ...]
    recovered: tuple[str, ...]

    @property
    def all_recovered(self) -> bool:
        return len(self.recovered) == len(self.crashed)


def ended_recovered(end_biomass: float, baseline: float | None = None) -> bool:
    """True when a group ended above the recovery share of its baseline.

    A group without a usable baseline (none, zero, not a number) is judged
    by an absolute level, ``THRESHOLDS.crash_threshold`` read as t/km2.
    """
    if baseline is not None and math.isfinite(baseline) and baseline > 0:
        return end_biomass > THRESHOLDS.recovery_threshold * baseline
    return end_biomass > THRESHOLDS.crash_threshold


def crash_verdict(output: Any, params: Any) -> CrashVerdict | None:
    """The verdict on *output*, a run of *params*; None when nothing crashed.

    Groups come in model order: ``crashed_groups`` is a set of Ecosim
    indices (1-based, "Outside" at 0), as ``spname`` and ``B_BaseRef`` are.
    """
    if output.crash_year <= 0:
        return None
    baseline = getattr(params, "B_BaseRef", None)
    end = output.end_state.Biomass
    crashed, recovered = [], []
    for group in sorted(int(g) for g in output.crashed_groups):
        name = str(params.spname[group])
        crashed.append(name)
        base = (
            float(baseline[group])
            if baseline is not None and len(baseline) > group
            else None
        )
        if ended_recovered(float(end[group]), base):
            recovered.append(name)
    return CrashVerdict(int(output.crash_year), tuple(crashed), tuple(recovered))


def crash_message(verdict: CrashVerdict) -> tuple[str, str]:
    """``(level, text)`` for a verdict; the level is "info" or "warning".

    Information only when every group came back: one group left behind is a
    crash, however many others recovered.
    """
    names = list(verdict.crashed)
    if not names:
        return "warning", f"Population crash in year {verdict.year}."
    shown = ", ".join(names[:MAX_NAMED])
    if len(names) > MAX_NAMED:
        shown += f", +{len(names) - MAX_NAMED} more"
    if verdict.all_recovered:
        return (
            "info",
            f"Low biomass detected in year {verdict.year}: {shown}. "
            "Recovered by the end of the run: check the plots for details.",
        )
    if verdict.recovered:
        outcome = (
            f"{len(verdict.recovered)} of {len(names)} recovered by the end of the run."
        )
    else:
        outcome = "Not recovered by the end of the run."
    return "warning", f"Population crash in year {verdict.year}: {shown}. {outcome}"
