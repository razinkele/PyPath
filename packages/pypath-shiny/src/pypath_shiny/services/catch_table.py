"""The annual catch table of the Ecosim page: which years it lists.

A run can be 2 or 500 years long. A short run is listed whole; a long one is
thinned so the table stays readable, but never loses its first year (what
the catch was before anything changed) or its last (where the run ended).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

#: Runs up to this length are listed year by year.
EVERY_YEAR_UP_TO = 20
#: A longer run lists every year that is a multiple of this.
LONG_RUN_STEP = 5


def years_shown(n_years: int) -> list[int]:
    """The years (1-based) the table lists for a run of *n_years*."""
    if n_years <= EVERY_YEAR_UP_TO:
        return list(range(1, n_years + 1))
    thinned = set(range(LONG_RUN_STEP, n_years + 1, LONG_RUN_STEP))
    return sorted(thinned | {1, n_years})


def annual_catch_frame(
    annual_catch, names: Sequence[str], n_living: int
) -> pd.DataFrame:
    """Catch by living group for the years :func:`years_shown` lists.

    *annual_catch* and *names* are the engine's: one row per year, and the
    column (the name) at index 0 is "Outside".
    """
    catch = np.asarray(annual_catch, dtype=float)[:, 1 : n_living + 1]
    frame = pd.DataFrame(catch, columns=[str(n) for n in names[1 : n_living + 1]])
    frame.insert(0, "Year", range(1, len(frame) + 1))
    listed = frame["Year"].isin(years_shown(len(frame)))
    return frame[listed].reset_index(drop=True)
