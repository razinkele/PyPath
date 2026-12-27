"""A run on a grid reports a crash by the rule of ``rsim_run``.

``rsim_run_spatial`` returned ``crash_year`` -1 and no crashed group whatever
happened on the grid. The rule is ``rsim_run``'s (a living group below a
fraction of its own base biomass at a month's end), applied to the biomass
summed over the patches.
"""

import warnings

import numpy as np

from pypath.core.ecosim import CRASH_FRACTION, rsim_run
from tests.spatial_chain_support import (
    BASE,
    PHYTO,
    TOP,
    chain_scenario,
    run_on_grid,
)


def test_a_run_at_rest_reports_no_crash():
    out = run_on_grid(chain_scenario())

    assert out.crash_year == -1
    assert out.crashed_groups == set()


def test_a_rare_group_at_its_base_has_not_crashed_on_a_grid():
    out = run_on_grid(chain_scenario(top=4e-5))

    assert np.asarray(out.out_Biomass)[:, TOP].min() > 0.99 * 4e-5
    assert out.crash_year == -1
    assert out.crashed_groups == set()


def test_a_collapse_on_a_grid_is_reported_as_the_plain_run_reports_it():
    scenario = chain_scenario()
    # the producer loses its production from month 11 on
    scenario.forcing.ForcedSearch[10:, PHYTO] = 1e-9

    out = run_on_grid(scenario)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = rsim_run(scenario)

    phyto = np.asarray(out.out_Biomass)[:, PHYTO]
    floor = BASE[PHYTO - 1] * CRASH_FRACTION
    assert phyto[11] > floor > phyto[12], "it falls below its floor in month 12"
    assert out.crash_year == 1
    assert out.crashed_groups == {PHYTO}
    assert (plain.crash_year, plain.crashed_groups) == (1, {PHYTO})


def test_a_total_that_is_not_a_number_counts_as_fallen():
    """``rsim_run``'s month loops hold such a biomass at the engine's floor
    and report the group; a grid run keeps the value, so the rule reads it."""
    from pypath.core.ecosim import _crash_floor, _first_crash

    base = np.array([1.0, 2.0, 10.0, 50.0, 100.0])  # Outside, 3 living, detritus
    monthly = np.tile(base, (26, 1))
    monthly[14:, 2] = np.nan  # in the second year

    crash_year, groups = _first_crash(monthly, _crash_floor(base), 3, start_year=1)

    assert (crash_year, groups) == (2, {2})
