"""A group has crashed when it falls far below its own base biomass.

``crash_year`` and ``crashed_groups`` tell where a run collapsed. The check
compared every group's biomass with one absolute number (1e-4), so a group
whose base biomass is smaller than that was reported as crashed in the first
year of a run in which nothing moves; and since only the first crash is kept,
a real collapse later in the run went unreported. The shipped Lithuanian
Coast scenario has such a group (juvenile perch, 4.2e-5 t/km2).

The floor is now a fraction of each group's own base biomass. The month loop
holds biomass at 1e-10, so a group whose floor would lie below that has
crashed when it is found there.
"""

import warnings

import numpy as np
import pytest

from pypath.core import ecosim_fast
from pypath.core.ecopath import rpath
from pypath.core.ecosim import CRASH_FRACTION, EPSILON, rsim_run, rsim_scenario
from pypath.core.params import create_rpath_params
from pypath.examples import example_ecosim_scenario

RARE, ZOO, PHYTO, DET = 1, 2, 3, 4  # spname indices (0 = Outside)
RARE_BASE = 4e-5  # t/km2: below the old absolute threshold of 1e-4
N_YEARS = 3

needs_numba = pytest.mark.skipif(
    not ecosim_fast.ENABLED, reason="the compiled loop needs numba"
)
LOOPS = [
    pytest.param(False, id="python-loop"),
    pytest.param(True, id="compiled-loop", marks=needs_numba),
]


def _scenario(top=RARE_BASE):
    """A food chain; its top group is rare unless ``top`` says otherwise."""
    params = create_rpath_params(["Rare", "Zoo", "Phyto", "Det"], [0, 0, 1, 2])
    m = params.model
    m["Biomass"] = [top, 10.0, 50.0, 100.0]
    m["PB"] = [0.8, 8.0, 60.0, np.nan]
    m["QB"] = [4.0, 30.0, np.nan, np.nan]
    m["EE"] = np.nan  # Ecopath solves EE: a balanced base state
    m["BioAcc"] = 0.0
    m["Unassim"] = [0.2, 0.2, 0.0, 0.0]
    m["Det"] = [1.0, 1.0, 1.0, 0.0]
    # diet rows: Rare, Zoo, Phyto, Det, Import
    params.diet["Rare"] = [0.0, 1.0, 0.0, 0.0, 0.0]
    params.diet["Zoo"] = [0.0, 0.0, 0.7, 0.3, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_scenario(
            rpath(params), params, years=range(1, N_YEARS + 1), fast_group_rule="rpath"
        )


def _run(scenario, compiled, monkeypatch, method="RK4"):
    monkeypatch.setattr(ecosim_fast, "ENABLED", compiled and ecosim_fast.ENABLED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_run(scenario, method=method)


def _first_crash(scenario, out):
    """The year and groups of the first month end with a living group below
    CRASH_FRACTION of its base, from the run's own biomass."""
    p = scenario.params
    living = np.arange(1, p.NUM_LIVING + 1)
    base = np.asarray(p.B_BaseRef, dtype=float)[living]
    biomass = np.asarray(out.out_Biomass, dtype=float)[1:, living]
    low = biomass < CRASH_FRACTION * base
    months = np.nonzero(low.any(axis=1))[0]
    if months.size == 0:
        return -1, set()
    first = int(months[0])
    year = scenario.start_year + first // 12
    return year, {int(g) for g in living[low[first]]}


@pytest.mark.parametrize("compiled", LOOPS)
@pytest.mark.parametrize("method", ["RK4", "AB"])
def test_a_rare_group_at_its_base_has_not_crashed(method, compiled, monkeypatch):
    scenario = _scenario()

    out = _run(scenario, compiled, monkeypatch, method)

    rare = np.asarray(out.out_Biomass)[:, RARE]
    assert rare.min() > 0.99 * RARE_BASE, "the group stays at its base"
    assert out.crash_year == -1
    assert out.crashed_groups == set()


@pytest.mark.parametrize("compiled", LOOPS)
def test_a_collapse_is_reported_beside_a_rare_group(compiled, monkeypatch):
    scenario = _scenario()
    # Zoo (base 10) is held at a millionth of a tonne from month 19 on
    scenario.forcing.ForcedBio[18:, ZOO] = 1e-6

    out = _run(scenario, compiled, monkeypatch)

    zoo = np.asarray(out.out_Biomass)[:, ZOO]
    assert zoo[18] > 5.0 and zoo[-1] < 1e-3, "Zoo collapses in the second year"
    year, groups = _first_crash(scenario, out)
    assert ZOO in groups and year == 2
    assert out.crash_year == year
    assert out.crashed_groups == groups


@pytest.mark.parametrize("compiled", LOOPS)
def test_a_crash_is_a_fall_below_a_fraction_of_the_groups_own_base(
    compiled, monkeypatch
):
    scenario = _scenario(top=2.0)  # no rare group here
    # Phyto (base 50) loses its production from month 11 on. At the end of
    # year 1 it is below a ten-thousandth of its base (0.005) and still
    # above 1e-4: one absolute number for every group would see the fall a
    # year later.
    scenario.forcing.ForcedSearch[10:, PHYTO] = 1e-9

    out = _run(scenario, compiled, monkeypatch)

    phyto = np.asarray(out.out_Biomass)[:, PHYTO]
    assert 1e-4 < phyto[12] < 50.0 * CRASH_FRACTION
    assert phyto[11] > 50.0 * CRASH_FRACTION
    assert out.crash_year == 1
    assert out.crashed_groups == {PHYTO}
    assert _first_crash(scenario, out) == (1, {PHYTO})


@pytest.mark.parametrize("compiled", LOOPS)
def test_a_group_too_rare_for_its_own_floor_has_crashed_at_the_engines(
    compiled, monkeypatch
):
    # A ten-thousandth of this base (5e-11) is below the 1e-10 at which the
    # month loop holds biomass: the group can never be seen below it.
    scenario = _scenario(top=5e-7)
    scenario.forcing.ForcedMort[12:, RARE] = 50.0  # dies out in year 2

    out = _run(scenario, compiled, monkeypatch)

    rare = np.asarray(out.out_Biomass)[:, RARE]
    assert rare[12] > 0.99 * 5e-7 and rare[-1] == EPSILON
    at_the_floor = int(np.nonzero(rare <= EPSILON)[0][0])
    assert out.crash_year == scenario.start_year + (at_the_floor - 1) // 12 == 2
    assert out.crashed_groups == {RARE}


@pytest.mark.parametrize("compiled", LOOPS)
def test_a_group_that_starts_at_the_engines_floor_has_not_crashed(
    compiled, monkeypatch
):
    # a group entered with next to nothing (a placeholder): it has nowhere to
    # fall, and reporting it would hide a real collapse
    scenario = _scenario(top=5e-11)

    out = _run(scenario, compiled, monkeypatch)

    held = np.asarray(out.out_Biomass)[1:, RARE]
    assert (held == EPSILON).all(), "the run holds the group at its floor"
    assert out.crash_year == -1
    assert out.crashed_groups == set()


def test_the_fraction_is_rpaths_lower_sense_limit():
    assert CRASH_FRACTION == 1e-4
    assert _scenario().params.SENSE_LIMIT[0] == CRASH_FRACTION


@pytest.mark.parametrize("compiled", LOOPS)
def test_the_shipped_lithuanian_coast_run_reports_no_crash(compiled, monkeypatch):
    scenario = example_ecosim_scenario("Lithuanian_Coast")

    out = _run(scenario, compiled, monkeypatch)

    p = scenario.params
    living = slice(1, p.NUM_LIVING + 1)
    base = np.asarray(p.B_BaseRef, dtype=float)[living]
    assert base.min() < 1e-4, "the model has a group rarer than the old threshold"
    lowest = (np.asarray(out.out_Biomass)[:, living] / base).min()
    assert lowest > 0.9, "every group stays near its base"
    assert out.crash_year == -1
    assert out.crashed_groups == set()
