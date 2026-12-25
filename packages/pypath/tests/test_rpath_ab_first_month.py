"""The first Adams-Bashforth month under the Rpath rule set, against Rpath.

Rpath's ``Adams_run`` starts from the derivative at the start state, which
``rsim.run`` hands to it. Its first month is therefore an Euler step for
the groups it integrates (``3 f - f`` of the same derivative), and the
groups it marks as fast go half-way to their equilibrium in every month,
the first included: ``(1 - SORWT) * biomeq + SORWT * B``, with SORWT 0.5.

PyPath took one RK4 step of a whole month for every group instead. Under
the Rpath rule set RK4 solves no group at equilibrium, so a pool that turns
over hundreds of times a year met an explicit step twelve times too long
for it whenever the first month was not at balance: here the detritus went
to the state floor (1e-11 of its base) and came back by halves over the
next months.

The reference is a five-group model without stanzas in Rpath 1.1.0
(``scripts/extract_rpath_ab_first_month.R``): phytoplankton, two mussel
groups and detritus are fast by Rpath's rule, the crab is integrated, and
the crab's other mortality is 1.5 times its base in months 1 to 3.

Under the EwE rule set the first month stays an RK4 step: there RK4 solves
the fast groups at equilibrium inside the step, and EwE has no
Adams-Bashforth to compare with.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pypath.core import ecosim_fast
from pypath.core.adjustments import adjust_forcing
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.core.params import create_rpath_params

REFERENCE = (
    Path(__file__).parent
    / "data"
    / "rpath_reference"
    / "ecosim"
    / "biomass_ab_first_month.csv"
)
GROUPS = ["Phyto", "Juv", "Adult", "Crab", "Det"]
CRAB, DET = 4, 5
# the crab's other mortality in months 1 to 3, as a multiple of its base
RISE = 1.5


def _scenario(rule="rpath"):
    """The model of the R script, with the crab's mortality raised."""
    params = create_rpath_params(GROUPS + ["Fleet"], [1, 0, 0, 0, 2, 3])
    model = params.model
    model["Biomass"] = [100.0, 15.0, 27.0, 1.0, 10.0, np.nan]
    model["PB"] = [50.0, 1.94, 1.75, 1.0, np.nan, np.nan]
    model["QB"] = [np.nan, 13.0, 8.0, 4.0, np.nan, np.nan]
    model["BioAcc"] = [0.0, 0.0, 0.0, 0.0, 0.0, np.nan]
    model["Unassim"] = [0.0, 0.2, 0.2, 0.2, 0.0, np.nan]
    model["Det"] = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    model["Fleet"] = [0.0, 0.0, 0.0, 0.0, 0.0, np.nan]
    model["Fleet.disc"] = [0.0, 0.0, 0.0, 0.0, 0.0, np.nan]
    diet = params.diet
    diet.loc[diet["Group"] == "Phyto", ["Juv", "Adult"]] = 1.0
    diet.loc[diet["Group"] == "Juv", "Crab"] = 0.5
    diet.loc[diet["Group"] == "Adult", "Crab"] = 0.5
    scenario = rsim_scenario(
        rpath(params), params, years=range(1, 3), fast_group_rule=rule
    )
    return adjust_forcing(
        scenario, "ForcedMort", "Crab", sim_year=1, sim_month=range(1, 4), value=RISE
    )


@pytest.fixture(params=["python", "compiled derivative", "compiled loop"])
def run(request, monkeypatch):
    """``run(scenario, method)``: the biomass rows, through one of the three
    Adams-Bashforth paths of ``rsim_run``."""
    path = request.param
    built = []
    if path == "python":
        monkeypatch.setattr(ecosim_fast, "AB_ENABLED", False)
    else:
        pytest.importorskip("numba")
        if path == "compiled derivative":
            monkeypatch.setattr(
                ecosim_fast.CompiledRun, "build", classmethod(lambda *a, **k: None)
            )
        else:
            build = ecosim_fast.CompiledRun.build.__func__

            def spy(cls, *args, **kwargs):
                compiled = build(cls, *args, **kwargs)
                built.append(compiled is not None)
                return compiled

            monkeypatch.setattr(ecosim_fast.CompiledRun, "build", classmethod(spy))

    def _run(scenario, method="AB"):
        del built[:]
        out = np.asarray(rsim_run(scenario, method=method).out_Biomass)
        if path == "compiled loop":
            assert built == [True], "the month loop was not compiled"
        return out

    return _run


def test_the_fast_groups_are_rpath_s():
    """Rpath's marks for this model, which the reference was made with."""
    flags = np.asarray(_scenario().params.NoIntegrate)[1:6]
    assert dict(zip(GROUPS, flags != 0)) == {
        "Phyto": True,
        "Juv": True,
        "Adult": True,
        "Crab": False,
        "Det": True,
    }


def test_the_run_is_rpath_s_from_the_first_month(run):
    """Row for row: ``Adams_run`` writes the biomass a month starts with, and
    so does ``rsim_run`` (its row 0 is the start)."""
    reference = pd.read_csv(REFERENCE)[GROUPS].to_numpy(dtype=float)
    biomass = run(_scenario())[: len(reference), 1:6]
    error = np.abs(biomass - reference) / reference
    month, group = np.unravel_index(np.argmax(error), error.shape)
    assert error.max() < 1e-9, (
        f"{GROUPS[group]} after {month} months: {biomass[month, group]:.12g}, "
        f"Rpath {reference[month, group]:.12g}"
    )


def test_an_integrated_group_takes_an_euler_step_in_the_first_month(run):
    """The crab loses half its other mortality more than it gains: with a
    P/B of 1 and nothing eating it, 0.5 a year, a twelfth of it in month 1."""
    biomass = run(_scenario())
    assert biomass[1, CRAB] / biomass[0, CRAB] == pytest.approx(
        1.0 - (RISE - 1.0) / 12.0, rel=1e-12, abs=0.0
    )


def test_a_fast_group_goes_towards_its_equilibrium_in_the_first_month(run):
    """The detritus gains what the crab loses more: a few parts in 100,000,
    where an explicit step of a month sent it to the floor."""
    biomass = run(_scenario())
    change = biomass[1, DET] / biomass[0, DET] - 1.0
    assert 0.0 < change < 1e-4


def test_the_ewe_rule_set_keeps_its_rk4_month(run):
    """Under the EwE rule set the first Adams-Bashforth month is the RK4
    month of that rule set, which solves the fast groups inside the step."""
    scenario = _scenario("ewe")
    assert np.array_equal(run(scenario, "AB")[1, 1:6], run(scenario, "RK4")[1, 1:6])
