"""Biomass forcing of a multi-stanza group is ignored, and the run says so.

The stanza update rebuilds a stanza group's biomass from its age structure
each month, so forced biomass does not hold. Rpath 1.2.0 refuses such
forcing and EwE 6 applies it; PyPath keeps its results and warns.
"""

import warnings

import numpy as np
import pytest

from pypath.core.ecosim import rsim_run
from pypath.examples import example_ecosim_scenario

YEARS = range(1, 3)


def _scenario(rule):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return example_ecosim_scenario(
            "Central_Baltic", years=YEARS, fast_group_rule=rule
        )


def _run(scenario, method):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = rsim_run(scenario, method=method, years=YEARS)
    messages = [str(w.message) for w in caught if "multi-stanza" in str(w.message)]
    return np.asarray(out.out_Biomass), messages


@pytest.mark.parametrize("rule", ["ewe", "rpath"])
@pytest.mark.parametrize("method", ["RK4", "AB"])
def test_forcing_a_stanza_group_warns_and_changes_nothing(rule, method):
    names = [str(n).strip() for n in _scenario(rule).params.spname]
    g = names.index("Ad. Herring")

    plain, plain_msgs = _run(_scenario(rule), method)
    forced_scen = _scenario(rule)
    forced_scen.forcing.ForcedBio[:, g] = 2 * forced_scen.params.B_BaseRef[g]
    forced, msgs = _run(forced_scen, method)

    assert plain_msgs == []
    assert len(msgs) == 1 and "Ad. Herring" in msgs[0] and "dropped" in msgs[0]
    np.testing.assert_array_equal(forced, plain)


def test_forcing_a_simple_group_does_not_warn_and_holds():
    scen = _scenario("ewe")
    names = [str(n).strip() for n in scen.params.spname]
    g = names.index("Seals")
    target = 2 * scen.params.B_BaseRef[g]
    scen.forcing.ForcedBio[:, g] = target
    biomass, msgs = _run(scen, "RK4")
    assert msgs == []
    np.testing.assert_allclose(biomass[1:, g], target)


def test_the_callers_scenario_keeps_its_forcing():
    scen = _scenario("ewe")
    names = [str(n).strip() for n in scen.params.spname]
    g = names.index("Ad. Herring")
    scen.forcing.ForcedBio[:, g] = 5.0
    _run(scen, "RK4")
    assert np.all(scen.forcing.ForcedBio[:, g] == 5.0)
