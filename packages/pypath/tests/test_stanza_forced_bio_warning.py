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


@pytest.mark.parametrize("rule", ["ewe", "rpath"])
def test_ecospace_drops_it_too(rule):
    from pypath.spatial import rsim_run_spatial
    from tests.test_ecospace_new_multistanza import _ecospace, _stanza_rows
    from tests.test_ecospace_new_multistanza import _scenario as reco_scenario
    from tests.test_ecospace_new_multistanza import reco as reco_fixture

    reco = reco_fixture.__wrapped__()
    g = _stanza_rows(reco)[-1]
    plain = reco_scenario(reco, rule)
    ng = plain.params.NUM_GROUPS
    eco = _ecospace(ng, np.ones((ng, 3)), [1.0, 1.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = rsim_run_spatial(plain, ecospace=eco, years=range(1, 3))
    forced = reco_scenario(reco, rule)
    forced.forcing.ForcedBio[:, g] = 2 * forced.params.B_BaseRef[g]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b = rsim_run_spatial(forced, ecospace=eco, years=range(1, 3))
    assert any("multi-stanza" in str(w.message) for w in caught)
    np.testing.assert_array_equal(b.out_Biomass, a.out_Biomass)


def test_a_stanza_group_run_as_a_simple_group_keeps_its_forcing():
    # an entered biomass the age structure does not reproduce: the run uses
    # no age structure (as LT2022's juvenile blue mussels), so forcing holds
    scen = _scenario("ewe")
    names = [str(n).strip() for n in scen.params.spname]
    g = names.index("Ad. Herring")
    scen.start_state.Biomass[g] *= 1.5
    target = 2 * scen.params.B_BaseRef[g]
    scen.forcing.ForcedBio[:, g] = target
    biomass, msgs = _run(scen, "RK4")
    assert msgs == []
    np.testing.assert_allclose(biomass[1:, g], target)


def test_the_output_carries_the_note_on_every_run():
    # the note is data on the output, so a second run in the same process
    # has it too (a warnings filter shows a warning once per location)
    for _ in range(2):
        scen = _scenario("ewe")
        names = [str(n).strip() for n in scen.params.spname]
        g = names.index("Ad. Herring")
        scen.forcing.ForcedBio[:, g] = 5.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = rsim_run(scen, method="RK4", years=YEARS)
        assert len(out.notes) == 1 and "Ad. Herring" in out.notes[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = rsim_run(_scenario("ewe"), method="RK4", years=YEARS)
    assert plain.notes == []


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_an_ecospace_output_carries_the_note(n_jobs):
    from pypath.spatial import rsim_run_spatial
    from tests.test_ecospace_new_multistanza import _ecospace, _stanza_rows
    from tests.test_ecospace_new_multistanza import _scenario as reco_scenario
    from tests.test_ecospace_new_multistanza import reco as reco_fixture

    reco = reco_fixture.__wrapped__()
    g = _stanza_rows(reco)[-1]
    scen = reco_scenario(reco, "ewe")
    ng = scen.params.NUM_GROUPS
    scen.forcing.ForcedBio[:, g] = 2 * scen.params.B_BaseRef[g]
    eco = _ecospace(ng, np.ones((ng, 3)), [1.0, 1.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = rsim_run_spatial(scen, ecospace=eco, years=range(1, 3), n_jobs=n_jobs)
    assert any("multi-stanza" in n for n in out.notes)


def test_concurrent_runs_keep_their_own_notes():
    from concurrent.futures import ThreadPoolExecutor

    def run(forced):
        scen = _scenario("ewe")
        if forced:
            names = [str(n).strip() for n in scen.params.spname]
            scen.forcing.ForcedBio[:, names.index("Ad. Herring")] = 5.0
        return rsim_run(scen, method="RK4", years=YEARS).notes

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, [True, False, True, False]))
    assert [len(n) for n in results] == [1, 0, 1, 0]
