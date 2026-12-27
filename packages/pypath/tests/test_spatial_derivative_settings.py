"""The options of an Ecosim run act in a run on a grid too.

``rsim_run_spatial`` builds the derivative's settings itself and left out the
overlap weights (``ScrambleSelf`` and ``HandleSelf``, with the pooling weights
they need), the handling switch and the metabolic model. An Ecosim run changed
with them and a run on a grid did not.

One patch that holds the whole model is the Ecosim run, so the two are
compared there: they agree to the last bit when none of these is set.
"""

import warnings

import numpy as np
import pytest

import pypath.spatial.integration as si
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.core.params import create_rpath_params
from pypath.spatial import EcospaceParams, create_1d_grid, rsim_run_spatial

PHYTO = 4
YEARS = range(1, 4)
#: (all patches at once, compiled)
PATHS = {
    "per-patch": (False, False),
    "batched": (True, False),
    "compiled": (True, True),
}


def _web(fast_group_rule):
    """Two predators share a prey and each of two eats two prey, so the
    overlap weights have something to pool."""
    params = create_rpath_params(
        ["Pred A", "Pred B", "Zoo", "Phyto", "Det"], [0, 0, 0, 1, 2]
    )
    m = params.model
    m["Biomass"] = [2.0, 1.0, 10.0, 50.0, 100.0]
    m["PB"] = [0.8, 1.2, 8.0, 60.0, np.nan]
    m["QB"] = [4.0, 6.0, 30.0, np.nan, np.nan]
    m["EE"] = np.nan
    m["BioAcc"] = 0.0
    m["Unassim"] = [0.2, 0.2, 0.2, 0.0, 0.0]
    m["Det"] = [1.0, 1.0, 1.0, 1.0, 0.0]
    params.diet["Pred A"] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    params.diet["Pred B"] = [0.0, 0.0, 0.6, 0.4, 0.0, 0.0]
    params.diet["Zoo"] = [0.0, 0.0, 0.0, 0.7, 0.3, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario = rsim_scenario(
            rpath(params), params, years=YEARS, fast_group_rule=fast_group_rule
        )
    # something for the options to act on: the producer loses a third of
    # its production from the seventh month
    scenario.forcing.ForcedSearch[6:, PHYTO] = 0.67
    return scenario


def _scramble_overlap(scenario):
    scenario.params.ScrambleSelf[:] = 0.5


def _handling_overlap(scenario):
    scenario.params.DD[1:] = 3.0  # a handling time that matters
    scenario.params.HandleSelf[:] = 0.5


def _handling_switch(scenario):
    scenario.params.HandleSwitch[:] = 2.0


def _metabolic_model(scenario):
    from pypath.core.metabolism import MetabolicModel, TemperatureDependence

    p = scenario.params
    n = p.NUM_GROUPS + 1
    p.MetabolismModel = MetabolicModel(
        base_metabolism=0.2,
        mass_exponent=0.75,
        reference_mass=1.0,
        temperature_dependence=TemperatureDependence(
            q10_coefficient=2.0, reference_temperature=10.0
        ),
        activity_budget=1.0,
    )
    p.MetabolicTemperature = 8.0 + np.arange(n) % 9
    p.MetabolicBodyMass = 0.5 + np.arange(n) % 4


OPTIONS = {
    "scramble overlap": (_scramble_overlap, "rpath"),
    "handling overlap": (_handling_overlap, "rpath"),
    "handling switch, rpath": (_handling_switch, "rpath"),
    "handling switch, ewe": (_handling_switch, "ewe"),
    "metabolic model, rpath": (_metabolic_model, "rpath"),
    "metabolic model, ewe": (_metabolic_model, "ewe"),
}


def _one_patch(scenario):
    ng = scenario.params.NUM_GROUPS + 1
    return EcospaceParams(
        grid=create_1d_grid(n_patches=1),
        habitat_preference=np.ones((ng, 1)),
        habitat_capacity=np.ones((ng, 1)),
        dispersal_rate=np.zeros(ng),
        advection_enabled=np.zeros(ng, dtype=bool),
        gravity_strength=np.zeros(ng),
    )


def _living(out, scenario):
    return np.asarray(out.out_Biomass)[:, 1 : scenario.params.NUM_LIVING + 1]


def _plain(scenario):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _living(rsim_run(scenario), scenario)


def _grid(scenario):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _living(
            rsim_run_spatial(scenario, ecospace=_one_patch(scenario)), scenario
        )


def _set_path(monkeypatch, name):
    batched, fast = PATHS[name]
    monkeypatch.setattr(si, "USE_BATCHED_DERIV", batched)
    monkeypatch.setattr(si, "USE_FAST_BATCHED", fast)
    monkeypatch.setattr(si, "USE_FAST_MONTH", fast)


@pytest.mark.parametrize("rule", ["rpath", "ewe"])
def test_without_the_options_one_patch_is_the_ecosim_run(rule):
    scenario = _web(rule)

    np.testing.assert_array_equal(_grid(scenario), _plain(scenario))


@pytest.mark.parametrize("option", list(OPTIONS))
def test_the_option_changes_the_ecosim_run(option):
    """Otherwise the next test would compare two runs it does not touch."""
    change, rule = OPTIONS[option]
    scenario = _web(rule)
    before = _plain(scenario)
    change(scenario)

    assert np.abs(_plain(scenario) / before - 1.0).max() > 1e-3


@pytest.mark.parametrize("path", list(PATHS))
@pytest.mark.parametrize("option", list(OPTIONS))
def test_with_the_option_one_patch_is_still_the_ecosim_run(option, path, monkeypatch):
    change, rule = OPTIONS[option]
    scenario = _web(rule)
    change(scenario)
    _set_path(monkeypatch, path)

    np.testing.assert_allclose(_grid(scenario), _plain(scenario), rtol=1e-9)


def _kernel_calls(monkeypatch):
    calls = {"deriv_batched": 0, "deriv_spatial_fast": 0, "deriv_vector": 0}
    for name in calls:
        real = getattr(si, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            calls[_name] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(si, name, spy)
    return calls


def test_a_run_without_the_options_keeps_the_all_patch_kernel(monkeypatch):
    """The overlap weights are stored on every scenario, at values that pool
    nothing: handing them over all the same would send every grid run to
    the patch-by-patch loop."""
    scenario = _web("rpath")
    monkeypatch.setattr(si, "USE_FAST_MONTH", False)
    calls = _kernel_calls(monkeypatch)

    _grid(scenario)

    assert calls["deriv_batched"] + calls["deriv_spatial_fast"] > 0
    assert calls["deriv_vector"] == 0
