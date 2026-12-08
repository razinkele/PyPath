"""rsim_run labels each per-gear catch link as landings or discards from the
link's kind, not its destination: discards that leave to Outside (the share
no detritus fate routes, or all discards in a model without detritus) are
still discards."""

import warnings

import numpy as np
import pytest

from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.core.params import create_rpath_params


def _model(fleet_fate):
    """Phyto, Zoo, Detritus and a trawl landing 0.3 and discarding 0.1 of
    Zoo, with the trawl's discards sent to Detritus at ``fleet_fate``."""
    params = create_rpath_params(
        groups=["Phyto", "Zoo", "Detritus", "Trawl"], types=[1, 0, 2, 3]
    )
    m = params.model
    m.loc[m["Group"] == "Phyto", ["Biomass", "PB"]] = [10.0, 50.0]
    m.loc[m["Group"] == "Zoo", ["Biomass", "PB", "QB"]] = [5.0, 2.0, 10.0]
    m.loc[m["Group"] == "Detritus", "Biomass"] = 20.0
    m.loc[m["Group"] == "Zoo", "Trawl"] = 0.3
    m.loc[m["Group"] == "Zoo", "Trawl.disc"] = 0.1
    m.loc[m["Group"].isin(["Phyto", "Zoo"]), "Detritus"] = 1.0
    m.loc[m["Group"] == "Trawl", "Detritus"] = fleet_fate
    m.loc[m["Group"] == "Detritus", "Detritus"] = 0.0
    params.diet.loc[params.diet["Group"] == "Phyto", "Zoo"] = 1.0
    return params


def _no_detritus_model():
    params = create_rpath_params(groups=["Phyto", "Zoo", "Trawl"], types=[1, 0, 3])
    m = params.model
    m.loc[m["Group"] == "Phyto", ["Biomass", "PB"]] = [10.0, 50.0]
    m.loc[m["Group"] == "Zoo", ["Biomass", "PB", "QB"]] = [5.0, 2.0, 10.0]
    m.loc[m["Group"] == "Zoo", "Trawl"] = 0.3
    m.loc[m["Group"] == "Zoo", "Trawl.disc"] = 0.1
    params.diet.loc[params.diet["Group"] == "Phyto", "Zoo"] = 1.0
    return params


def _run(params):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        balanced = rpath(params)
        scenario = rsim_scenario(balanced, params, years=range(1, 3))
        out = rsim_run(scenario, method="AB")
    return out


def _zoo_catch(out):
    """Year-one catch of Zoo per label, from the run's per-gear output."""
    catch = np.asarray(out.out_Gear_Catch, dtype=float)[1:13]
    totals = {"Landings": 0.0, "Discards": 0.0}
    for k, (sp, disp) in enumerate(zip(out.Gear_Catch_sp, out.Gear_Catch_disp)):
        if sp == "Zoo":
            totals[disp] += catch[:, k].sum()
    return totals


@pytest.mark.parametrize("fate", [1.0, 0.5, 0.0])
def test_discards_are_labelled_discards_wherever_they_go(fate):
    totals = _zoo_catch(_run(_model(fate)))
    assert totals["Landings"] == pytest.approx(0.3, rel=1e-3)
    assert totals["Discards"] == pytest.approx(0.1, rel=1e-3)


def test_discards_without_detritus_are_labelled_discards():
    totals = _zoo_catch(_run(_no_detritus_model()))
    assert totals["Landings"] == pytest.approx(0.3, rel=1e-3)
    assert totals["Discards"] == pytest.approx(0.1, rel=1e-3)


def test_parameters_without_the_flag_keep_the_old_label():
    params = _model(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario = rsim_scenario(rpath(params), params, years=range(1, 3))
    scenario.params.FishDiscard = None
    out = rsim_run(scenario, method="AB")
    expected = np.where(scenario.params.FishTo == 0, "Landings", "Discards")
    assert list(out.Gear_Catch_disp) == list(expected)
