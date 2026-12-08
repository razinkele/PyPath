"""A fleet's discards that no detritus fate routes still count as catch in
Ecosim: they leave the system through a fishing link to Outside, as they
leave Ecopath's balance."""

import numpy as np
import pytest

from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_scenario
from pypath.core.params import create_rpath_params


def _model(fleet_fate):
    params = create_rpath_params(
        groups=["Phyto", "Zoo", "Detritus", "Trawl"],
        types=[1, 0, 2, 3],
    )
    m = params.model
    m.loc[m["Group"] == "Phyto", ["Biomass", "PB", "EE"]] = [10.0, 50.0, None]
    m.loc[m["Group"] == "Zoo", ["Biomass", "PB", "QB"]] = [5.0, 2.0, 10.0]
    m.loc[m["Group"] == "Detritus", "Biomass"] = 20.0
    m.loc[m["Group"] == "Zoo", "Trawl"] = 0.3
    m.loc[m["Group"] == "Zoo", "Trawl.disc"] = 0.1
    m.loc[m["Group"].isin(["Phyto", "Zoo"]), "Detritus"] = 1.0
    m.loc[m["Group"] == "Trawl", "Detritus"] = fleet_fate
    m.loc[m["Group"] == "Detritus", "Detritus"] = 0.0
    m.loc[m["Group"] == "Zoo", "BioAcc"] = 0.0
    m.loc[m["Group"] == "Zoo", "Unassim"] = 0.2
    params.diet.loc[params.diet["Group"] == "Phyto", "Zoo"] = 1.0
    return params


def _links(fleet_fate):
    params = _model(fleet_fate)
    balanced = rpath(params)
    p = rsim_scenario(balanced, params, years=range(1, 3)).params
    zoo = list(balanced.Group).index("Zoo") + 1
    b = balanced.Biomass[zoo - 1]
    out = {"catch": 0.0, "outside": 0.0, "detritus": 0.0}
    for fr, to, q in zip(p.FishFrom, p.FishTo, p.FishQ):
        if fr == zoo:
            out["catch"] += q * b
            out["outside" if to == 0 else "detritus"] += q * b
    return out


@pytest.mark.parametrize("fate, to_detritus", [(1.0, 0.1), (0.5, 0.05), (0.0, 0.0)])
def test_the_whole_catch_is_fished(fate, to_detritus):
    links = _links(fate)
    assert links["catch"] == pytest.approx(0.4)
    assert links["detritus"] == pytest.approx(to_detritus)
    assert links["outside"] == pytest.approx(0.4 - to_detritus)
    assert np.isfinite(list(links.values())).all()
