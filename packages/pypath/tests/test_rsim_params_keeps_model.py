"""Building Ecosim parameters must not change the balanced model.

``rsim_params`` scales a diet that does not sum to 1, import included. It
worked on a copy of the diet, but on a view of the model's own import row,
so every build multiplied the import fraction inside the balanced model once
more: the next scenario built from that model had other base flows. On the
shipped Curonian Lagoon example four builds in a row differed by up to
4.5e-4.
"""

import warnings

import numpy as np
import pytest

from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_params, rsim_run, rsim_scenario
from pypath.core.params import create_rpath_params


@pytest.fixture
def model_with_import():
    """Phyto, Zoo, Det: Zoo's diet is 0.85 Phyto and 0.10 import, 0.95 in all."""
    params = create_rpath_params(["Phyto", "Zoo", "Det"], [1, 0, 2])
    params.model.loc[0, ["Biomass", "PB", "EE"]] = [10.0, 100.0, 0.8]
    params.model.loc[1, ["Biomass", "PB", "QB", "EE"]] = [2.0, 20.0, 100.0, 0.5]
    params.model.loc[2, "Biomass"] = 50.0
    params.model["BioAcc"] = 0.0
    params.model["Unassim"] = [0.0, 0.2, 0.0]
    params.model["Det"] = 1.0
    params.diet["Zoo"] = [0.85, 0.0, 0.0, 0.10]  # Phyto, Zoo, Det, Import
    params.diet["Phyto"] = [0.0, 0.0, 0.0, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = rpath(params)
    assert model.DC[-1, 1] == pytest.approx(0.10)  # the import row is the last
    return model, params


def test_rsim_params_leaves_the_diet_of_the_balanced_model(model_with_import):
    model, _ = model_with_import
    before = np.array(model.DC, copy=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rsim_params(model)
    np.testing.assert_array_equal(model.DC, before)


def test_a_second_build_has_the_base_flows_of_the_first(model_with_import):
    model, _ = model_with_import
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = np.array(rsim_params(model).QQ, copy=True)
        second = rsim_params(model).QQ
    np.testing.assert_array_equal(second, first)


def test_a_second_scenario_runs_as_the_first(model_with_import):
    """What the user saw: the same model, built again, gave another run."""
    model, params = model_with_import
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = rsim_run(rsim_scenario(model, params, years=range(1, 4)))
        second = rsim_run(rsim_scenario(model, params, years=range(1, 4)))
    np.testing.assert_array_equal(second.out_Biomass, first.out_Biomass)
