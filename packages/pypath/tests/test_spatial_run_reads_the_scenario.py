"""``rsim_run_spatial(scenario)`` runs on the grid the scenario carries.

A scenario has an ``ecospace`` field, which the EwE database reader fills and
``substep_check`` reads. ``rsim_run_spatial`` looked at its own ``ecospace``
argument only, so a scenario with a grid was run as plain Ecosim, with nothing
said, unless the grid was handed over a second time.
"""

import warnings

import numpy as np

from pypath.core.ecosim import rsim_run
from pypath.spatial import rsim_run_spatial

YEARS = range(1, 3)


def _run(scenario, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_run_spatial(scenario, years=YEARS, **kwargs)


def test_a_scenario_that_carries_a_grid_is_run_on_it(spatial_scenario, simple_ecospace):
    scenario, _ = spatial_scenario
    scenario.ecospace = simple_ecospace

    out = _run(scenario)

    by_patch = getattr(out, "out_Biomass_spatial", None)
    assert by_patch is not None, "the run was not spatial"
    assert by_patch.shape[-1] == simple_ecospace.grid.n_patches == 3


def test_the_argument_goes_before_the_scenarios_own_grid(
    spatial_scenario, simple_ecospace, single_patch_ecospace
):
    scenario, _ = spatial_scenario
    scenario.ecospace = simple_ecospace

    out = _run(scenario, ecospace=single_patch_ecospace)

    assert out.out_Biomass_spatial.shape[-1] == 1


def test_a_scenario_without_a_grid_is_plain_ecosim(spatial_scenario):
    scenario, _ = spatial_scenario
    assert scenario.ecospace is None

    out = _run(scenario)

    assert getattr(out, "out_Biomass_spatial", None) is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = rsim_run(scenario, years=YEARS)
    np.testing.assert_array_equal(out.out_Biomass, plain.out_Biomass)
