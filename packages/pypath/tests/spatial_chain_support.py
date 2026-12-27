"""A four-group food chain on a chain of patches, for tests of grid runs.

Top eats Zoo, Zoo eats Phyto and detritus. Balanced with every EE solved, so
the model is at rest and a run that is left alone stays at its base.
"""

import warnings

import numpy as np

from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_scenario
from pypath.core.params import create_rpath_params
from pypath.spatial import EcospaceParams, create_1d_grid, rsim_run_spatial

TOP, ZOO, PHYTO, DET = 1, 2, 3, 4  # spname indices (0 = Outside)
BASE = (2.0, 10.0, 50.0, 100.0)
N_YEARS = 3
N_PATCHES = 3


def chain_scenario(top=BASE[0], fast_group_rule="rpath"):
    """The chain's scenario; ``top`` is the top predator's base biomass."""
    params = create_rpath_params(["Top", "Zoo", "Phyto", "Det"], [0, 0, 1, 2])
    m = params.model
    m["Biomass"] = [top, *BASE[1:]]
    m["PB"] = [0.8, 8.0, 60.0, np.nan]
    m["QB"] = [4.0, 30.0, np.nan, np.nan]
    m["EE"] = np.nan
    m["BioAcc"] = 0.0
    m["Unassim"] = [0.2, 0.2, 0.0, 0.0]
    m["Det"] = [1.0, 1.0, 1.0, 0.0]
    params.diet["Top"] = [0.0, 1.0, 0.0, 0.0, 0.0]
    params.diet["Zoo"] = [0.0, 0.0, 0.7, 0.3, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_scenario(
            rpath(params),
            params,
            years=range(1, N_YEARS + 1),
            fast_group_rule=fast_group_rule,
        )


def chain_grid(scenario, n_patches=N_PATCHES, dispersal=2.0):
    """Equal patches in a row, every group moving at ``dispersal``."""
    ng = scenario.params.NUM_GROUPS + 1
    return EcospaceParams(
        grid=create_1d_grid(n_patches=n_patches, spacing=1.0),
        habitat_preference=np.ones((ng, n_patches)),
        habitat_capacity=np.ones((ng, n_patches)),
        dispersal_rate=np.full(ng, dispersal),
        advection_enabled=np.zeros(ng, dtype=bool),
        gravity_strength=np.zeros(ng),
    )


def run_on_grid(scenario, n_patches=N_PATCHES, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_run_spatial(
            scenario, ecospace=chain_grid(scenario, n_patches), **kwargs
        )
