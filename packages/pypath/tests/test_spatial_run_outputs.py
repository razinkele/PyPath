"""What a run on a grid reports beside its monthly biomass.

``rsim_run_spatial`` returned ``annual_Biomass`` as zeros whatever happened
on the grid. It follows from the biomass summed over the patches, which the
run keeps, so it is filled as ``rsim_run`` fills it. Catch on a grid is not
computed (docs/parity/deviations.md, row B5): those tables stay zero.
"""

import numpy as np

from tests.spatial_chain_support import (
    BASE,
    DET,
    N_YEARS,
    PHYTO,
    TOP,
    chain_scenario,
    run_on_grid,
)


def test_annual_biomass_is_the_mean_of_the_years_months():
    scenario = chain_scenario()
    # a run that moves, so that the months of a year differ
    scenario.forcing.ForcedSearch[10:, PHYTO] = 0.5

    out = run_on_grid(scenario)

    monthly = np.asarray(out.out_Biomass)
    assert out.annual_Biomass.shape == (N_YEARS, scenario.params.NUM_GROUPS + 1)
    assert np.ptp(monthly[1:13, PHYTO]) > 1.0, "the first year's months differ"
    for year in range(N_YEARS):
        np.testing.assert_allclose(
            out.annual_Biomass[year],
            monthly[year * 12 + 1 : (year + 1) * 12 + 1].mean(axis=0),
            rtol=1e-12,
        )


def test_at_rest_every_years_mean_is_the_base():
    out = run_on_grid(chain_scenario())

    np.testing.assert_allclose(
        out.annual_Biomass[:, TOP : DET + 1],
        np.tile(BASE, (N_YEARS, 1)),
        rtol=1e-6,
    )


def test_the_catch_tables_of_a_grid_run_are_empty():
    """Recorded as open (deviation B5): a run on a grid computes no catch."""
    out = run_on_grid(chain_scenario())

    assert not np.asarray(out.out_Catch).any()
    assert not np.asarray(out.annual_Catch).any()
