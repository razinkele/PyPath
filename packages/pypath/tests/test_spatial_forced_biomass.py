"""A forced biomass is held on a grid, as ``rsim_run`` holds it.

``rsim_run`` puts a forced group's state at the forced value before and after
each month's step, so its output is the forced series. On a grid the forced
value only entered the derivative, which reads it as the group's density in
every patch: the state went its own way and the output was not the series.
"""

import warnings

import numpy as np
import pytest

import pypath.spatial.integration as si
from pypath.core.ecosim import rsim_run
from pypath.spatial import rsim_run_spatial
from tests.spatial_chain_support import (
    N_PATCHES,
    N_YEARS,
    TOP,
    ZOO,
    chain_grid,
    chain_scenario,
    run_on_grid,
)

N_MONTHS = 12 * N_YEARS
FROM = 6  # the forcing starts in the seventh month
#: the derivative's kernels: (all patches at once, compiled, compiled month)
PATHS = {
    "per-patch": (False, False, False),
    "batched": (True, False, False),
    "compiled": (True, True, False),
    "compiled month": (True, True, True),
}


def _force_the_top_predator(scenario):
    series = 2.0 * (1.0 + 0.5 * np.sin(np.arange(N_MONTHS) / 6.0))
    scenario.forcing.ForcedBio[FROM:, TOP] = series[FROM:]
    return series


def _plain(scenario):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_run(scenario)


def test_the_output_of_a_grid_run_is_the_forced_series():
    scenario = chain_scenario()
    series = _force_the_top_predator(scenario)

    out = run_on_grid(scenario)

    top = np.asarray(out.out_Biomass)[:, TOP]
    np.testing.assert_allclose(top[FROM + 1 :], series[FROM:], rtol=1e-12)
    # row m is the end of month m: the months before the forcing are free
    np.testing.assert_allclose(top[: FROM + 1], 2.0, rtol=1e-6)


@pytest.mark.parametrize("path", list(PATHS))
def test_the_series_is_held_whichever_kernel_steps_the_month(path, monkeypatch):
    batched, fast, month = PATHS[path]
    monkeypatch.setattr(si, "USE_BATCHED_DERIV", batched)
    monkeypatch.setattr(si, "USE_FAST_BATCHED", fast)
    monkeypatch.setattr(si, "USE_FAST_MONTH", month)
    scenario = chain_scenario()
    series = _force_the_top_predator(scenario)

    out = run_on_grid(scenario)

    np.testing.assert_allclose(
        np.asarray(out.out_Biomass)[FROM + 1 :, TOP], series[FROM:], rtol=1e-12
    )


def test_a_forced_group_has_the_forced_density_in_every_patch():
    """As the derivative reads it: one value everywhere, so each of the
    equal patches holds its share of the forced biomass."""
    scenario = chain_scenario()
    series = _force_the_top_predator(scenario)

    out = run_on_grid(scenario)

    by_patch = np.asarray(out.out_Biomass_spatial)[FROM + 1 :, TOP, :]
    np.testing.assert_allclose(
        by_patch, np.repeat(series[FROM:, None] / N_PATCHES, N_PATCHES, axis=1)
    )


def test_patches_of_unequal_area_hold_the_forced_biomass_by_their_area():
    """The same density in a patch three times as large is three times the
    biomass: the shares are the areas', not one in three each."""
    scenario = chain_scenario()
    series = _force_the_top_predator(scenario)
    ecospace = chain_grid(scenario)
    ecospace.grid.patch_areas = np.array([1.0, 2.0, 3.0])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = rsim_run_spatial(scenario, ecospace=ecospace)

    by_patch = np.asarray(out.out_Biomass_spatial)[FROM + 1 :, TOP, :]
    np.testing.assert_allclose(
        by_patch, series[FROM:, None] * np.array([1.0, 2.0, 3.0]) / 6.0
    )
    np.testing.assert_allclose(
        np.asarray(out.out_Biomass)[FROM + 1 :, TOP], series[FROM:], rtol=1e-12
    )


def test_on_one_patch_a_forced_run_is_the_ecosim_run():
    scenario = chain_scenario()
    _force_the_top_predator(scenario)

    grid = run_on_grid(scenario, n_patches=1)

    living = slice(1, scenario.params.NUM_LIVING + 1)
    np.testing.assert_allclose(
        np.asarray(grid.out_Biomass)[:, living],
        np.asarray(_plain(scenario).out_Biomass)[:, living],
        rtol=1e-12,
    )


def test_a_forced_collapse_is_reported_on_a_grid_as_in_the_plain_run():
    scenario = chain_scenario()
    scenario.forcing.ForcedBio[18:, ZOO] = 1e-6  # from the second year's July

    out = run_on_grid(scenario)
    plain = _plain(scenario)

    assert (plain.crash_year, plain.crashed_groups) == (2, {ZOO})
    assert (out.crash_year, out.crashed_groups) == (2, {ZOO})
