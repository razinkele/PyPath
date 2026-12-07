"""The Ecopath page's trophic-level and EE plots pick the living and
detritus groups by type, so a fleet listed early is left out and no group
is dropped."""

import inspect
import warnings

import numpy as np


def _fleet_first():
    from pypath.core.ecopath import rpath
    from pypath.core.params import create_rpath_params

    params = create_rpath_params(["Fleet", "Phyto", "Fish", "Det"], [3, 1, 0, 2])
    m = params.model
    m["Biomass"] = [np.nan, 5.0, 1.0, 10.0]
    m["PB"] = [np.nan, 100.0, 1.0, np.nan]
    m["QB"] = [np.nan, np.nan, 5.0, np.nan]
    m["EE"] = [np.nan] * 4
    m["BioAcc"] = [np.nan, 0.0, 0.0, 0.0]
    m["Unassim"] = [0.0, 0.0, 0.2, 0.0]
    m["Det"] = [0.0, 1.0, 1.0, 0.0]
    params.diet.loc[params.diet["Group"] == "Phyto", "Fish"] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(params)


def test_a_fleet_listed_first_is_left_out():
    from pypath_shiny.pages.ecopath import living_and_dead_groups

    model = _fleet_first()
    names, rows = living_and_dead_groups(model)
    assert names == ["Phyto", "Fish", "Det"]
    np.testing.assert_allclose(np.asarray(model.TL)[rows], [1.0, 2.0, 1.0])


def test_a_block_ordered_model_keeps_its_plot_groups():
    from pypath.core.ecopath import rpath

    from pypath_shiny.pages.ecopath import living_and_dead_groups
    from pypath_shiny.pages.home import build_example_params

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = rpath(build_example_params())
    n = model.NUM_LIVING + model.NUM_DEAD
    names, rows = living_and_dead_groups(model)
    assert names == [str(g) for g in model.Group[:n]]
    np.testing.assert_array_equal(rows, np.arange(n))


def test_an_unbalanced_model_gives_every_group():
    from pypath.core.params import create_rpath_params

    from pypath_shiny.pages.ecopath import living_and_dead_groups

    params = create_rpath_params(["Phyto", "Det", "Fleet"], [1, 2, 3])
    names, rows = living_and_dead_groups(params)
    assert names == ["Phyto", "Det", "Fleet"]
    np.testing.assert_array_equal(rows, [0, 1, 2])


def test_both_plots_use_the_shared_helper():
    from pypath_shiny.pages import ecopath

    source = inspect.getsource(ecopath)
    assert source.count("living_and_dead_groups(model)") == 3
    assert "_living_and_dead" not in source
