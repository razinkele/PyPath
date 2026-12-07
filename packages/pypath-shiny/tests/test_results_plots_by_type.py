"""The Results page's trophic-level plot, trophic pyramid, food-web diagram
and diet table pick groups by type, so a fleet listed first is left out and
no group is dropped."""

import inspect
import warnings

import numpy as np
import pytest


@pytest.fixture
def fleet_first():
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


@pytest.fixture
def example():
    from pypath.core.ecopath import rpath

    from pypath_shiny.pages.home import build_example_params

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(build_example_params())


def test_rows_by_type(fleet_first):
    from pypath_shiny.pages.utils import group_rows_by_type

    living, detritus = group_rows_by_type(fleet_first)
    np.testing.assert_array_equal(living, [1, 2])
    np.testing.assert_array_equal(detritus, [3])


def test_rows_by_type_match_positions_in_block_order(example):
    from pypath_shiny.pages.utils import group_rows_by_type

    living, detritus = group_rows_by_type(example)
    n_living, n_dead = example.NUM_LIVING, example.NUM_DEAD
    np.testing.assert_array_equal(living, np.arange(n_living))
    np.testing.assert_array_equal(detritus, np.arange(n_living, n_living + n_dead))


def test_the_food_web_diagram_links_prey_to_predator(fleet_first):
    from pypath_shiny.pages.utils import group_rows_by_type
    from pypath_shiny.services.plotly_viz import build_foodweb_figure

    model = fleet_first
    living, detritus = group_rows_by_type(model)
    rows = np.concatenate([living, detritus])
    fig = build_foodweb_figure(
        [str(model.Group[i]) for i in rows],
        np.asarray(model.TL, dtype=float)[rows],
        np.asarray(model.Biomass, dtype=float)[rows],
        np.asarray(model.DC, dtype=float)[rows, :],
        n_living=len(living),
    )
    hover = " ".join(str(t.hovertext or "") + str(t.text or "") for t in fig.data)
    assert "Phyto → Fish" in hover
    assert "Fleet" not in hover


def test_the_diet_table_labels_by_type(fleet_first):
    from pypath_shiny.pages.utils import diet_matrix_frame

    frame = diet_matrix_frame(fleet_first)
    assert list(frame.index) == ["Phyto", "Fish", "Det"]
    assert list(frame.columns) == ["Phyto", "Fish"]
    assert frame.loc["Phyto", "Fish"] == pytest.approx(1.0)


def test_the_results_page_uses_types_not_positions():
    from pypath_shiny.pages import results

    source = inspect.getsource(results)
    assert source.count("group_rows_by_type(") == 3
    assert "diet_matrix_frame(model)" in source
    for positional in (
        '["groups"][:n_bio]',
        "Biomass[:n_living]",
        "model.DC[:n_bio, :n_living]",
        "model.TL[:n_bio]",
    ):
        assert positional not in source
