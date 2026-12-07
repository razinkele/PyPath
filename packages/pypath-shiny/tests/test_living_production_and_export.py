"""The Ecopath Model page's Total Production box and the results export's
biomass pick the living groups by type, not by position."""

import inspect
import warnings

import numpy as np
import pandas as pd


def test_living_production_counts_living_groups_by_type():
    from pypath_shiny.pages.utils import living_production_sum

    # detritus first, then producer, consumer, fleet
    biomass = [10.0, 5.0, 1.0, 0.0]
    pb = [0.5, 100.0, 1.0, np.nan]
    types = [2, 1, 0, 3]
    assert living_production_sum(biomass, pb, types) == 501.0
    assert living_production_sum(biomass[::-1], pb[::-1], types[::-1]) == 501.0


def test_living_production_skips_values_still_to_be_estimated():
    from pypath_shiny.pages.utils import living_production_sum

    assert living_production_sum([2.0, np.nan, 3.0], [1.0, 2.0, 2.0], [0, 0, 1]) == 8.0


def _detritus_first_model():
    from pypath.core.ecopath import rpath
    from pypath.core.params import create_rpath_params

    params = create_rpath_params(["Det", "Phyto", "Fish", "Fleet"], [2, 1, 0, 3])
    m = params.model
    m["Biomass"] = [10.0, 5.0, 1.0, np.nan]
    m["PB"] = [np.nan, 100.0, 1.0, np.nan]
    m["QB"] = [np.nan, np.nan, 5.0, np.nan]
    m["EE"] = [np.nan] * 4
    m["BioAcc"] = [0.0, 0.0, 0.0, np.nan]
    m["Unassim"] = [0.0, 0.0, 0.2, np.nan]
    m["Det"] = [0.0, 1.0, 1.0, 0.0]
    params.diet.loc[params.diet["Group"] == "Phyto", "Fish"] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(params)


def test_a_detritus_first_model_gets_its_living_production():
    from pypath_shiny.pages.utils import living_production_sum

    model = _detritus_first_model()
    # by position the first NUM_LIVING rows are Det and Phyto, not Phyto and Fish
    assert list(model.type[: model.NUM_LIVING]) == [2, 1]
    assert (
        living_production_sum(model.Biomass, model.PB, model.type)
        == 5.0 * 100.0 + 1.0 * 1.0
    )


def test_the_total_production_box_uses_the_shared_sum():
    from pypath_shiny.pages import ecopath

    source = inspect.getsource(ecopath)
    assert "living_production_sum(model.Biomass, model.PB, model.type)" in source
    assert "PB[: model.NUM_LIVING]" not in source


def test_the_export_metadata_gives_the_living_biomass():
    from pypath_shiny.pages.results_export import create_results_metadata

    model = pd.DataFrame(
        {
            "Group": ["Detritus", "Fish", "Plankton", "Fleet"],
            "Type": [2, 0, 1, 3],
            "Biomass": [100.0, 10.0, 5.0, np.nan],
        }
    )
    info = create_results_metadata(model_summary=model)["model_info"]
    assert info["living_biomass"] == 15.0
    assert "total_biomass" not in info


def test_the_export_metadata_leaves_out_biomass_without_types():
    from pypath_shiny.pages.results_export import create_results_metadata

    model = pd.DataFrame({"Group": ["Fish"], "Biomass": [10.0]})
    info = create_results_metadata(model_summary=model)["model_info"]
    assert "living_biomass" not in info
    assert "total_biomass" not in info


def test_a_block_ordered_model_keeps_its_total_production():
    import pytest
    from pypath.core.ecopath import rpath
    from pypath.core.indicators import system_maturity

    from pypath_shiny.pages.home import build_example_params
    from pypath_shiny.pages.utils import living_production_sum

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = rpath(build_example_params())
    n = model.NUM_LIVING
    by_type = living_production_sum(model.Biomass, model.PB, model.type)
    assert by_type == pytest.approx(np.sum(model.Biomass[:n] * model.PB[:n]))
    assert by_type == pytest.approx(system_maturity(model).total_production)
