"""The biomass boxes on the Ecopath Model and Data Import pages show the
living groups' biomass, as the Analysis page's System Indices card does."""

import inspect

import numpy as np


def test_living_biomass_counts_living_groups_by_type():
    from pypath_shiny.pages.utils import living_biomass_sum

    # consumer, mixotroph, producer, detritus, fleet, in a mixed order
    biomass = [2.0, 1.5, 4.0, 100.0, 0.0]
    types = [0, 0.5, 1, 2, 3]
    assert living_biomass_sum(biomass, types) == 7.5
    # order does not matter: picked by type, not by position
    assert living_biomass_sum(biomass[::-1], types[::-1]) == 7.5


def test_living_biomass_skips_biomass_still_to_be_estimated():
    from pypath_shiny.pages.utils import living_biomass_sum

    assert living_biomass_sum([2.0, np.nan, 3.0], [0, 0, 1]) == 5.0


def test_the_analysis_card_uses_the_shared_sum():
    import warnings

    from pypath.core.ecopath import rpath
    from pypath.core.indicators import system_maturity

    from pypath_shiny.pages.analysis import living_biomass
    from pypath_shiny.pages.home import build_example_params

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = rpath(build_example_params())
    assert living_biomass(model) == system_maturity(model).total_biomass


def test_the_ecopath_model_box_shows_living_biomass():
    from pypath_shiny.pages import ecopath

    source = inspect.getsource(ecopath)
    assert '"Living biomass"' in source
    assert '"Total Biomass"' not in source
    assert "living_biomass_sum(model.Biomass, model.type)" in source


def test_the_data_import_box_shows_living_biomass():
    from pypath_shiny.pages import data_import

    source = inspect.getsource(data_import)
    assert '"Living biomass"' in source
    assert '"Total Biomass"' not in source
    assert 'living_biomass_sum(model["Biomass"], model["Type"])' in source
