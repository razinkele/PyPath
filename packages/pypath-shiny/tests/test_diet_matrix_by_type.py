"""A balanced model's diet matrix is labelled by the groups' types: the
rebuilt editable diet and the Analysis export table follow Ecopath's group
order, and the diet import survives the rebuild."""

import warnings

import numpy as np
import pytest


def _balanced(names, types, biomass, pb, qb, det, diet):
    from pypath.core.ecopath import rpath
    from pypath.core.params import create_rpath_params

    params = create_rpath_params(names, types)
    m = params.model
    m["Biomass"] = biomass
    m["PB"] = pb
    m["QB"] = qb
    m["EE"] = [np.nan] * len(names)
    m["BioAcc"] = [0.0 if t < 3 else np.nan for t in types]
    m["Unassim"] = [0.2 if t == 0 else 0.0 for t in types]
    m["Det"] = det
    for (prey, pred), value in diet.items():
        params.diet.loc[params.diet["Group"] == prey, pred] = value
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(params)


@pytest.fixture
def block_ordered_with_import():
    return _balanced(
        ["Phyto", "Fish", "Det", "Fleet"],
        [1, 0, 2, 3],
        [5.0, 1.0, 10.0, np.nan],
        [100.0, 1.0, np.nan, np.nan],
        [np.nan, 5.0, np.nan, np.nan],
        [1.0, 1.0, 0.0, 0.0],
        {("Phyto", "Fish"): 0.7, ("Import", "Fish"): 0.3},
    )


@pytest.fixture
def detritus_first():
    return _balanced(
        ["Det", "Phyto", "Fish", "Fleet"],
        [2, 1, 0, 3],
        [10.0, 5.0, 1.0, np.nan],
        [np.nan, 100.0, 1.0, np.nan],
        [np.nan, np.nan, 5.0, np.nan],
        [0.0, 1.0, 1.0, 0.0],
        {("Phyto", "Fish"): 1.0},
    )


def _diet_value(params, prey, pred):
    diet = params.diet.set_index("Group")
    return float(diet.loc[prey, pred])


def test_labels_follow_types(detritus_first):
    from pypath_shiny.pages.utils import diet_matrix_labels

    prey, predators = diet_matrix_labels(detritus_first)
    assert prey == ["Det", "Phyto", "Fish", "Fleet", "Import"]
    assert predators == ["Phyto", "Fish"]


def test_the_rebuild_keeps_the_diet_import(block_ordered_with_import):
    from pypath_shiny.pages.ecopath import _recreate_params_from_model

    params = _recreate_params_from_model(block_ordered_with_import)
    assert _diet_value(params, "Import", "Fish") == pytest.approx(0.3)
    assert _diet_value(params, "Phyto", "Fish") == pytest.approx(0.7)


def test_the_rebuild_files_each_diet_under_its_predator(detritus_first):
    from pypath_shiny.pages.ecopath import _recreate_params_from_model

    params = _recreate_params_from_model(detritus_first)
    assert _diet_value(params, "Phyto", "Fish") == pytest.approx(1.0)
    assert _diet_value(params, "Phyto", "Phyto") == pytest.approx(0.0)


def test_the_rebuilt_model_balances_the_same(block_ordered_with_import):
    from pypath.core.ecopath import rpath

    from pypath_shiny.pages.ecopath import _recreate_params_from_model

    params = _recreate_params_from_model(block_ordered_with_import)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = rpath(params)
    np.testing.assert_allclose(again.DC, block_ordered_with_import.DC)
    np.testing.assert_allclose(again.EE, block_ordered_with_import.EE)


def test_the_export_table_labels_by_type(detritus_first):
    from pypath_shiny.pages.analysis import diet_matrix_frame

    frame = diet_matrix_frame(detritus_first)
    assert list(frame.index) == ["Det", "Phyto", "Fish"]
    assert list(frame.columns) == ["Phyto", "Fish"]
    assert frame.loc["Phyto", "Fish"] == pytest.approx(1.0)
    assert frame["Phyto"].sum() == pytest.approx(0.0)


def test_the_export_table_is_unchanged_for_block_order(block_ordered_with_import):
    from pypath_shiny.pages.analysis import diet_matrix_frame

    model = block_ordered_with_import
    frame = diet_matrix_frame(model)
    n_living, n_bio = model.NUM_LIVING, model.NUM_LIVING + model.NUM_DEAD
    assert list(frame.index) == list(model.Group[:n_bio])
    assert list(frame.columns) == list(model.Group[:n_living])
    np.testing.assert_array_equal(frame.to_numpy(), model.DC[:n_bio, :n_living])
