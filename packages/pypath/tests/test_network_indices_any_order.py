"""Finn's cycling index and transfer efficiency do not depend on group order.

Ecopath balances a model in any group order, and the CSV loader and the
app keep the user's order. Both indices are computed on the model put in
block order (living groups, then detritus, then fleets), so a model in
another order gives the same values as the same model in block order.

The fixture has four trophic levels (transfer efficiency is non-zero only
across them), detritus feeders and two detritus pools that pass detritus
on (so there is cycling and the routing between pools matters), a
mixotroph, two fleets with landings and discards, biomass accumulation of
both signs (an export and an import) and detritus import.
"""

import warnings
from dataclasses import fields, replace

import numpy as np
import pytest

from pypath.core.analysis import calculate_network_indices
from pypath.core.ecopath import rpath
from pypath.core.indicators import (
    _in_block_order,
    finn_cycling_index,
    flow_analysis,
    system_maturity,
    transfer_efficiency,
)
from pypath.core.params import create_rpath_params

TYPES = {
    "Phyto": 1,
    "Mixo": 0.5,
    "Zoo": 0,
    "Fish": 0,
    "Top": 0,
    "Det1": 2,
    "Det2": 2,
    "Trawl": 3,
    "Seine": 3,
}
BLOCK = ["Phyto", "Mixo", "Zoo", "Fish", "Top", "Det1", "Det2", "Trawl", "Seine"]
# Blocks interleaved, each block keeping its order: the order of the
# detritus pools is part of the model (EwE routes detritus through the
# pools in order), and the living groups' order fixes DC's columns
ORDERS = {
    "fleet first": [
        "Trawl",
        "Phyto",
        "Mixo",
        "Det1",
        "Zoo",
        "Seine",
        "Fish",
        "Det2",
        "Top",
    ],
    "detritus first": [
        "Det1",
        "Det2",
        "Trawl",
        "Phyto",
        "Mixo",
        "Zoo",
        "Seine",
        "Fish",
        "Top",
    ],
}


def _model(order, compat):
    params = create_rpath_params(order, [TYPES[g] for g in order])
    params.compat = compat
    model, diet = params.model, params.diet
    at = {g: model.index[model["Group"] == g][0] for g in order}
    for group, values in {
        "Phyto": [20.0, 60.0, np.nan],
        "Mixo": [5.0, 20.0, 40.0],
        "Zoo": [10.0, 20.0, 60.0],
        "Fish": [3.0, 2.0, 8.0],
        "Top": [0.5, 0.5, 4.0],
    }.items():
        model.loc[at[group], ["Biomass", "PB", "QB"]] = values
    model.loc[at["Det1"], "Biomass"] = 50.0
    model.loc[at["Det2"], "Biomass"] = 20.0
    model.loc[at["Fish"], "BioAcc"] = 0.05
    model.loc[at["Zoo"], "BioAcc"] = -0.5
    model.loc[at["Det2"], "DetInput"] = 2.0
    model.loc[at["Fish"], ["Trawl", "Trawl.disc"]] = [0.2, 0.02]
    model.loc[at["Top"], "Seine"] = 0.05
    for group in ("Phyto", "Mixo", "Zoo"):
        model.loc[at[group], "Det1"] = 1.0
    for group in ("Fish", "Top"):
        model.loc[at[group], ["Det1", "Det2"]] = [0.5, 0.5]
    model.loc[at["Det1"], "Det2"] = 0.3
    model.loc[at["Det2"], "Det1"] = 0.2
    model.loc[[at["Trawl"], at["Seine"]], "Det2"] = 1.0
    prey = {g: diet.index[diet["Group"] == g][0] for g in order if TYPES[g] != 3}
    for predator, shares in {
        "Mixo": {"Det1": 1.0},
        "Zoo": {"Phyto": 0.7, "Mixo": 0.05, "Det1": 0.15, "Det2": 0.1},
        "Fish": {"Zoo": 1.0},
        "Top": {"Fish": 1.0},
    }.items():
        for food, share in shares.items():
            diet.loc[prey[food], predator] = share
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(params)


def _by_group(r, values):
    return dict(zip(np.asarray(r.Group, dtype=str), np.asarray(values, dtype=float)))


@pytest.fixture(scope="module", params=["ewe", "rpath"])
def compat(request):
    return request.param


@pytest.fixture(scope="module")
def block(compat):
    return _model(BLOCK, compat)


def test_the_fixture_exercises_both_indices(block):
    assert finn_cycling_index(block) > 0
    te = transfer_efficiency(block)
    assert (te > 0).sum() >= 2
    assert np.nanmax(np.asarray(block.TL, dtype=float)) > 4


def test_a_model_in_block_order_is_left_alone(block):
    assert _in_block_order(block) is block


@pytest.mark.parametrize("name", list(ORDERS))
def test_the_balance_does_not_depend_on_the_order(block, compat, name):
    """Checked first, so a difference below comes from the indices."""
    other = _model(ORDERS[name], compat)
    for field in ("EE", "TL"):
        a, b = (
            _by_group(block, getattr(block, field)),
            _by_group(other, getattr(other, field)),
        )
        for group in BLOCK:
            assert b[group] == pytest.approx(a[group], rel=1e-10, nan_ok=True), (
                field,
                group,
            )


@pytest.mark.parametrize("name", list(ORDERS))
def test_the_indices_do_not_depend_on_the_order(block, compat, name):
    other = _model(ORDERS[name], compat)
    assert finn_cycling_index(other) == pytest.approx(
        finn_cycling_index(block), rel=1e-10
    )
    np.testing.assert_allclose(
        transfer_efficiency(other), transfer_efficiency(block), rtol=1e-10
    )
    a, b = calculate_network_indices(block), calculate_network_indices(other)
    assert b.finn_cycling_index == pytest.approx(a.finn_cycling_index, rel=1e-10)
    assert b.transfer_efficiency == pytest.approx(a.transfer_efficiency, rel=1e-10)
    assert a.finn_cycling_index > 0 and a.transfer_efficiency > 0


@pytest.mark.parametrize("name", list(ORDERS))
def test_the_reordered_model_matches_the_block_model(block, compat, name):
    """The view puts every per-group field, and the rows of DC, DetFate,
    Landings and Discards, where the block-ordered model has them."""
    view = _in_block_order(_model(ORDERS[name], compat))
    assert list(np.asarray(view.Group, dtype=str)) == BLOCK
    for field in (
        "type",
        "Biomass",
        "PB",
        "QB",
        "EE",
        "TL",
        "Unassim",
        "BA",
        "DetInput",
        "Immigration",
        "Emigration",
        "EmigRate",
        "DC",
        "DetFate",
        "Landings",
        "Discards",
    ):
        np.testing.assert_allclose(
            np.asarray(getattr(view, field), dtype=float),
            np.asarray(getattr(block, field), dtype=float),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
            err_msg=field,
        )


@pytest.mark.parametrize("name", list(ORDERS))
def test_flow_analysis_still_needs_block_order(compat, name):
    """Its per-compartment results (each group's cycled throughflow) are
    indexed by position, so it still refuses another order."""
    with pytest.raises(ValueError, match="block order"):
        flow_analysis(_model(ORDERS[name], compat))


@pytest.mark.parametrize("name", list(ORDERS))
def test_system_maturity_does_not_depend_on_the_order(block, compat, name):
    """Every field is a single number: EwE's TST and B/TST, the production
    and respiration totals and Finn's path length."""
    a, b = system_maturity(block), system_maturity(_model(ORDERS[name], compat))
    assert a.mean_path_length > 0
    for field in fields(a):
        assert getattr(b, field.name) == pytest.approx(
            getattr(a, field.name), rel=1e-10, nan_ok=True
        ), field.name


def test_a_group_with_no_block_still_raises(block):
    """The reorder places a type outside the three blocks with the fleets,
    where the flow matrix rejects it."""
    types = np.array(block.type, dtype=float)
    types[1] = np.nan
    bad = replace(block, type=types)
    with pytest.raises(ValueError, match="block order"):
        finn_cycling_index(bad)
    assert np.isfinite(np.asarray(block.type, dtype=float)).all()
