"""Mass balance of the flow matrix ``_build_flow_matrix`` makes from Ecopath.

For a network analysis, every internal compartment must balance: what flows
in (``T[i, :]``, the import column included) equals what flows out
(``T[:, i]``). The import column carries:

* primary production of producers (a producer given a Q/B imports what it
  sends out instead: production, egestion and any positive respiration);
* the share of a consumer's consumption its diet does not take from
  internal groups (the diet's import row and any shortfall of the column
  below 1);
* immigration and negative biomass accumulation;
* detritus import (``DetInput``).

These tests check that every compartment balances, that the import column
holds exactly those imports, that the detritus pools' EE come out as the
model reports them (the routing between pools follows the model's
``compat``), and that the matrix has no negative flows.
"""

import copy
import logging
import warnings
from functools import lru_cache

import numpy as np
import pytest

from pypath.core.analysis import calculate_network_indices
from pypath.core.ecopath import rpath
from pypath.core.indicators import (
    _build_flow_matrix,
    ewe_total_system_throughput,
    finn_cycling_index,
)
from pypath.core.params import create_rpath_params
from pypath.examples import load_example_model
from tests.continuous_support import needs_reco, reco_plain

EXAMPLES = ("Central_Baltic", "Curonian_Lagoon", "Lithuanian_Coast")
MODELS = ("REco",) + EXAMPLES


@lru_cache(maxsize=None)
def _model(name: str):
    if name == "REco":
        return reco_plain()[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(load_example_model(name))


def _params(name: str):
    marks = [needs_reco] if name == "REco" else []
    return pytest.param(name, marks=marks)


def _residual(r):
    T, n = _build_flow_matrix(r)
    inflow = T[:n, :].sum(axis=1)
    outflow = T[:, :n].sum(axis=0)
    return inflow - outflow, outflow, n


def _imports(r, n):
    """The imports each internal compartment should receive."""
    out = np.zeros(n)
    for i in range(r.NUM_LIVING):
        B, Q = r.Biomass[i], r.QB[i] * r.Biomass[i]
        if r.type[i] == 1 and not Q > 0:
            out[i] += r.PB[i] * B  # primary production
        elif r.type[i] == 1:
            # a producer given a Q/B: production, egestion and any
            # positive respiration
            P, U = r.PB[i] * B, r.Unassim[i] * Q
            out[i] += P + U + max(Q - U - P, 0.0)
        elif Q > 0:
            # what the internal diet leaves uncovered: the import row and
            # any shortfall below 1
            out[i] += max(1.0 - r.DC[:n, i].sum(), 0.0) * Q
        out[i] += r.Immigration[i] + max(-r.BA[i], 0.0)
    out[r.NUM_LIVING : n] += r.DetInput[r.NUM_LIVING : n]
    return out


def _detritus_ee(r):
    T, n = _build_flow_matrix(r)
    dead = range(r.NUM_LIVING, n)
    inflow = [T[d, :].sum() for d in dead]
    eaten = [T[: r.NUM_LIVING, d].sum() for d in dead]
    return np.array(eaten) / np.array(inflow), np.asarray(r.EE[r.NUM_LIVING : n])


@pytest.mark.parametrize("name", [_params(m) for m in MODELS])
def test_compartments_balance(name):
    r = _model(name)
    res, outflow, n = _residual(r)
    scale = np.maximum(outflow, 1e-12)
    np.testing.assert_allclose(res / scale, 0.0, atol=1e-9)


@pytest.mark.parametrize("name", [_params(m) for m in MODELS])
def test_import_column_holds_the_imports(name):
    r = _model(name)
    T, n = _build_flow_matrix(r)
    assert T.shape == (n + 3, n + 3)
    np.testing.assert_allclose(T[:n, n + 2], _imports(r, n), rtol=1e-12, atol=1e-12)
    assert (T[n:, n + 2] == 0).all()


@pytest.mark.parametrize("name", [_params(m) for m in MODELS])
def test_detritus_ee_matches_the_model(name):
    ee, expected = _detritus_ee(_model(name))
    np.testing.assert_allclose(ee, expected, rtol=1e-9)


@pytest.mark.parametrize("name", [_params(m) for m in MODELS])
def test_no_negative_flows_and_no_detritus_self_loop(name):
    """A detritus pool's unconsumed remainder is export or accumulation,
    not a flow from the pool to itself (no shipped model sends detritus to
    its own pool)."""
    r = _model(name)
    T, n = _build_flow_matrix(r)
    assert (T >= 0).all()
    assert all(T[d, d] == 0.0 for d in range(r.NUM_LIVING, n))


@needs_reco
def test_discards_reach_their_detritus_pool():
    """REco's fleets send their discards to the second pool, Discards."""
    r = _model("REco")
    T, n = _build_flow_matrix(r)
    second = r.NUM_LIVING + 1
    np.testing.assert_allclose(
        T[second, : r.NUM_LIVING].sum(), r.Discards[: r.NUM_LIVING].sum()
    )


def _balanced(params):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(params)


def _assert_balanced(r):
    T, n = _build_flow_matrix(r)
    assert (T >= 0).all()
    res, outflow, _ = _residual(r)
    np.testing.assert_allclose(res / np.maximum(outflow, 1e-12), 0.0, atol=1e-9)
    np.testing.assert_allclose(T[:n, n + 2], _imports(r, n), rtol=1e-12, atol=1e-12)


def _reco_with_detritus_passing(compat):
    """REco with detritus passed between its two pools and to themselves."""
    params = copy.deepcopy(reco_plain()[1])
    model = params.model
    det, disc = "Detritus", "Discards"
    model[[det, disc]] = model[[det, disc]].astype(float)
    model.loc[model["Group"] == det, [det, disc]] = [0.3, 0.5]
    model.loc[model["Group"] == disc, [det, disc]] = [0.4, 0.1]
    params.compat = compat
    return _balanced(params)


@needs_reco
def test_detritus_routing_follows_the_models_compat():
    """The two routings give the pools different EE; the matrix reproduces
    each, and every compartment balances."""
    models = {c: _reco_with_detritus_passing(c) for c in ("rpath", "ewe")}
    for r in models.values():
        T, n = _build_flow_matrix(r)
        dead = list(range(r.NUM_LIVING, n))
        assert T[dead[1], dead[0]] > 0 and T[dead[0], dead[1]] > 0
        ee, expected = _detritus_ee(r)
        np.testing.assert_allclose(ee, expected, rtol=1e-9)
        _assert_balanced(r)
    ee_rpath = models["rpath"].EE[models["rpath"].NUM_LIVING :]
    ee_ewe = models["ewe"].EE[models["ewe"].NUM_LIVING :]
    assert np.abs(ee_rpath - ee_ewe).max() > 1e-3


@needs_reco
def test_migration_and_biomass_accumulation_reach_the_boundary():
    """Positive BA, an Emigration flow and an EmigRate leave as export;
    negative BA comes from the import column."""
    params = copy.deepcopy(reco_plain()[1])
    model = params.model
    consumers = model.index[(model["Type"] == 0) & model["Biomass"].notna()]
    a, b, c, d = consumers[:4]
    model["BioAcc"] = model["BioAcc"].astype(float)
    model.loc[a, "BioAcc"] = 0.05 * model.loc[a, "Biomass"]
    model.loc[b, "BioAcc"] = -0.05 * model.loc[b, "Biomass"]
    model["Emigration"] = 0.0
    model["EmigRate"] = 0.0
    model.loc[c, "Emigration"] = 0.02 * model.loc[c, "Biomass"]
    model.loc[d, "EmigRate"] = 0.03
    r = _balanced(params)
    assert r.BA[a] > 0 and r.BA[b] < 0
    T, n = _build_flow_matrix(r)
    export = n + 1
    assert T[export, a] >= r.BA[a]
    assert T[export, c] >= r.Emigration[c] > 0
    assert T[export, d] >= r.EmigRate[d] * r.Biomass[d] > 0
    assert T[b, n + 2] >= -r.BA[b] > 0
    _assert_balanced(r)


def _small_model(fate=True, phyto_ee=0.6):
    """Phyto, Zoo, Fish, Detritus and a trawl landing Fish; Zoo and Fish eat
    detritus, so the system cycles if detritus is routed."""
    params = create_rpath_params(
        ["Phyto", "Zoo", "Fish", "Detritus", "Trawl"], [1, 0, 0, 2, 3]
    )
    params.model.loc[0, ["Biomass", "PB", "EE"]] = [20.0, 60.0, phyto_ee]
    params.model.loc[1, ["Biomass", "PB", "QB", "EE"]] = [8.0, 25.0, 80.0, 0.7]
    params.model.loc[2, ["Biomass", "PB", "QB", "EE"]] = [3.0, 1.5, 6.0, 0.5]
    params.model.loc[3, "Biomass"] = 10.0
    params.diet.iloc[0, 2] = 0.8
    params.diet.iloc[3, 2] = 0.2
    params.diet.iloc[1, 3] = 0.7
    params.diet.iloc[3, 3] = 0.3
    params.model.loc[2, "Trawl"] = 0.4
    if fate:
        params.model.loc[[0, 1, 2, 4], "Detritus"] = 1.0
    return _balanced(params)


@pytest.mark.parametrize(
    "kind, message",
    [("no-fate", "No detritus fate"), ("ee-above-1", "negative flows")],
)
def test_unbalanced_inputs_are_left_out_with_a_warning(kind, message, caplog):
    """A model without detritus fate, or with EE > 1 (negative M0): the
    matrix stays non-negative, the problem is logged, and the network
    indices report the same FCI as finn_cycling_index (they would show 0
    if the matrix raised)."""
    r = _small_model(fate=False) if kind == "no-fate" else _small_model(phyto_ee=1.5)
    with caplog.at_level(logging.WARNING, logger="pypath.core.indicators"):
        T, _ = _build_flow_matrix(r)
    assert (T >= 0).all()
    assert message in caplog.text
    assert calculate_network_indices(r).finn_cycling_index == finn_cycling_index(r)


def test_a_group_with_no_fate_exports_its_detritus():
    """rpath() gives the pools nothing from a group whose fate row is all
    zero, as EwE's Ecopath does; the matrix exports that detritus too, so
    the compartments balance and the pool's EE still match the model."""
    params = create_rpath_params(["Phyto", "Zoo", "Detritus", "Trawl"], [1, 0, 2, 3])
    params.model.loc[0, ["Biomass", "PB"]] = [2.0, 2.0]
    params.model.loc[1, ["Biomass", "PB", "QB", "Unassim"]] = [0.4, 1.0, 5.0, 0.2]
    params.model.loc[2, "Biomass"] = 10.0
    params.diet.iloc[0, 1] = 0.6
    params.diet.iloc[2, 1] = 0.4
    params.model.loc[[1, 3], "Detritus"] = 1.0  # Phyto: no fate
    r = _balanced(params)
    T, n = _build_flow_matrix(r)
    phyto_detritus = r.M0[0] * r.Biomass[0]
    assert phyto_detritus > 0
    assert T[2, 0] == 0.0
    assert T[n + 1, 0] == pytest.approx(phyto_detritus)
    _assert_balanced(r)
    ee, expected = _detritus_ee(r)
    np.testing.assert_allclose(ee, expected, rtol=1e-9)


def test_a_fleet_with_no_fate_exports_its_discards():
    """The same for a fleet: its discards leave the system, as in rpath()'s
    balance, and the pool's EE still match the model."""
    params = create_rpath_params(["Phyto", "Zoo", "Detritus", "Trawl"], [1, 0, 2, 3])
    params.model.loc[0, ["Biomass", "PB"]] = [2.0, 2.0]
    params.model.loc[1, ["Biomass", "PB", "QB", "Unassim"]] = [0.4, 1.0, 5.0, 0.2]
    params.model.loc[2, "Biomass"] = 10.0
    params.model.loc[1, ["Trawl", "Trawl.disc"]] = [0.05, 0.02]
    params.diet.iloc[0, 1] = 0.6
    params.diet.iloc[2, 1] = 0.4
    params.model.loc[[0, 1], "Detritus"] = 1.0  # Trawl: no fate
    r = _balanced(params)
    T, n = _build_flow_matrix(r)
    zoo_to_detritus = r.M0[1] * r.Biomass[1] + 0.2 * 5.0 * 0.4
    assert T[2, 1] == pytest.approx(zoo_to_detritus)
    assert T[n + 1, 1] == pytest.approx(0.05 + 0.02)  # landings + discards
    _assert_balanced(r)
    ee, expected = _detritus_ee(r)
    np.testing.assert_allclose(ee, expected, rtol=1e-9)


def test_routed_detritus_cycles():
    assert finn_cycling_index(_small_model()) > 0


@pytest.mark.parametrize("name", [_params(m) for m in MODELS])
def test_shipped_models_log_no_flow_warning(name, caplog):
    r = _model(name)
    with caplog.at_level(logging.WARNING, logger="pypath.core.indicators"):
        _build_flow_matrix(r)
    assert not [
        rec.getMessage()
        for rec in caplog.records
        if rec.name == "pypath.core.indicators"
    ]


def test_mixotroph_takes_its_producer_share_from_the_import():
    """Ecopath scales a mixotroph's diet by (1 - type); the rest of its
    consumption, type x Q, is primary production and comes from the import
    column, so the group balances."""
    params = create_rpath_params(
        ["Phyto", "Mixo", "Fish", "Detritus", "Trawl"], [1, 0.5, 0, 2, 3]
    )
    params.model.loc[0, ["Biomass", "PB"]] = [20.0, 60.0]
    params.model.loc[1, ["Biomass", "PB", "QB"]] = [8.0, 25.0, 40.0]
    params.model.loc[2, ["Biomass", "PB", "QB"]] = [3.0, 1.5, 6.0]
    params.model.loc[3, "Biomass"] = 10.0
    params.diet.iloc[0, 2] = 0.8
    params.diet.iloc[3, 2] = 0.2
    params.diet.iloc[1, 3] = 0.7
    params.diet.iloc[3, 3] = 0.3
    params.model.loc[2, "Trawl"] = 0.4
    params.model.loc[[0, 1, 2, 4], "Detritus"] = 1.0
    r = _balanced(params)
    T, n = _build_flow_matrix(r)
    assert T[1, n + 2] == pytest.approx(0.5 * 8.0 * 40.0)
    res, outflow, _ = _residual(r)
    np.testing.assert_allclose(res / np.maximum(outflow, 1e-12), 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "qb, imported",
    [
        (4.0, 8.0),  # (1 - Unassim) Q = 6.4 >= P = 4: imports Q = 8
        (0.5, 4.2),  # respiration would be negative: P + egestion = 4 + 0.2
    ],
)
def test_producer_with_a_qb_imports_what_it_sends_out(qb, imported):
    """rpath() sends B QB Unassim of a producer given a Q/B to detritus and
    the matrix gives it respiration when that is positive, so it imports
    production, egestion and that respiration (its consumption Q when
    (1 - Unassim) Q >= P) and balances; the detritus pool's EE still
    match."""
    params = create_rpath_params(["Phyto", "Zoo", "Detritus", "Trawl"], [1, 0, 2, 3])
    params.model.loc[0, ["Biomass", "PB", "QB", "Unassim"]] = [2.0, 2.0, qb, 0.2]
    params.model.loc[1, ["Biomass", "PB", "QB", "Unassim"]] = [0.4, 1.0, 5.0, 0.2]
    params.model.loc[2, "Biomass"] = 10.0
    params.diet.iloc[0, 2] = 0.5
    params.diet.iloc[2, 2] = 0.5
    params.model.loc[[0, 1, 3], "Detritus"] = 1.0
    r = _balanced(params)
    T, n = _build_flow_matrix(r)
    assert T[0, n + 2] == pytest.approx(imported)
    _assert_balanced(r)
    ee, expected = _detritus_ee(r)
    np.testing.assert_allclose(ee, expected, rtol=1e-9)


def _ordered_model(order):
    """Phyto, Zoo, Fish, Detritus and a trawl, in the given group order."""
    types = {"Phyto": 1, "Zoo": 0, "Fish": 0, "Detritus": 2, "Trawl": 3}
    params = create_rpath_params(order, [types[g] for g in order])
    model, diet = params.model, params.diet
    at = {g: model.index[model["Group"] == g][0] for g in order}
    model.loc[at["Phyto"], ["Biomass", "PB"]] = [20.0, 60.0]
    model.loc[at["Zoo"], ["Biomass", "PB", "QB"]] = [8.0, 25.0, 80.0]
    model.loc[at["Fish"], ["Biomass", "PB", "QB"]] = [3.0, 1.5, 6.0]
    model.loc[at["Detritus"], "Biomass"] = 10.0
    model.loc[at["Fish"], "Trawl"] = 0.4
    model.loc[[at[g] for g in ("Phyto", "Zoo", "Fish", "Trawl")], "Detritus"] = 1.0
    prey = {g: diet.index[diet["Group"] == g][0] for g in ("Phyto", "Zoo", "Detritus")}
    diet.loc[prey["Phyto"], "Zoo"] = 0.8
    diet.loc[prey["Detritus"], "Zoo"] = 0.2
    diet.loc[prey["Zoo"], "Fish"] = 0.7
    diet.loc[prey["Detritus"], "Fish"] = 0.3
    return _balanced(params)


def test_group_order():
    """EwE's TST selects groups by type, so it does not depend on the group
    order; the flow matrix, whose diet columns follow the living groups,
    refuses a model that is not in block order."""
    block = _ordered_model(["Phyto", "Zoo", "Fish", "Detritus", "Trawl"])
    mixed = _ordered_model(["Detritus", "Phyto", "Zoo", "Fish", "Trawl"])
    assert ewe_total_system_throughput(mixed) == pytest.approx(
        ewe_total_system_throughput(block), rel=1e-12
    )
    _build_flow_matrix(block)
    with pytest.raises(ValueError, match="block order"):
        _build_flow_matrix(mixed)
