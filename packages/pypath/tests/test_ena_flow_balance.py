"""Mass balance of the flow matrix ``_build_flow_matrix`` makes from Ecopath.

For a network analysis, every internal compartment must balance: what flows
in (``T[i, :]``, plus imports) equals what flows out (``T[:, i]``). The
matrix built today does not, because some Ecopath flows have no row or
column in it. These tests name those flows and check that, once they are
added back, the living groups balance exactly; the detritus side and the
balance of the whole matrix are pinned as strict xfails for the change that
completes the matrix.

Flows missing for living groups (sign: residual = inflow - outflow):

* primary production of producers (an import; residual -P);
* the import share of the diet (``DC`` rows past the internal groups);
* immigration (an import) and emigration (an export);
* biomass accumulation (BA > 0 is an outflow of the year's production);
* diet columns that do not sum exactly to 1: consumption ``Q`` enters the
  respiration term in full but the inflows only ``sum(DC) * Q``.

Detritus: everything is routed to the first detritus group (``DetFate`` is
ignored, so a second detritus group receives nothing), discards leave as
catch instead of going to their detritus group, and the surplus of a
detritus group (its export or accumulation) has no outflow.
"""

import warnings
from functools import lru_cache

import numpy as np
import pytest

from pypath.core.ecopath import rpath
from pypath.core.indicators import _build_flow_matrix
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


def _missing_living(r, n):
    """inflow - outflow that the missing flows would add, per living group."""
    out = np.zeros(r.NUM_LIVING)
    for i in range(r.NUM_LIVING):
        B, Q = r.Biomass[i], r.QB[i] * r.Biomass[i]
        if r.type[i] == 1:
            out[i] += r.PB[i] * B  # primary production
        elif Q > 0:
            out[i] += r.DC[n:, i].sum() * Q  # diet import
            out[i] += (1.0 - r.DC[:, i].sum()) * Q  # diet sum short of 1
        out[i] += r.Immigration[i] - r.Emigration[i] - r.BA[i]
    return out


@pytest.mark.parametrize("name", [_params(m) for m in MODELS])
def test_living_groups_balance_once_the_missing_flows_are_added(name):
    r = _model(name)
    res, outflow, n = _residual(r)
    living = slice(0, r.NUM_LIVING)
    closed = res[living] + _missing_living(r, n)
    scale = np.maximum(outflow[living], 1e-12)
    np.testing.assert_allclose(closed / scale, 0.0, atol=1e-9)


@pytest.mark.parametrize("name", [_params("REco"), _params("Central_Baltic")])
def test_second_detritus_group_receives_nothing(name):
    """DetFate is ignored: all detritus goes to the first detritus group."""
    r = _model(name)
    assert r.NUM_DEAD >= 2
    T, n = _build_flow_matrix(r)
    second = r.NUM_LIVING + 1
    assert T[second, :].sum() == 0.0
    assert T[:, second].sum() > 0.0  # it is eaten, though


@pytest.mark.parametrize("name", [_params(m) for m in MODELS])
@pytest.mark.xfail(
    strict=True,
    reason="_build_flow_matrix leaves out primary production, diet import, "
    "migration, BA, DetFate routing, discard fate and detritus surplus; "
    "pinned for the change that completes the matrix",
)
def test_flow_matrix_is_balanced(name):
    r = _model(name)
    res, outflow, _ = _residual(r)
    scale = max(outflow.sum(), 1e-12)
    np.testing.assert_allclose(res / scale, 0.0, atol=1e-9)
