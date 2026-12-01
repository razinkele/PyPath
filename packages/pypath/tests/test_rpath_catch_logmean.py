"""Rpath-rule catch as Rpath 1.2.0 books it (log-mean biomass).

Rpath 1.2.0 books a step's catch as F times the log mean of the biomass
over each RK4 sub-step (AB: over the month), not the month-end biomass that
EwE 6 uses. References from scripts/extract_rpath_catch.R (Rpath 1.2.0):
REco with its stanzas, effort x2 in years 3-5 and x0.3 in years 6-8.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pypath.core.ecosim import rsim_run, rsim_scenario
from tests.continuous_support import needs_reco, reco_stanzas

REF = Path(__file__).parent / "data" / "rpath_reference" / "catch_logmean"
# RK4 matches to the reference's digits; AB keeps PyPath's 1 % biomass gap
TOL = {"RK4": 1e-4, "AB": 1e-2}


def _run(method, rule="rpath"):
    model, params = reco_stanzas()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scen = rsim_scenario(model, params, years=range(1, 11), fast_group_rule=rule)
        effort = scen.fishing.ForcedEffort
        effort[24:60] *= 2.0
        effort[60:96] *= 0.3
        return rsim_run(scen, method=method, years=range(1, 11))


def _rel(mine, ref):
    mask = ref > 1e-8
    return np.max(np.abs(mine[mask] / ref[mask] - 1))


@needs_reco
@pytest.mark.parametrize("method", ["RK4", "AB"])
def test_catch_matches_rpath_1_2_0(method):
    out = _run(method)
    ref = pd.read_csv(REF / f"catch_{method}.csv").to_numpy()
    ncol = ref.shape[1]
    # PyPath's row m is month m (row 0 the start); Rpath's row m-1
    mine = np.asarray(out.out_Catch)[1 : len(ref) + 1, 1:ncol]
    assert _rel(mine, ref[:, 1:]) < TOL[method]


@needs_reco
@pytest.mark.parametrize("method", ["RK4", "AB"])
def test_gear_catch_matches_rpath_1_2_0(method):
    out = _run(method)
    ref = pd.read_csv(REF / f"gearcatch_{method}.csv").to_numpy()
    # the two list the fishing links in different orders: compare each
    # month's values as a set
    mine = np.sort(np.asarray(out.out_Gear_Catch)[1 : len(ref) + 1, 1:], axis=1)
    assert _rel(mine, np.sort(ref[:, 1:], axis=1)) < TOL[method]


@needs_reco
def test_the_ewe_rule_keeps_month_end_catch():
    out = _run("RK4", rule="ewe")
    biomass = np.asarray(out.out_Biomass)
    f = np.asarray(out.out_FishMort)
    n = biomass.shape[1]
    np.testing.assert_allclose(
        np.asarray(out.out_Catch)[1:, 1:n], f[1:, 1:n] * biomass[1:, 1:n] / 12.0
    )


def test_log_mean_takes_a_collapse_of_many_orders_of_magnitude():
    from pypath.core.ecosim_deriv import log_mean
    from pypath.core.ecosim_fast import _log_mean

    a, b = 1.0, 1e-20
    exact = (b - a) / (np.log(b) - np.log(a))
    assert float(log_mean(np.array([a]), np.array([b]))[0]) == pytest.approx(exact)
    assert _log_mean(a, b) == pytest.approx(exact)
    # and the near-equal branch still agrees between the two
    assert float(log_mean(np.array([2.0]), np.array([2.0 + 1e-7]))[0]) == _log_mean(
        2.0, 2.0 + 1e-7
    )
