"""The monthly IBM-Ecosim coupling (rsim_run + step_ibm_groups_month).

A scripted stub IBM replaces the Smelt group of a 6-group model. The IBM
must step once a month under every method, Ecosim's biomass must be the
IBM's, prey must lose the IBM's consumption exactly once, and the group's
migration, the calendar month and the scenario's ibm_forcing must reach it.
"""

import warnings

import numpy as np
import pytest

from pypath.core.ecosim import rsim_run
from pypath.core.ecosim_deriv import deriv_vector
from tests.ibm_toy_support import SMELT, ZOO, StubIBM, _scenario


def _run(sc, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_run(sc, method=method)


@pytest.mark.parametrize("method", ["AB", "RK4"])
def test_one_step_a_month_and_biomass_is_the_ibms(method):
    sc, model = _scenario()
    stub = StubIBM(model.NUM_GROUPS)
    sc.params.ibm_groups = {SMELT: stub}
    out = _run(sc, method)
    n_months = 24
    assert stub.calls == n_months
    expected = 3.0 * 0.99 ** np.arange(1, n_months + 1)
    np.testing.assert_allclose(out.out_Biomass[1 : n_months + 1, SMELT], expected)


def test_month_and_ibm_forcing_reach_the_ibm():
    sc, model = _scenario()
    stub = StubIBM(model.NUM_GROUPS)
    sc.params.ibm_groups = {SMELT: stub}
    temps = np.arange(24, dtype=float)
    sc.params.ibm_forcing = {"temperature": temps}
    _run(sc, "AB")
    assert stub.months == list(range(1, 13)) * 2
    np.testing.assert_array_equal(stub.temperatures, temps)


def test_migration_goes_to_the_ibm_not_on_top():
    sc, model = _scenario()
    imm = np.zeros(model.NUM_GROUPS + 1)
    emig = np.zeros(model.NUM_GROUPS + 1)
    imm[SMELT], emig[SMELT] = 1.0, 2.4
    sc.params.Immigration, sc.params.Emig = imm, emig
    stub = StubIBM(model.NUM_GROUPS, factor=1.0)
    sc.params.ibm_groups = {SMELT: stub}
    out = _run(sc, "AB")
    assert stub.migration[0] == (1.0, 2.4)
    # Ecosim's biomass is the stub's own (no collapse, no double count)
    b, dt = 3.0, 1.0 / 12.0
    for month in range(1, 25):
        b = b * np.exp(-2.4 * dt) + 1.0 * dt
        assert out.out_Biomass[month, SMELT] == pytest.approx(b)


def test_immigration_forcing_reaches_the_ibm():
    from pypath.core.forcing import set_immigration_forcing

    sc, model = _scenario()
    imm = np.zeros(model.NUM_GROUPS + 1)
    imm[SMELT] = 1.0
    sc.params.Immigration = imm
    set_immigration_forcing(sc, "Smelt", [2.0, 0.0])
    stub = StubIBM(model.NUM_GROUPS, factor=1.0)
    sc.params.ibm_groups = {SMELT: stub}
    _run(sc, "AB")
    # month 1 brings 2 x the flow; later months (x 0) bring none and skip it
    assert stub.migration == [(2.0, 0.0)]


def test_prey_lose_the_ibm_consumption_once():
    """In the derivative: the IBM group is held, its Ecosim consumption is
    removed and its prey lose the month's IBM consumption over dt."""
    from pypath.core.ecosim import _run_setup

    sc, model = _scenario()
    dt = 1.0 / 12.0
    cons = np.zeros(model.NUM_GROUPS)
    cons[ZOO - 1] = 0.05
    stub = StubIBM(model.NUM_GROUPS, cons=cons)
    sc.params.ibm_groups = {SMELT: stub}
    setup = _run_setup(sc, None)
    pd_ = setup.params_dict
    pd_["_dt"] = dt
    from pypath.core.ecosim import _month_forcing

    forcing = _month_forcing(sc, setup, 1, setup.ftime)
    fishing = setup.fishing_dict
    state = np.asarray(sc.start_state.Biomass, dtype=float).copy()

    def deriv(results):
        pd_["_ibm_monthly"] = results
        rates = {}
        d = deriv_vector(state.copy(), pd_, forcing, fishing, rates=rates)
        return d, rates

    d0, r0 = deriv({SMELT: None})
    res = stub.compute_step(np.zeros(model.NUM_GROUPS), 0.0, {}, dt)
    d1, _ = deriv({SMELT: res})
    assert d0[SMELT] == 0.0 and d1[SMELT] == 0.0
    assert r0["QQ"][ZOO, SMELT] > 0  # captured for the IBM's step
    assert d1[ZOO] - d0[ZOO] == pytest.approx(-0.05 / dt)
    # Ecosim's own smelt -> zoo flow is gone: zoo's loss without the IBM
    pd_.pop("_ibm_monthly")
    pd_["ibm_groups"] = {}
    d_plain = deriv_vector(state.copy(), pd_, forcing, fishing)
    pd_["ibm_groups"] = {SMELT: stub}
    assert d0[ZOO] - d_plain[ZOO] == pytest.approx(r0["QQ"][ZOO, SMELT], rel=1e-9)
