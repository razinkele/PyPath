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


def test_feeding_time_leaves_the_ibm_group_alone(monkeypatch):
    """Its Ecosim consumption is removed, so the feeding-time update (EwE
    rule, FtimeAdj > 0) must not treat it as starving."""
    import pypath.core.ecosim as ecosim_mod
    from pypath.core.ecosim import rsim_scenario
    from tests.ibm_toy_support import _model

    model, p = _model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc = rsim_scenario(
            model,
            p,
            years=range(1, 3),
            fast_group_rule="ewe",
            scenario_overrides={"ftime_adjust": {i: 0.5 for i in range(4)}},
        )
    sc.params.ibm_groups = {SMELT: StubIBM(model.NUM_GROUPS, factor=1.0)}
    seen = []
    real = ecosim_mod._ftime_update_rpath

    def spy(ft, adj, qopt, food_gain, b, **kw):
        seen.append(food_gain == 0.0)
        return real(ft, adj, qopt, food_gain, b, **kw)

    monkeypatch.setattr(ecosim_mod, "_ftime_update_rpath", spy)
    _run(sc, "RK4")
    assert seen, "the feeding-time update did not run"
    assert not any(seen)  # no group was updated with the removed (zero) food


def _held_derivs(stubs, results):
    """Derivative at the start state with the given IBM groups held."""
    from pypath.core.ecosim import _month_forcing, _run_setup

    sc, model = _scenario()
    sc.params.ibm_groups = stubs
    setup = _run_setup(sc, None)
    pd_ = setup.params_dict
    pd_["_dt"] = 1.0 / 12.0
    pd_["_ibm_monthly"] = results
    forcing = _month_forcing(sc, setup, 1, setup.ftime)
    state = np.asarray(sc.start_state.Biomass, dtype=float).copy()
    return deriv_vector(state, pd_, forcing, setup.fishing_dict)


def test_detritus_prey_is_charged():
    """The charge goes through the IBM's QQ column, so the detritus
    derivative (built after the living ones) keeps it."""
    from tests.ibm_toy_support import _model

    model, _ = _model()
    det = model.NUM_LIVING + 1
    dt = 1.0 / 12.0
    cons = np.zeros(model.NUM_GROUPS)
    cons[det - 1] = 0.05
    stub = StubIBM(model.NUM_GROUPS, cons=cons)
    res = stub.compute_step(np.zeros(model.NUM_GROUPS), 0.0, {}, dt)
    d0 = _held_derivs({SMELT: stub}, {SMELT: None})
    d1 = _held_derivs({SMELT: stub}, {SMELT: res})
    # eaten, less the IBM's unassimilated share (Unassim 0.2) returned to it
    assert d1[det] - d0[det] == pytest.approx(-(1 - 0.2) * 0.05 / dt, rel=1e-6)


def test_ibm_prey_of_an_ibm_stays_held():
    """Two IBM groups, one eating the other: both stay held whatever order
    they are processed in."""
    from tests.ibm_toy_support import _model

    model, _ = _model()
    dt = 1.0 / 12.0
    cons = np.zeros(model.NUM_GROUPS)
    cons[ZOO - 1] = 0.05
    smelt = StubIBM(model.NUM_GROUPS, cons=cons)
    zoo = StubIBM(model.NUM_GROUPS)
    zoo.group_index = ZOO
    r_s = smelt.compute_step(np.zeros(model.NUM_GROUPS), 0.0, {}, dt)
    r_z = zoo.compute_step(np.zeros(model.NUM_GROUPS), 0.0, {}, dt)
    for order in ({SMELT: smelt, ZOO: zoo}, {ZOO: zoo, SMELT: smelt}):
        res = {i: (r_s if i == SMELT else r_z) for i in order}
        d = _held_derivs(order, res)
        assert d[SMELT] == 0.0 and d[ZOO] == 0.0


def test_predation_reaches_the_ibm_as_a_rate():
    """Cod eats smelt; compute_step gets that flow over smelt's biomass."""
    sc, model = _scenario()
    stub = StubIBM(model.NUM_GROUPS, factor=1.0)
    sc.params.ibm_groups = {SMELT: stub}
    _run(sc, "AB")
    # cod B 2 x QB 2.5 x 0.6 smelt in its diet = 3 t/yr over smelt's B 3
    assert stub.predation[0] == pytest.approx(1.0, rel=1e-6)
