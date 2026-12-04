"""The continuous solvers' right-hand side on the compiled derivative.

Without handling time (the Rpath rule) the compiled evaluation repeats
deriv_vector's arithmetic and the runs are bit-identical. With it (the EwE
rule) handling time is solved by another algorithm to the same tolerance,
so the rates agree to about 1e-12 and the runs to the solver's tolerance.
"""

import numpy as np
import pytest

pytest.importorskip("numba")

from pypath.core.ecopath import rpath  # noqa: E402
from pypath.core.ecosim import rsim_run, rsim_scenario  # noqa: E402
from pypath.core.ecosim_continuous import rhs as cont_rhs  # noqa: E402
from pypath.examples import load_example_model  # noqa: E402

BUDGET_KEYS = (
    "FoodGain",
    "LossPropToB",
    "Production",
    "Import",
    "EmigLoss",
    "DetGain",
    "DetLoss",
    "DetExport",
    "Landed",
    "Hden",
)


def _scenario(name, rule, years=3):
    params = load_example_model(name)
    return rsim_scenario(
        rpath(params), params, years=range(1, years + 1), fast_group_rule=rule
    )


def _rhs_of_run(scenario, monkeypatch, method="LSODA"):
    seen = []
    init = cont_rhs.ContinuousRHS.__init__

    def spy(self, *a, **k):
        init(self, *a, **k)
        seen.append(self)

    monkeypatch.setattr(cont_rhs.ContinuousRHS, "__init__", spy)
    out = rsim_run(scenario, method=method)
    monkeypatch.setattr(cont_rhs.ContinuousRHS, "__init__", init)
    return out, seen[-1]


def _python_run(scenario, monkeypatch, method="LSODA"):
    monkeypatch.setattr(cont_rhs, "_compiled_rhs", lambda *a: None)
    out = rsim_run(scenario, method=method)
    monkeypatch.undo()
    return out


@pytest.mark.parametrize("name", ["Curonian_Lagoon", "Lithuanian_Coast"])
def test_rpath_rule_runs_are_bit_identical(name, monkeypatch):
    sc = _scenario(name, "rpath")
    out, rhs = _rhs_of_run(sc, monkeypatch)
    assert rhs._fast is not None
    ref = _python_run(sc, monkeypatch)
    assert np.array_equal(ref.out_Biomass, out.out_Biomass)


def test_ewe_rule_runs_agree_to_the_tolerance(monkeypatch):
    sc = _scenario("Central_Baltic", "ewe")
    out, rhs = _rhs_of_run(sc, monkeypatch)
    assert rhs._fast is not None and rhs.cmco_qb is not None
    ref = _python_run(sc, monkeypatch)
    np.testing.assert_allclose(out.out_Biomass, ref.out_Biomass, rtol=1e-8)


@pytest.mark.parametrize("rule", ["rpath", "ewe"])
def test_budget_rates_match_deriv_vector(rule, monkeypatch):
    _, rhs = _rhs_of_run(_scenario("Lithuanian_Coast", rule, 2), monkeypatch)
    rhs._check_pending = False
    y = rhs._state_full[1 : rhs.n_bio + 1] * np.linspace(0.9, 1.1, rhs.n_bio)
    fast = rhs._fast_rates(y)
    packed, rhs._fast_packed = rhs._fast_packed, None
    ref = rhs.rates(y)
    rhs._fast_packed = packed
    rtol = 0 if rule == "rpath" else 1e-11
    for key in BUDGET_KEYS:
        if ref.get(key) is None:
            assert fast.get(key) is None, key
            continue
        np.testing.assert_allclose(fast[key], ref[key], rtol=rtol, atol=0, err_msg=key)
    assert rhs.exchange(fast, y) == pytest.approx(rhs.exchange(ref, y), rel=1e-12)


def test_switch_off_keeps_python(monkeypatch):
    monkeypatch.setenv("PYPATH_FAST_CONTINUOUS", "0")
    _, rhs = _rhs_of_run(_scenario("Curonian_Lagoon", "rpath", 2), monkeypatch)
    assert rhs._fast is None


def test_feeding_time_states_run_compiled(monkeypatch):
    """Feeding-time states (FtimeAdj) on the compiled path: each evaluation
    repacks with its Ftime; the run agrees with Python to the tolerance."""
    sc = _scenario("Central_Baltic", "ewe", 2)
    nl = sc.params.NUM_LIVING
    adj = np.zeros(len(sc.params.B_BaseRef))
    adj[1 : nl + 1] = 0.5
    sc.params.FtimeAdj = adj
    out, rhs = _rhs_of_run(sc, monkeypatch)
    assert rhs.feeding is not None and rhs._fast is not None
    ref = _python_run(sc, monkeypatch)
    np.testing.assert_allclose(out.out_Biomass, ref.out_Biomass, rtol=1e-7)


def test_switching_with_link_forcing_runs_compiled(monkeypatch):
    """Prey switching with link forcing on the compiled evaluation: the
    switched links, then the link forcing, as deriv_vector applies them."""
    sc = _scenario("Curonian_Lagoon", "rpath", 2)
    n = len(sc.params.B_BaseRef)
    nl = sc.params.NUM_LIVING
    sp = np.zeros(n)
    sp[1 : nl + 1] = 1.0
    sc.params.SwitchPower = sp
    n_months = sc.forcing.ForcedSearch.shape[0]
    link = np.ones((n_months, n, n))
    link[:, 1, 2] = 0.0  # one link switched off
    sc.forcing.ForcedSearchLink = link
    out, rhs = _rhs_of_run(sc, monkeypatch)
    assert rhs._fast is not None and rhs._fast_packed is not None
    ref = _python_run(sc, monkeypatch)
    np.testing.assert_allclose(out.out_Biomass, ref.out_Biomass, rtol=1e-7)
