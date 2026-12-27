"""Adams-Bashforth on the compiled path (pypath.core.ecosim_fast).

As for RK4: rsim_run's Python results bit for bit where no stanza update is
involved, and to a few units in the last place where the stanza update's
exp and power round differently in numba and NumPy.
"""

import numpy as np
import pytest

pytest.importorskip("numba")

from pypath.core import ecosim_fast  # noqa: E402
from pypath.core.ecosim import RunCancelled, rsim_run  # noqa: E402
from pypath.examples import example_ecosim_scenario  # noqa: E402
from tests.test_ecosim_fast import EXAMPLES, _assert_same  # noqa: E402


def _run(scenario, enabled, monkeypatch, **kw):
    monkeypatch.setattr(ecosim_fast, "AB_ENABLED", enabled)
    return rsim_run(scenario, method="AB", **kw)


def _no_loop(monkeypatch):
    monkeypatch.setattr(
        ecosim_fast.CompiledRun, "build", classmethod(lambda *a, **k: None)
    )


@pytest.mark.parametrize("name", EXAMPLES)
@pytest.mark.parametrize("rule", ["rpath", "ewe"])
def test_compiled_derivative_is_bit_identical(name, rule, monkeypatch):
    """AB in rsim_run's own loop on the compiled derivative."""
    sc = example_ecosim_scenario(name, years=range(1, 4), fast_group_rule=rule)
    _no_loop(monkeypatch)
    _assert_same(_run(sc, False, monkeypatch), _run(sc, True, monkeypatch), 0)


@pytest.mark.parametrize("name", EXAMPLES)
@pytest.mark.parametrize("rule", ["rpath", "ewe"])
def test_compiled_loop_matches_python(name, rule, monkeypatch):
    sc = example_ecosim_scenario(name, years=range(1, 4), fast_group_rule=rule)
    ref = _run(sc, False, monkeypatch)
    out = _run(sc, True, monkeypatch)
    if (name, rule) != ("Central_Baltic", "rpath"):
        _assert_same(ref, out, 0 if name == "Curonian_Lagoon" else 1e-12)
        return
    # This baseline does not hold: the monthly step cannot follow the groups
    # that the Rpath rule leaves integrated, and within three years the run
    # is four orders of magnitude from its base. The last places in which the
    # stanza update differs grow with it (to 4e-11 here), so the loops are
    # held to the last places while the run is at its base, and to 1e-8 after.
    biomass = np.asarray(ref.out_Biomass, dtype=float)
    start = biomass[0]
    moved = np.any(np.abs(biomass[:, start > 0] / start[start > 0] - 1) > 0.01, axis=1)
    at_base = int(np.argmax(moved))
    assert 6 <= at_base < len(biomass)
    np.testing.assert_allclose(
        np.asarray(out.out_Biomass)[:at_base], biomass[:at_base], rtol=1e-12, atol=0
    )
    _assert_same(ref, out, 1e-8)


def test_loop_is_used(monkeypatch):
    sc = example_ecosim_scenario("Curonian_Lagoon", years=range(1, 3))
    built = []
    orig = ecosim_fast.CompiledRun.build.__func__

    def spy(cls, *a, **k):
        run = orig(cls, *a, **k)
        built.append((k.get("method"), run is not None))
        return run

    monkeypatch.setattr(ecosim_fast.CompiledRun, "build", classmethod(spy))
    _run(sc, True, monkeypatch)
    assert built == [("AB", True)]


def test_switch_off_keeps_python(monkeypatch):
    sc = example_ecosim_scenario("Curonian_Lagoon", years=range(1, 3))
    monkeypatch.setattr(
        ecosim_fast.FastRK4,
        "deriv",
        lambda *a, **k: pytest.fail("compiled derivative used"),
    )
    _run(sc, False, monkeypatch)


def test_on_month_keeps_the_history(monkeypatch):
    """Month by month (the app), the AB history carries across calls."""
    sc = example_ecosim_scenario("Central_Baltic", years=range(1, 3))
    seen = []
    out = _run(sc, True, monkeypatch, on_month=lambda m, n: seen.append(m))
    assert seen == list(range(1, 25))
    _assert_same(_run(sc, True, monkeypatch), out, 0)
    with pytest.raises(RunCancelled, match="after month 5 of 24"):
        _run(sc, True, monkeypatch, on_month=lambda m, n: m == 5)


def test_rates_rows_are_tot_gain_and_loss():
    """The rows 5-6 _deriv fills on request are deriv_vector's TotGain and
    TotLoss."""
    from pypath.core.ecosim import _run_setup
    from pypath.core.ecosim_deriv import deriv_vector, fishing_mortality

    sc = example_ecosim_scenario("Lithuanian_Coast", years=range(1, 3))
    setup = _run_setup(sc, None)
    p, fd = setup.params_dict, setup.fishing_dict
    fast = ecosim_fast.FastRK4(p, fd)
    forcing = {"Ftime": np.ones(len(sc.params.B_BaseRef))}
    f, lf = fishing_mortality(p, forcing, fd)
    packed = fast.month(forcing, f, lf, 1, 1.0 / 12.0)
    state = np.asarray(sc.start_state.Biomass, dtype=float) * 1.1
    d, rates = fast.deriv(state, packed, frozen=True)
    ref: dict = {}
    d_ref = deriv_vector(state.copy(), p, forcing, fd, rates=ref)
    np.testing.assert_array_equal(d, d_ref)
    np.testing.assert_array_equal(rates[5], ref["TotGain"])
    np.testing.assert_array_equal(rates[6], ref["TotLoss"])
