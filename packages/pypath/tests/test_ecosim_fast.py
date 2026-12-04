"""The compiled Ecosim RK4 step and loop (pypath.core.ecosim_fast).

The compiled path must give rsim_run's Python results: bit for bit where
no stanza update is involved, and to a few units in the last place where
the stanza update's exp and power round differently in numba and NumPy.
"""

import inspect

import numpy as np
import pytest

pytest.importorskip("numba")

from pypath.core import ecosim_deriv, ecosim_fast  # noqa: E402
from pypath.core.ecosim import RunCancelled, rsim_run  # noqa: E402
from pypath.examples import example_ecosim_scenario  # noqa: E402

KEYS = (
    "out_Biomass",
    "out_Catch",
    "out_Gear_Catch",
    "out_FishMort",
    "annual_Qlink",
    "stanza_biomass",
    "out_Hden",
    "annual_Biomass",
    "annual_Catch",
)
EXAMPLES = ("Curonian_Lagoon", "Central_Baltic", "Lithuanian_Coast")


def _run(scenario, enabled, monkeypatch, **kw):
    monkeypatch.setattr(ecosim_fast, "ENABLED", enabled)
    return rsim_run(scenario, method="RK4", **kw)


def _assert_same(ref, out, rtol):
    for key in KEYS:
        a, b = getattr(ref, key, None), getattr(out, key, None)
        if a is None and b is None:
            continue
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        assert a.shape == b.shape, key
        if rtol == 0:
            assert np.array_equal(a, b, equal_nan=True), key
        else:
            np.testing.assert_allclose(b, a, rtol=rtol, atol=1e-300, err_msg=key)
    np.testing.assert_allclose(
        out.end_state.Ftime, ref.end_state.Ftime, rtol=max(rtol, 0), atol=0
    )
    np.testing.assert_allclose(
        out.end_state.Biomass, ref.end_state.Biomass, rtol=max(rtol, 0), atol=0
    )
    assert out.crash_year == ref.crash_year
    assert out.crashed_groups == ref.crashed_groups


@pytest.mark.parametrize("name", EXAMPLES)
def test_compiled_loop_matches_python(name, monkeypatch):
    sc = example_ecosim_scenario(name, years=range(1, 4))
    ref = _run(sc, False, monkeypatch)
    out = _run(sc, True, monkeypatch)
    # the stanza update's exp and power: round-off only
    _assert_same(ref, out, 1e-13)


def test_curonian_is_bit_identical(monkeypatch):
    sc = example_ecosim_scenario("Curonian_Lagoon", years=range(1, 6))
    _assert_same(_run(sc, False, monkeypatch), _run(sc, True, monkeypatch), 0)


@pytest.mark.parametrize("name", EXAMPLES)
def test_compiled_step_matches_python(name, monkeypatch):
    """The compiled RK4 step inside rsim_run's own loop (fleet dynamics,
    Ecotracer and mediation keep that loop): same results."""
    sc = example_ecosim_scenario(name, years=range(1, 3))
    monkeypatch.setattr(ecosim_fast.CompiledRun, "build", classmethod(lambda *a: None))
    ref = _run(sc, False, monkeypatch)
    out = _run(sc, True, monkeypatch)
    _assert_same(ref, out, 0)


@pytest.mark.parametrize("name", EXAMPLES)
def test_prey_switching_runs_compiled(name, monkeypatch):
    """EwE6 prey switching (SwitchPower) on the compiled path: the switched
    search rates at each derivative call, then the arena; Qlinks too."""
    sc = example_ecosim_scenario(name, years=range(1, 4))
    n = len(sc.params.B_BaseRef)
    nl = sc.params.NUM_LIVING
    sp = np.zeros(n)
    sp[1 : nl + 1 : 2] = np.linspace(0.5, 2.0, len(range(1, nl + 1, 2)))
    sc.params.SwitchPower = sp
    sc.forcing.ForcedSearch[:, 1 : nl + 1] *= 0.9  # off the base: switching acts
    from pypath.core.ecosim import _run_setup

    setup = _run_setup(sc, None)
    assert ecosim_fast.unsupported_reason(setup.params_dict, setup.fishing_dict) is None
    ref = _run(sc, False, monkeypatch)
    out = _run(sc, True, monkeypatch)
    _assert_same(ref, out, 1e-13)


@pytest.mark.parametrize("rule", ("ewe", "rpath"))
@pytest.mark.parametrize("link", ("vul", "search", "both"))
@pytest.mark.parametrize("switching", (True, False))
def test_link_forcing_runs_compiled(rule, link, switching, monkeypatch):
    """Prey switching with link forcing: the switched links, then the
    month's link vulnerability and search forcing, as deriv_vector applies
    them (link vulnerability needs the EwE arena, so it acts under 'ewe')."""
    from pypath.core.ecopath import rpath
    from pypath.core.ecosim import _run_setup, rsim_scenario
    from pypath.examples import load_example_model

    params = load_example_model("Central_Baltic")
    sc = rsim_scenario(rpath(params), params, years=range(1, 4), fast_group_rule=rule)
    n = len(sc.params.B_BaseRef)
    nl = sc.params.NUM_LIVING
    if switching:
        sp = np.zeros(n)
        sp[1 : nl + 1 : 2] = np.linspace(0.5, 2.0, len(range(1, nl + 1, 2)))
        sc.params.SwitchPower = sp
    sc.forcing.ForcedSearch[:, 1 : nl + 1] *= 0.9
    months = sc.forcing.ForcedSearch.shape[0]
    rng = np.random.default_rng(7)  # multipliers differ month by month
    if link in ("vul", "both"):
        vul = np.ones((months, n, n))
        vul[:, 1 : nl + 1, 1 : nl + 1] = rng.uniform(0.6, 1.6, (months, nl, nl))
        sc.forcing.ForcedVulLink = vul
    if link in ("search", "both"):
        srch = np.ones((months, n, n))
        srch[:, 1 : nl + 1, 1 : nl + 1] = rng.uniform(0.5, 1.5, (months, nl, nl))
        srch[:, 1, 2] = 0.0  # one link switched off
        srch[:, 2, 3] = np.nan  # a NaN multiplier leaves its link alone
        sc.forcing.ForcedSearchLink = srch
    setup = _run_setup(sc, None)
    assert (
        ecosim_fast.unsupported_reason(
            setup.params_dict, setup.fishing_dict, sc.forcing
        )
        is None
    )
    # the whole month loop is compiled (CompiledRun), not just the step
    built = []
    build = ecosim_fast.CompiledRun.build.__func__

    def spy(cls, *a, **k):
        run = build(cls, *a, **k)
        built.append(run)
        return run

    monkeypatch.setattr(ecosim_fast.CompiledRun, "build", classmethod(spy))
    ref = _run(sc, False, monkeypatch)
    out = _run(sc, True, monkeypatch)
    assert built and built[-1] is not None
    _assert_same(ref, out, 1e-13)


def _with_mediation(sc):
    """EwE mediation: two shapes, group and fleet mediators, search-rate and
    vulnerability links (two functions on one link), effort that changes."""
    from tests.test_ewe_mediation import SHAPE_A, SHAPE_B, _mediation

    p = sc.params
    n = p.NUM_GROUPS + 1
    nl = p.NUM_LIVING
    g = int(p.NUM_GEARS)
    w = np.zeros((2, n))
    w[0, 1] = 1.0
    w[0, 3] = 0.5
    w[1, 2] = 1.0
    fw = np.zeros((2, g + 1))
    fw[1, 1] = 0.7  # the first gear mediates shape 1
    links = [
        (2, 1, 0, 1),  # search rate
        (3, 4, 1, 2),  # vulnerability
        (4, 5, 0, 2),
        (4, 5, 1, 2),  # two functions on one link
        (5, 6, 1, 1),
    ]
    p.EweMediation = _mediation(
        np.vstack([SHAPE_A, SHAPE_B]), [300, 500], w, links, p.B_BaseRef, fw
    )
    eff = np.asarray(sc.fishing.ForcedEffort, dtype=float)
    eff[12:, 1] *= 1.6
    sc.fishing.ForcedEffort = eff
    sc.forcing.ForcedSearch[:, 1 : nl + 1] *= 0.9
    return sc


@pytest.mark.parametrize("extra", ("none", "links", "switching"))
@pytest.mark.parametrize("loop", ("compiled", "step"))
def test_ewe_mediation_runs_compiled(extra, loop, monkeypatch):
    """EwE mediation on the compiled path (EwE rule), alone, with link
    forcing and with prey switching; the whole loop is compiled."""
    from pypath.core.ecopath import rpath
    from pypath.core.ecosim import _run_setup, rsim_scenario
    from pypath.examples import load_example_model

    params = load_example_model("Central_Baltic")
    sc = rsim_scenario(rpath(params), params, years=range(1, 4), fast_group_rule="ewe")
    sc = _with_mediation(sc)
    n = len(sc.params.B_BaseRef)
    nl = sc.params.NUM_LIVING
    months = sc.forcing.ForcedSearch.shape[0]
    rng = np.random.default_rng(3)
    if extra == "links":
        vul = np.ones((months, n, n))
        vul[:, 1 : nl + 1, 1 : nl + 1] = rng.uniform(0.7, 1.4, (months, nl, nl))
        sc.forcing.ForcedVulLink = vul
        srch = np.ones((months, n, n))
        srch[:, 1 : nl + 1, 1 : nl + 1] = rng.uniform(0.7, 1.3, (months, nl, nl))
        sc.forcing.ForcedSearchLink = srch
    elif extra == "switching":
        sp = np.zeros(n)
        sp[1 : nl + 1 : 2] = 1.5
        sc.params.SwitchPower = sp
    setup = _run_setup(sc, None)
    assert (
        ecosim_fast.unsupported_reason(
            setup.params_dict, setup.fishing_dict, sc.forcing
        )
        is None
    )
    built = []
    build = ecosim_fast.CompiledRun.build.__func__

    def spy(cls, *a, **k):
        run = None if loop == "step" else build(cls, *a, **k)
        built.append(run)
        return run

    monkeypatch.setattr(ecosim_fast.CompiledRun, "build", classmethod(spy))
    ref = _run(sc, False, monkeypatch)
    out = _run(sc, True, monkeypatch)
    if loop == "compiled":
        assert built and built[-1] is not None
    # mediation changes the run
    sc.params.EweMediation = None
    plain = _run(sc, False, monkeypatch)
    assert not np.allclose(ref.out_Biomass, plain.out_Biomass, rtol=1e-6)
    # bit for bit in the step, but switching's power (b ** s) and the loop's
    # stanza update round differently in numba
    exact = loop == "step" and extra != "switching"
    _assert_same(ref, out, 0 if exact else 1e-13)


def test_on_month_runs_month_by_month(monkeypatch):
    sc = example_ecosim_scenario("Central_Baltic", years=range(1, 3))
    seen = []
    out = _run(sc, True, monkeypatch, on_month=lambda m, n: seen.append((m, n)))
    assert seen == [(m, 24) for m in range(1, 25)]
    ref = _run(sc, True, monkeypatch)
    _assert_same(ref, out, 0)

    def stop(m, n):
        return m == 5

    with pytest.raises(RunCancelled, match="after month 5 of 24"):
        _run(sc, True, monkeypatch, on_month=stop)


def _with_var_pq(sc):
    """UseVarPQ on every consumer, K spread over the groups."""
    p = sc.params
    nl = p.NUM_LIVING
    qb = np.asarray(p.FtimeQBOpt, dtype=float)
    pb = np.asarray(p.PBopt, dtype=float)
    vbk = np.zeros(len(qb))
    aeff = np.zeros(len(qb))
    for i in range(1, nl + 1):
        if qb[i] > 0 and pb[i] > 0:
            vbk[i] = 0.2 + 0.05 * (i % 7)
            aeff[i] = pb[i] / qb[i] * (pb[i] + 3 * vbk[i]) / pb[i]
    p.VbK, p.AssimEff, p.UseVarPQ = vbk, aeff, True
    sc.forcing.ForcedSearch[:, 1 : nl + 1] *= 0.9  # off the base: Z moves
    return sc


def _with_metabolic_model(sc):
    """A Q10 metabolic model with groups at different temperatures, and a
    seasonal activity-respiration forcing on top."""
    from pypath.core.metabolism import MetabolicModel, TemperatureDependence

    p = sc.params
    n = p.NUM_GROUPS + 1
    p.MetabolismModel = MetabolicModel(
        base_metabolism=0.2,
        mass_exponent=0.75,
        reference_mass=1.0,
        temperature_dependence=TemperatureDependence(
            q10_coefficient=2.0, reference_temperature=10.0
        ),
        activity_budget=1.0,
    )
    p.MetabolicTemperature = 8.0 + np.arange(n) % 9
    p.MetabolicBodyMass = 0.5 + np.arange(n) % 4
    months = sc.forcing.ForcedActresp.shape[0]
    season = 1.0 + 0.2 * np.sin(np.arange(months) * 2 * np.pi / 12)
    sc.forcing.ForcedActresp[:] = season[:, None]
    return sc


@pytest.mark.parametrize("name", EXAMPLES)
@pytest.mark.parametrize("option", ("var_pq", "metabolic"))
@pytest.mark.parametrize("loop", ("compiled", "step"))
def test_var_pq_and_metabolic_model_run_compiled(name, option, loop, monkeypatch):
    """UseVarPQ and a metabolic model on the compiled path, in the compiled
    month loop and in the compiled step inside rsim_run's loop."""
    sc = example_ecosim_scenario(name, years=range(1, 4))
    sc = _with_var_pq(sc) if option == "var_pq" else _with_metabolic_model(sc)
    from pypath.core.ecosim import _run_setup

    setup = _run_setup(sc, None)
    assert (
        ecosim_fast.unsupported_reason(
            setup.params_dict, setup.fishing_dict, sc.forcing
        )
        is None
    )
    if loop == "step":
        monkeypatch.setattr(
            ecosim_fast.CompiledRun, "build", classmethod(lambda *a: None)
        )
    ref = _run(sc, False, monkeypatch)
    out = _run(sc, True, monkeypatch)
    # the option changes the run (else the test would prove nothing) ...
    if option == "var_pq":
        sc.params.UseVarPQ = False
    else:
        sc.params.MetabolismModel = None
    plain = _run(sc, False, monkeypatch)  # same forcing, the option off
    assert not np.allclose(ref.out_Biomass, plain.out_Biomass, rtol=1e-6)
    # ... and the compiled path follows the Python step (bit for bit in the
    # step; the compiled loop's stanza update rounds differently)
    _assert_same(ref, out, 0 if loop == "step" else 1e-13)


def test_unsupported_options_fall_back():
    sc = example_ecosim_scenario("Curonian_Lagoon", years=range(1, 3))
    from pypath.core.ecosim import _run_setup

    setup = _run_setup(sc, None)
    p, fd = setup.params_dict, setup.fishing_dict
    assert ecosim_fast.unsupported_reason(p, fd) is None
    for key, value in (
        ("_mediation", object()),
        ("MEDIATION_INTERPOLATE", True),
        ("UseVarPQ", True),  # with VbK too short (below)
        ("ibm_groups", {1: object()}),
        ("INSTRUMENT_GROUPS", [1]),
    ):
        q = dict(p)
        q[key] = value
        if key == "UseVarPQ":
            q["VbK"] = q["AssimEff"] = np.zeros(2)
        if key == "MEDIATION_INTERPOLATE":
            q["EweMediation"] = object()
        assert ecosim_fast.unsupported_reason(q, fd), key


def test_pairwise_sum_is_numpys():
    rng = np.random.default_rng(7)
    for n in list(range(0, 400)) + [1000, 1029, 4096]:
        a = rng.standard_normal(n + 3) * 10.0 ** rng.uniform(-8, 8, n + 3)
        assert ecosim_fast._pw_sum(a, 3, n) == np.sum(a[3 : 3 + n])


def test_consumption_copy_matches_deriv_kernel():
    """ecosim_fast keeps its own compiled copy of the consumption loop."""
    src = inspect.getsource(ecosim_deriv._compute_consumption_sparse_flat)
    copy = inspect.getsource(ecosim_fast._consumption_flat.py_func)
    strip = lambda s: s.split(":", 1)[1].split('"""', 2)[2]  # noqa: E731
    assert strip(src) == strip(copy)
