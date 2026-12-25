"""A stanza that holds no fish, and the month recruits enter it again.

Rpath and EwE keep a stanza without fish at placeholders: SplitSetPred
starts its biomass and its consumption index at 1e-30. SplitUpdate divides
the month's loss by the biomass and the month's food gain by the index and
still gets a survival and a growth factor, because in their derivatives
each rate shrinks with what it is divided by.

PyPath's do not. The prey index of the functional response stops at 1e-10
of a group's base biomass, so the predation on a stanza at 1e-30 is that on
one twenty orders of magnitude larger. An RK4 stage then takes the group
below zero, and the imported diet, which goes by the state's biomass, comes
out negative; under the Rpath rule set the rates are taken at the state
floor, 1e-10, twenty orders above the index. On this model the quotients
were a survival of exp(-1.6e19) and growth factors of -4e19 and 3e20:

* recruits that entered a stanza without fish died in their first month, so
  a stock whose recruitment had failed for longer than its first stanza
  lasts never came back (EwE rule set, and Adams-Bashforth under either);
* the age classes without fish took such weights, which the EwE plus group
  reads whatever their numbers: the adults' biomass came out as -4.6e14;
* under the Rpath rule set with RK4 the recruits lived to carry the weight,
  and the juveniles' biomass came out as 6e16.

A stanza below the floor now takes its base month: a month at its own Z,
and the growth that keeps its fish on the weights of its age table.

The model is the blue mussel of test_stanza_plus_group with a predator on
both stanzas, and, where a test asks for it, a fifth of the mussels' diet
imported.
"""

import warnings

import numpy as np
import pytest

from pypath.core import ecosim_deriv, ecosim_fast
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.core.params import create_rpath_params
from pypath.core.stanzas import (
    RATE_FLOOR,
    RsimStanzaState,
    check_stanza_arrays,
    create_stanza_params,
    rpath_stanzas,
    split_set_pred,
    split_update,
)

K, Z_JUV, Z_AD = 1.175, 1.94, 1.75
ADULT_FIRST = 12
# months without recruits: longer than the twelve the juvenile stanza lasts
GAP = 18


def _params(imported=0.0, scale=1.0):
    params = create_rpath_params(
        ["Phyto", "Juv", "Adult", "Crab", "Det"],
        [1, 0, 0, 0, 2],
        stgroups=[None, "Mussel", "Mussel", None, None],
    )
    params.model["Biomass"] = [100.0 * scale, 15.0, 27.0 * scale, scale, 10.0 * scale]
    params.model["PB"] = [50.0, Z_JUV, Z_AD, 1.0, 0.0]
    params.model["QB"] = [0.0, 13.0, 8.0, 4.0, 0.0]
    params.model["EE"] = np.nan  # Ecopath solves EE from B and P/B
    params.model["Unassim"] = [0.0, 0.2, 0.2, 0.2, 0.0]
    params.model["Det"] = [1.0, 1.0, 1.0, 1.0, 0.0]
    diet = params.diet
    diet.loc[diet["Group"] == "Phyto", ["Juv", "Adult"]] = 1.0 - imported
    if imported:
        diet.loc[diet["Group"] == "Import", ["Juv", "Adult"]] = imported
    diet.loc[diet["Group"] == "Juv", "Crab"] = 0.5
    diet.loc[diet["Group"] == "Adult", "Crab"] = 0.5
    params.stanzas = create_stanza_params(
        [{"stanza_group_num": 1, "n_stanzas": 2, "vbgf_ksp": K}],
        [
            {
                "stanza_group_num": 1,
                "stanza_num": 1,
                "group_num": 2,
                "group_name": "Juv",
                "first": 0,
                "last": ADULT_FIRST - 1,
                "z": Z_JUV,
            },
            {
                "stanza_group_num": 1,
                "stanza_num": 2,
                "group_num": 3,
                "group_name": "Adult",
                "first": ADULT_FIRST,
                "last": ADULT_FIRST + 48,
                "z": Z_AD,
                "leading": True,
            },
        ],
    )
    return params


def _scenario(rule, imported=0.0, years=10, bab=0.0, scale=1.0):
    params = _params(imported, scale)
    params.stanzas.stanza_groups[0].bab = bab
    rpath_stanzas(params, rule=rule)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = rpath(params)
        sc = rsim_scenario(
            model, params, years=range(1, years + 1), fast_group_rule=rule
        )
    assert sc.stanzas is not None
    return model, sc


def _run(sc, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(rsim_run(sc, method=method).out_Biomass)


RULES = ["ewe", "rpath"]
METHODS = ["RK4", "AB"]


@pytest.fixture(params=["compiled", "python"])
def run(request, monkeypatch):
    """rsim_run through the compiled month loop, which a run takes where
    numba is installed, and through the Python loop, which it takes
    elsewhere. Each has its own stanza update."""
    if request.param == "python":
        monkeypatch.setattr(ecosim_fast, "ENABLED", False)
        return _run
    if not ecosim_fast.ENABLED:
        pytest.skip("no compiled loop here")
    built = []
    build = ecosim_fast.CompiledRun.build.__func__

    def spy(cls, *a, **k):
        compiled = build(cls, *a, **k)
        built.append(compiled)
        return compiled

    monkeypatch.setattr(ecosim_fast.CompiledRun, "build", classmethod(spy))

    def compiled_run(sc, method):
        del built[:]
        out = _run(sc, method)
        # the whole month loop was compiled, not only the step
        assert built and built[-1] is not None
        return out

    return compiled_run


# ---------------------------------------------------------------------------
# a run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("imported", [0.0, 0.2])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rule", RULES)
def test_a_stock_comes_back_when_its_recruitment_does(rule, method, imported, run):
    """Eighteen months without recruits empty the juvenile stanza. When the
    recruits come again the stock is rebuilt, as it is from any other low."""
    _, sc = _scenario(rule, imported)
    _assert_the_stock_comes_back(sc, method, run)


def _assert_the_stock_comes_back(sc, method, run):
    juv, ad = sc.params.spname.index("Juv"), sc.params.spname.index("Adult")
    sc.forcing.ForcedRecs[:GAP, ad] = 0.0
    b = run(sc, method)
    assert np.isfinite(b).all()
    assert (b >= 0.0).all()
    # the last juveniles grew up in month 12: the stanza holds no fish ...
    assert b[ADULT_FIRST, juv] == 1e-30
    # ... the first recruits weigh nothing yet when the gap ends ...
    assert b[GAP, juv] == 1e-30
    # ... and half a year later they are a stanza again
    assert b[GAP + 6, juv] > 0.05 * b[0, juv]
    # ten years on, both stanzas are back near where they started
    assert b[-1, juv] == pytest.approx(b[0, juv], rel=0.15)
    assert b[-1, ad] == pytest.approx(b[0, ad], rel=0.15)
    # and neither was ever far above it
    assert b[:, juv].max() < 2.0 * b[0, juv]
    assert b[:, ad].max() < 2.0 * b[0, ad]


@pytest.mark.parametrize("rule, method", [("rpath", "bdf"), ("ewe", "lsoda")])
def test_a_stock_comes_back_on_the_continuous_path(rule, method):
    """A continuous method solves the month with SciPy and then takes the
    same stanza update, with the same quotients. Before, the juveniles never
    came back under the Rpath rule set, whichever the solver, and under the
    EwE rule set LSODA stopped in year 4 ("handling time did not converge")."""
    _, sc = _scenario(rule, imported=0.2)
    _assert_the_stock_comes_back(sc, method, _run)


@pytest.mark.parametrize("rule", RULES)
def test_a_stock_a_thousand_times_smaller_comes_back_as_well(rule, run):
    """The floor is read off the age structure. The biomass the rates were
    taken at will not do: under the Rpath rule set that is the month's end
    state, which the run keeps at 1e-10 and above, and a stanza of 0.015
    has its floor a hundred times lower."""
    _, sc = _scenario(rule, imported=0.2, scale=1e-3)
    juv = sc.params.spname.index("Juv")
    assert RATE_FLOOR * sc.params.B_BaseRef[juv] < 0.02 * 1e-10
    _assert_the_stock_comes_back(sc, "RK4", run)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rule", RULES)
def test_a_stock_without_recruits_dies_out_and_does_nothing_else(rule, method, run):
    """With no recruits at all the juveniles grow up and the adults die.
    Before, the age classes that had no fish carried weights of 1e13, and
    under the EwE rule the first of them to reach the plus group made the
    adults' biomass -4e14."""
    _, sc = _scenario(rule, imported=0.2)
    juv, ad = sc.params.spname.index("Juv"), sc.params.spname.index("Adult")
    sc.forcing.ForcedRecs[:, ad] = 0.0
    b = run(sc, method)
    assert np.isfinite(b).all()
    assert (b >= 0.0).all()
    assert (b[ADULT_FIRST:, juv] == 1e-30).all()
    # the adults only decline once the last juveniles have joined them
    adults = b[ADULT_FIRST + 1 :, ad]
    assert (np.diff(adults) < 0.0).all()
    assert adults[-1] < 1e-3 * b[0, ad]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rule", RULES)
def test_the_compiled_loop_gives_the_python_loop_s_run(rule, method, monkeypatch):
    """The two stanza updates are one rule: the runs agree to the last
    places, where numba's exp and power round differently from NumPy's
    (test_ecosim_fast holds every stanza run to the same 1e-13)."""
    if not ecosim_fast.ENABLED:
        pytest.skip("no compiled loop here")
    runs = []
    for enabled in (True, False):
        _, sc = _scenario(rule, imported=0.2)
        ad = sc.params.spname.index("Adult")
        sc.forcing.ForcedRecs[:GAP, ad] = 0.0
        monkeypatch.setattr(ecosim_fast, "ENABLED", enabled)
        runs.append(_run(sc, method))
    np.testing.assert_allclose(runs[0], runs[1], rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("rule", RULES)
def test_the_floor_is_where_predation_stops_shrinking_with_the_prey(rule, monkeypatch):
    """Why RATE_FLOOR is 1e-10. The functional response does not let a
    prey's index go lower, so above it a stanza with half the biomass loses
    half as much to its predators, and below it the loss stays where it is:
    a rate that says nothing about the stanza."""
    _, sc = _scenario(rule, years=2)
    juv = sc.params.spname.index("Juv")
    seen = {}
    real = ecosim_deriv.deriv_vector

    def spy(state, p, forcing, fishing, *a, **k):
        if not seen and "ForcedPrey" in forcing:
            seen.update(p=p, forcing=forcing, fishing=fishing, state=state.copy())
        return real(state, p, forcing, fishing, *a, **k)

    monkeypatch.setattr(ecosim_fast, "ENABLED", False)
    monkeypatch.setattr(ecosim_deriv, "deriv_vector", spy)
    _run(sc, "RK4")
    monkeypatch.undo()

    def eaten(share):
        state = np.array(seen["state"], dtype=float)
        state[juv] = share * sc.params.B_BaseRef[juv]
        rates = {}
        real(state, seen["p"], seen["forcing"], seen["fishing"], rates=rates)
        return float(rates["FoodLoss"][juv])

    assert eaten(4.0 * RATE_FLOOR) > 0.0
    # to a part in a thousand: EwE's handling time moves with the prey too
    assert eaten(4.0 * RATE_FLOOR) == pytest.approx(
        2.0 * eaten(2.0 * RATE_FLOOR), rel=1e-3, abs=0.0
    )
    assert eaten(RATE_FLOOR / 4.0) == pytest.approx(
        eaten(RATE_FLOOR / 2.0), rel=1e-3, abs=0.0
    )
    assert eaten(RATE_FLOOR / 4.0) == pytest.approx(
        eaten(RATE_FLOOR), rel=1e-3, abs=0.0
    )


# ---------------------------------------------------------------------------
# one update
# ---------------------------------------------------------------------------


def _juvenile_ages(st):
    return int(st.age1[1, 1]), int(st.age2[1, 1])


def _state(sc, juvenile_numbers):
    """The base age structure with the juveniles' numbers replaced, and the
    biomass vector SplitSetPred makes of it."""
    st, p = sc.stanzas, sc.params
    state = RsimStanzaState.from_base(st, p.NUM_GROUPS)
    first, last = _juvenile_ages(st)
    state.nage_s[first : last + 1, 1] = juvenile_numbers
    biomass = np.array(p.B_BaseRef, dtype=float)
    split_set_pred(st, state, biomass)
    return state, biomass


def _rates(model, sc, biomass, juv_food, juv_loss):
    """The adults at their Ecopath rates; the juveniles as given."""
    p = sc.params
    juv, ad = p.spname.index("Juv"), p.spname.index("Adult")
    food = np.zeros_like(biomass)
    loss = np.zeros_like(biomass)
    food[ad] = model.QB[ad - 1] * model.Biomass[ad - 1]
    loss[ad] = Z_AD * biomass[ad]
    food[juv] = juv_food
    loss[juv] = juv_loss
    return food, loss


@pytest.mark.parametrize("bab", [0.0, 0.2])
@pytest.mark.parametrize("rule", RULES)
def test_recruits_into_a_stanza_without_fish_live_the_base_month(rule, bab):
    """The stanza holds this month's recruits and nothing else: fish, and no
    biomass. What the derivative says of a group at 1e-30 is not about them."""
    model, sc = _scenario(rule, bab=bab)
    st = sc.stanzas
    juv = sc.params.spname.index("Juv")
    first, last = _juvenile_ages(st)
    numbers = np.zeros(last - first + 1)
    numbers[0] = 7.0
    state, biomass = _state(sc, numbers)
    assert biomass[juv] == 1e-30
    assert state.stanza_pred[juv] == 1e-30
    # the loss of a prey twenty orders larger, the food of a negative stage
    food, loss = _rates(model, sc, biomass, juv_food=-5e-17, juv_loss=2e-15)
    split_update(st, state, biomass, food, loss)
    # a fish's chance to live a month at the stanza's own Z (the age table
    # has the accumulation rate on top of it, a run's month does not) ...
    assert state.nage_s[first + 1, 1] == pytest.approx(
        7.0 * np.exp(-Z_JUV / 12.0), rel=1e-12, abs=0.0
    )
    # ... and the weight the table has for a month-old fish
    assert state.wage_s[first + 1, 1] == pytest.approx(
        st.base_wage_s[first + 1, 1], rel=1e-12, abs=0.0
    )
    assert state.wage_s[first + 1, 1] > 0.0


@pytest.mark.parametrize("juv_food", [-5e-17, 3e-11])
@pytest.mark.parametrize("rule", RULES)
def test_age_classes_without_fish_keep_the_weight_of_their_age(rule, juv_food):
    """No fish, no recruits. The weights are read all the same: by the EwE
    plus group when such a class is the one below it, and by the fish that
    are put there next."""
    model, sc = _scenario(rule)
    st = sc.stanzas
    first, last = _juvenile_ages(st)
    state, biomass = _state(sc, 0.0)
    food, loss = _rates(model, sc, biomass, juv_food=juv_food, juv_loss=2e-15)
    split_update(st, state, biomass, food, loss)
    # every class moved up a month, to the weight the table has for it
    np.testing.assert_allclose(
        state.wage_s[first + 1 : last + 2, 1],
        st.base_wage_s[first + 1 : last + 2, 1],
        rtol=1e-12,
    )
    assert (state.nage_s[first + 1 : last + 2, 1] == 0.0).all()


@pytest.mark.parametrize("rule", RULES)
def test_the_month_s_rates_hold_down_to_the_floor(rule):
    """A stanza takes the month's own survival and growth while its biomass
    is above RATE_FLOOR of its base, and the base month's below."""
    model, sc = _scenario(rule)
    st, p = sc.stanzas, sc.params
    juv = p.spname.index("Juv")
    first, last = _juvenile_ages(st)
    base_numbers = np.array(st.base_nage_s[first : last + 1, 1], dtype=float)
    z_month = 5.0  # a year's loss rate that is not the table's
    for share, survival in (
        (2.0 * RATE_FLOOR, np.exp(-z_month / 12.0)),
        (0.5 * RATE_FLOOR, np.exp(-Z_JUV / 12.0)),
    ):
        state, biomass = _state(sc, base_numbers * share)
        held = biomass[juv] - 1e-30
        assert held == pytest.approx(share * p.B_BaseRef[juv], rel=1e-9, abs=0.0)
        # half the food the table was built on, for the stanza as it is
        food, loss = _rates(
            model,
            sc,
            biomass,
            juv_food=0.5 * share * model.QB[juv - 1] * model.Biomass[juv - 1],
            juv_loss=z_month * biomass[juv],
        )
        before = state.nage_s[first, 1]
        split_update(st, state, biomass, food, loss)
        assert state.nage_s[first + 1, 1] == pytest.approx(
            before * survival, rel=1e-12, abs=0.0
        )
        grown = state.wage_s[first + 2, 1] / st.base_wage_s[first + 2, 1]
        if share > RATE_FLOOR:
            assert grown < 0.99  # on half the food a fish is lighter
        else:
            assert grown == pytest.approx(1.0, rel=1e-12, abs=0.0)


def test_a_base_month_is_whole_or_absent():
    """The floor and the two rates it switches to are set up together. An
    age structure without them is run as before, with no floor; one that has
    them in part is not run, and check_stanza_arrays says why."""
    _, sc = _scenario("ewe")
    st, n = sc.stanzas, sc.params.NUM_GROUPS
    assert check_stanza_arrays(st, n) == []
    whole = {k: getattr(st, k) for k in ("base_survival", "base_growth", "rate_floor")}
    for name, values in whole.items():
        assert len(values) == n + 1
        for part in (None, values[:n]):  # missing; one group short
            setattr(st, name, part)
            assert any("base month" in p for p in check_stanza_arrays(st, n)), name
        setattr(st, name, values)
    for name in whole:
        setattr(st, name, None)
    assert check_stanza_arrays(st, n) == []
