"""A recruitment gap longer than the first stanza, against Rpath's own run.

Rpath 1.1.0 ran its example model (REco: four stocks of two stanzas each)
for ten years with the recruitment of Roundfish1 switched off in months 1
to 36; the juvenile stanza lasts 24 (``scripts/extract_rpath_recruitment_gap.R``).
In Rpath the juveniles stand at the 1e-30 that SplitSetPred leaves for
fourteen rows: thirteen months without a fish, and the month in which the
first new recruits weigh nothing yet. Then they come back, and no value of
the run is missing or negative: Rpath divides a month's loss and food gain
by those placeholders and gets rates, because each of them shrinks with
what it is divided by.

``rsim_run`` is held to that run under the Rpath rule set, with RK4 and
with Adams-Bashforth, through the compiled month loop and the Python loop:

* the juveniles are gone in the rows in which Rpath's are;
* in the first month of their return they are between 0.45 and 1 of
  Rpath's. PyPath gives recruits that enter a stanza without fish the
  stanza's base month (``stanzas.split_update``); Rpath gives them the
  rates of a vanishing stock, whose food gain per fish is about twice the
  base with the default vulnerability of 2. A month later the two are
  within 6 %, two months later within 1.5 %;
* before the stanza runs empty, and from a year after the return, every
  group is within 1e-4 of Rpath.

Before the base month the Adams-Bashforth run lost the stock for good: the
recruits died in the month they entered the empty stanza. The RK4 run
already had Rpath's numbers for this stock, in every row; it went wrong
where a stanza group has an imported diet, which none of this model has.
Its first month of the return is now the base month too.

Which row is which month. ``rk4_run`` writes a month's row after its step;
``Adams_run`` writes the biomass the month started with, in which the
stanza update has already put the stanza groups' new biomass in place. So
row m of a reference file (counted from 1) is ``rsim_run``'s row m, except
for the groups without stanzas under Adams-Bashforth, which are its row
m - 1.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pypath.core import ecosim_fast
from pypath.core.ecosim import rsim_run, rsim_scenario
from tests.continuous_support import needs_reco, reco_stanzas

ECOSIM = Path(__file__).parent / "data" / "rpath_reference" / "ecosim"
REFERENCE = {
    "RK4": ECOSIM / "biomass_recruitment_gap.csv",
    "AB": ECOSIM / "biomass_recruitment_gap_ab.csv",
}
YEARS = 10
# months without recruits; the juvenile stanza lasts 24
GAP = 36
JUV, ADULT = "JuvRoundfish1", "AduRoundfish1"
# Rpath's rows 24 to 37 (counted from 0 here): the juveniles at 1e-30
GONE = range(23, 37)
# the first row in which the juveniles have a biomass again
BACK = GONE[-1] + 1

pytestmark = needs_reco
METHODS = ["RK4", "AB"]


def _reference(method):
    return pd.read_csv(REFERENCE[method]).drop(columns="Month")


def _scenario():
    model, params = reco_stanzas()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scen = rsim_scenario(
            model, params, years=range(1, YEARS + 1), fast_group_rule="rpath"
        )
    # like Rpath, the forcing is read at the group of the last stanza
    scen.forcing.ForcedRecs[:GAP, scen.params.spname.index(ADULT)] = 0.0
    return scen


def _as_rpath_writes(biomass, scen, method, groups):
    """``rsim_run``'s biomass in the rows of a reference file."""
    names = list(scen.params.spname)
    st = scen.stanzas
    in_a_stanza = {
        int(st.ecopath_code[isp, ist])
        for isp in range(1, int(st.n_split) + 1)
        for ist in range(1, int(st.n_stanzas[isp]) + 1)
    }
    rows = YEARS * 12
    out = np.empty((rows, len(groups)))
    for k, group in enumerate(groups):
        g = names.index(group)
        after_the_step = method == "RK4" or g in in_a_stanza
        out[:, k] = biomass[1 : rows + 1, g] if after_the_step else biomass[:rows, g]
    return out


_RUNS = {}


@pytest.fixture(params=["compiled", "python"])
def run(request, monkeypatch):
    """``run(method)``: the gap run in Rpath's rows, with the reference,
    through the compiled month loop or through the Python loop. Each has
    its own stanza update. A run is made once for the tests that read it."""
    path = request.param
    built = []
    if path == "python":
        monkeypatch.setattr(ecosim_fast, "ENABLED", False)
    elif not ecosim_fast.ENABLED:
        pytest.skip("no compiled loop here")
    else:
        build = ecosim_fast.CompiledRun.build.__func__

        def spy(cls, *args, **kwargs):
            compiled = build(cls, *args, **kwargs)
            built.append(compiled)
            return compiled

        monkeypatch.setattr(ecosim_fast.CompiledRun, "build", classmethod(spy))

    def _run(method):
        if (path, method) not in _RUNS:
            reference = _reference(method)
            scen = _scenario()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                biomass = np.asarray(rsim_run(scen, method=method).out_Biomass)
            if path == "compiled":
                # the whole month loop was compiled, not only the step
                assert built and built[-1] is not None
            _RUNS[path, method] = (
                pd.DataFrame(
                    _as_rpath_writes(biomass, scen, method, list(reference.columns)),
                    columns=reference.columns,
                ),
                reference,
            )
        return _RUNS[path, method]

    return _run


@pytest.mark.parametrize("method", METHODS)
def test_rpath_s_own_run_brings_the_stock_back(method):
    """What the fix rests on, in the reference itself: Rpath loses the
    juveniles for fourteen rows and nothing else goes wrong."""
    reference = _reference(method)
    assert len(reference) == YEARS * 12
    values = reference.to_numpy()
    assert np.isfinite(values).all() and (values > 0).all()
    juveniles, adults = reference[JUV].to_numpy(), reference[ADULT].to_numpy()
    assert list(np.flatnonzero(juveniles < 1e-20)) == list(GONE)
    # above their base two years after the gap, and the adults never far
    assert juveniles[59] > juveniles[0]
    assert adults.min() > 0.7 * adults[0]


@pytest.mark.parametrize("method", METHODS)
def test_the_juveniles_are_gone_in_the_rows_in_which_rpath_s_are(method, run):
    biomass, _ = run(method)
    assert np.isfinite(biomass.to_numpy()).all() and (biomass.to_numpy() > 0).all()
    assert list(np.flatnonzero(biomass[JUV].to_numpy() < 1e-20)) == list(GONE)


@pytest.mark.parametrize("method", METHODS)
def test_the_first_months_of_the_return_stay_close_below_rpath(method, run):
    """The base month is not Rpath's month, and it is the only one that is
    far from it: the juveniles close up from below within a few months."""
    biomass, reference = run(method)
    ratio = (biomass[JUV] / reference[JUV]).to_numpy()[BACK : BACK + 12]
    assert (ratio < 1.001).all(), ratio
    at_least = np.array([0.45, 0.94, 0.985] + [0.995] * 9)
    assert (ratio > at_least).all(), ratio


@pytest.mark.parametrize("method", METHODS)
def test_outside_those_months_every_group_is_rpath_s(method, run):
    """Up to the month the stanza runs empty, and from a year after the
    recruits came back."""
    biomass, reference = run(method)
    error = (np.abs(biomass - reference) / reference).to_numpy()
    for rows in (slice(0, GONE[0]), slice(BACK + 12, None)):
        part = error[rows]
        row, group = np.unravel_index(np.argmax(part), part.shape)
        assert part.max() < 1e-4, (
            f"{reference.columns[group]}, row {rows.start + row + 1}: "
            f"{part.max():.2e} from Rpath"
        )
