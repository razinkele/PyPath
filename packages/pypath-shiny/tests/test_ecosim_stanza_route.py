"""A scenario built from the balanced model keeps the multi-stanza age structure.

The Ecosim page's "The balanced model and the settings below" route rebuilt
the parameters from the balanced model, which holds no stanza tables, so
juveniles and adults ran as unlinked ordinary groups. It is the default
route for an imported EwE database and the only one for a CSV upload and for
Home's built-in example. On the Central Baltic example, with effort doubled
from year 3, adult cod ended 20 years at 0.15 of its start where the
library's own route gives 0.46.
"""

import ast
import copy
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.core.stanzas import has_stanza_tables
from pypath.examples import load_example_model

from pypath_shiny.pages import ecopath as ecopath_page
from pypath_shiny.pages import ecosim as ecosim_page
from pypath_shiny.pages.ecosim import scenario_from_balanced_model
from pypath_shiny.pages.home import build_example_params
from pypath_shiny.services.balanced_source import (
    age_structure_lost,
    age_structure_note,
    record_balance,
    stanza_tables_for,
)
from tests.test_ecosim_continuous_ui import _ecosim_tree, _find_function

APP_PATH = Path(__file__).parents[1] / "src" / "pypath_shiny" / "app.py"
YEARS = range(1, 11)

pytestmark = pytest.mark.filterwarnings(
    "ignore:DetFate columns with zero source fractions:UserWarning"
)


@pytest.fixture(scope="module", params=["home", "Central_Baltic"])
def example(request):
    """A model built in code with one multi-stanza group, and an EwE one with three.

    Home's built-in example runs under Rpath's rules; the Central Baltic
    example is read from an EwE-F model, so it runs under EwE's.
    """
    if request.param == "home":
        params = build_example_params()
    else:
        params = load_example_model(request.param)
    assert has_stanza_tables(params.stanzas)
    return params, rpath(params)


def _page_scenario(model, stanzas):
    return scenario_from_balanced_model(
        model,
        list(model.Group),
        list(model.type),
        years=YEARS,
        vulnerability=2.0,
        stanzas=stanzas,
    )


def _doubled_effort_run(scenario):
    scenario.fishing.ForcedEffort[24:, 1:] = 2.0
    return rsim_run(scenario, method="RK4").out_Biomass


# --- the scenario ------------------------------------------------------------


def test_the_scenario_has_the_age_structure_of_its_parameters(example):
    params, model = example
    assert _page_scenario(model, params.stanzas).stanzas is not None


def test_the_page_route_runs_as_the_library_route_does(example):
    params, model = example
    library = rsim_scenario(model, params, years=YEARS, vulnerability=2.0)
    page = _page_scenario(model, params.stanzas)
    np.testing.assert_allclose(
        _doubled_effort_run(page), _doubled_effort_run(library), rtol=1e-12
    )


def test_a_model_without_stanzas_still_gets_a_scenario(balanced_rpath_model):
    assert _page_scenario(balanced_rpath_model, None).stanzas is None


# --- what a balanced model was balanced from ---------------------------------


def test_the_record_gives_the_tables_to_the_model_it_was_made_for(example):
    params, model = example
    record = record_balance(model, params)
    assert has_stanza_tables(stanza_tables_for(model, record))


def test_another_model_gets_no_tables(example):
    params, model = example
    record = record_balance(model, params)
    assert stanza_tables_for(copy.copy(model), record) is None
    assert stanza_tables_for(model, None) is None


def test_the_record_keeps_the_tables_as_they_were_at_the_balance(example):
    """The Ecopath page edits its parameters in place after a balance."""
    params, model = example
    edited = copy.deepcopy(params)
    record = record_balance(model, edited)
    edited.stanzas.stgroups.loc[0, "VBGF_Ksp"] = 99.0
    kept = stanza_tables_for(model, record)
    assert (
        kept.stgroups.loc[0, "VBGF_Ksp"] == params.stanzas.stgroups.loc[0, "VBGF_Ksp"]
    )


def test_parameters_without_stanzas_record_none(rpath_params, balanced_rpath_model):
    record = record_balance(balanced_rpath_model, rpath_params)
    assert stanza_tables_for(balanced_rpath_model, record) is None


# --- what the page says about it ---------------------------------------------


def test_the_note_counts_the_stanza_groups(example):
    params, model = example
    n = len(params.stanzas.stgroups)
    plural = "s" if n > 1 else ""
    note = age_structure_note(_page_scenario(model, params.stanzas))
    assert note == f" Age structure: {n} multi-stanza group{plural}."


def test_a_scenario_without_stanzas_has_no_note(balanced_rpath_model):
    assert age_structure_note(_page_scenario(balanced_rpath_model, None)) == ""


def test_tables_that_did_not_reach_the_scenario_are_a_loss(example):
    """The core only logs a failed stanza setup; the page must say it."""
    params, model = example
    with_structure = _page_scenario(model, params.stanzas)
    assert not age_structure_lost(params.stanzas, with_structure)
    assert age_structure_lost(params.stanzas, SimpleNamespace(stanzas=None))
    assert not age_structure_lost(None, SimpleNamespace(stanzas=None))


# --- the wiring --------------------------------------------------------------


def _is_call(node, dotted):
    return isinstance(node, ast.Call) and ast.unparse(node.func) == dotted


def test_both_servers_take_the_record():
    for server in (ecopath_page.ecopath_server, ecosim_page.ecosim_server):
        assert inspect.signature(server).parameters["balanced_from"].default is None


def test_the_app_passes_one_record_to_both_servers():
    source = APP_PATH.read_text(encoding="utf-8")
    seen = {}
    for node in ast.walk(ast.parse(source)):
        if _is_call(node, "ecopath.ecopath_server") or _is_call(
            node, "ecosim.ecosim_server"
        ):
            seen[ast.unparse(node.func)] = {
                k.arg: ast.unparse(k.value) for k in node.keywords
            }
    assert len(seen) == 2
    for keywords in seen.values():
        assert keywords.get("balanced_from") == "balanced_from"
    assert "balanced_from = reactive.Value(None)" in source


def test_the_balance_records_its_parameters_before_it_publishes_the_model():
    """A page that reacts to the model must already find its record."""
    tree = ast.parse(Path(ecopath_page.__file__).read_text(encoding="utf-8"))
    records = [n for n in ast.walk(tree) if _is_call(n, "balanced_from.set")]
    assert len(records) == 1
    assert ast.unparse(records[0].args[0]) == "record_balance(model, p)"
    publishes = [
        n.lineno
        for n in ast.walk(tree)
        if _is_call(n, "model_data.set") and ast.unparse(n.args[0]) == "model"
    ]
    assert len(publishes) == 1
    assert records[0].lineno < publishes[0]


def test_create_scenario_asks_for_the_tables_of_its_model():
    create = _find_function(_ecosim_tree(), "_create_scenario")
    calls = [n for n in ast.walk(create) if _is_call(n, "scenario_from_balanced_model")]
    assert len(calls) == 1
    keywords = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert keywords["stanzas"] == "stanza_tables"
    assigned = [
        ast.unparse(n.value)
        for n in ast.walk(create)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "stanza_tables"
    ]
    # None for a stored scenario, which is built from its source's parameters
    assert assigned == ["None", "stanza_tables_for(model, _balanced_from())"]


def test_create_scenario_reports_the_age_structure_and_its_loss():
    create = _find_function(_ecosim_tree(), "_create_scenario")
    lost = [
        n
        for n in ast.walk(create)
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "age_structure_lost(stanza_tables, new_scenario)"
    ]
    assert len(lost) == 1
    assert any(_is_call(n, "notify_warning") for n in ast.walk(lost[0]))
    success = [n for n in ast.walk(create) if _is_call(n, "notify_success")]
    assert len(success) == 1
    assert "age_structure_note(new_scenario)" in ast.unparse(success[0])
