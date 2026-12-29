"""The Data Import page's downloads, lookups and file reads run off the event loop.

Measured in a browser before the change, with each call slowed to 8 s:
while one session fetched the EcoBase list, looked species up or imported
a database, another session waited 10.2-10.6 s for its page, and the first
saw neither its progress line nor its Cancel button until the work ended.

Here: what the worker threads run (``services.import_jobs``), how a
finished species lookup lands, and that the page calls none of the
blocking functions on the loop.
"""

import ast
from pathlib import Path

import pandas as pd
import pytest
from pypath.core.params import create_rpath_params
from pypath.io.biodata import APIConnectionError, SpeciesNotFoundError

import pypath_shiny.pages as pages_pkg
from pypath_shiny.pages import ewe_scenario
from pypath_shiny.services import import_jobs
from pypath_shiny.services.import_jobs import (
    PreviewOrder,
    count_diet_entries,
    download_ecobase_model,
    ewe_import_note,
    fetch_ecobase_models,
    import_ewe_database,
    land_species_fetch,
)
from pypath_shiny.services.tasks import (
    TaskState,
    TaskStatus,
    finish_task,
    new_running_task,
)

PAGE = Path(pages_pkg.__file__).parent / "data_import.py"
DATA = Path(__file__).resolve().parents[3] / "Data"
PELAGIC = DATA / "curonian_pelagic.sqlite"  # SQLite: needs no database driver

MODELS = pd.DataFrame(
    {
        "model_number": [1, 2, 3],
        "model_name": ["Baltic proper", "Gulf of Riga", "Peru upwelling"],
        "country": ["Sweden", "Latvia", "Peru"],
        "ecosystem_type": ["Bay/Fjord", "bay/fjord", "Upwelling"],
        "num_groups": [15, 12, 20],
    }
)


@pytest.fixture
def ecobase(monkeypatch):
    """EcoBase without the network; returns the calls made."""
    calls = []

    def fake_list():
        calls.append("list")
        return MODELS.copy()

    monkeypatch.setattr(import_jobs, "list_ecobase_models", fake_list)
    return calls


# --- EcoBase: the list and the search -------------------------------------------


def test_with_nothing_to_search_for_it_is_the_whole_list(ecobase):
    models = fetch_ecobase_models()
    assert models["model_number"].tolist() == [1, 2, 3]
    assert ecobase == ["list"]


def test_a_search_term_filters_the_list_it_fetched(ecobase):
    models = fetch_ecobase_models(search_term="riga")
    assert models["model_name"].tolist() == ["Gulf of Riga"]
    assert ecobase == ["list"]  # one download, not one for the search too


def test_an_ecosystem_type_filters_whatever_its_case(ecobase):
    models = fetch_ecobase_models(ecosystem="BAY")
    assert models["model_number"].tolist() == [1, 2]
    assert models.index.tolist() == [0, 1]  # the table selects by position


def test_both_filters_apply_together(ecobase):
    models = fetch_ecobase_models(search_term="baltic", ecosystem="bay")
    assert models["model_name"].tolist() == ["Baltic proper"]


# --- EcoBase: one model ---------------------------------------------------------


def _params():
    params = create_rpath_params(["Phyto", "Zoo", "Det"], [1, 0, 2])
    params.diet["Zoo"] = [0.7, 0.0, 0.3, 0.0]  # Phyto, Zoo, Det, Import
    return params


def test_a_download_gives_the_model_as_parameters(monkeypatch):
    asked = []
    monkeypatch.setattr(
        import_jobs,
        "get_ecobase_model",
        lambda model_id: asked.append(model_id) or {"id": model_id},
    )
    monkeypatch.setattr(
        import_jobs, "ecobase_to_rpath", lambda data: ("params of", data["id"])
    )
    assert download_ecobase_model("403") == ("params of", 403)
    assert asked == [403]  # as a number, whatever the table held


def test_diet_entries_are_the_positive_cells():
    assert count_diet_entries(_params()) == 2


# --- an EwE database ------------------------------------------------------------


@pytest.fixture(scope="module")
def pelagic():
    if not PELAGIC.exists():
        pytest.skip("the Curonian pelagic database is not here")
    return str(PELAGIC)


def test_an_import_reads_the_model_and_lists_what_the_database_holds(pelagic):
    params, record = import_ewe_database(pelagic, "pelagic.sqlite", 1, True)
    assert len(params.model) > 3
    assert record["name"] == "pelagic.sqlite"
    assert record["scenario"] == 1
    assert record["groups"] == [str(g).strip() for g in params.model["Group"]]


def test_without_a_page_to_tell_no_record_is_made(pelagic):
    params, record = import_ewe_database(pelagic, "pelagic.sqlite", 1, False)
    assert len(params.model) > 3
    assert record is None


def test_the_model_still_stands_when_its_scenarios_cannot_be_listed(
    pelagic, monkeypatch
):
    def broken(*args, **kwargs):
        raise RuntimeError("no scenario table")

    monkeypatch.setattr(ewe_scenario, "ewe_source_record", broken)
    params, record = import_ewe_database(pelagic, "pelagic.sqlite", 1, True)
    assert len(params.model) > 3
    assert record is None


def test_the_note_counts_groups():
    assert ewe_import_note(_params()) == "Imported model with 3 groups"


def test_the_note_counts_remarks_that_say_something():
    params = _params()
    params.remarks = pd.DataFrame(
        {"Group": ["Phyto", "Zoo", "Det"], "Biomass": ["survey 2019", "", "  "]}
    )
    assert ewe_import_note(params) == "Imported model with 3 groups, 1 remarks"


def test_the_note_names_the_age_structure(pelagic):
    params, _ = import_ewe_database(
        str(DATA / "Curonian_Cohorts.sqlite"), "c", 1, False
    )
    note = ewe_import_note(params)
    n = params.stanzas.n_stanza_groups
    assert n > 0
    assert f"{n} stanza group(s) with {len(params.stanzas.stindiv)} life stages" in note


# --- a species lookup that has finished -----------------------------------------

RUNNING = new_running_task("biodata-fetch-1", "Fetching data for 2 species")
TABLE = pd.DataFrame({"common_name": ["Cod", "Herring"], "trophic_level": [4.4, 3.2]})


def test_a_table_lands_as_a_success():
    landing = land_species_fetch(RUNNING, ("success", TABLE), n_requested=3)
    assert landing.table is TABLE
    assert landing.state.status is TaskStatus.SUCCESS
    assert landing.notice == ("message", "Successfully fetched data for 2/3 species!")
    assert landing.state.message == landing.notice[1]


@pytest.mark.parametrize("empty", [None, pd.DataFrame()])
def test_no_rows_is_a_warning_and_no_table(empty):
    landing = land_species_fetch(RUNNING, ("success", empty), n_requested=2)
    assert landing.table is None
    assert landing.state.status is TaskStatus.ERROR
    assert landing.notice[0] == "warning"
    assert "No species data retrieved" in landing.notice[1]


@pytest.mark.parametrize(
    "error, kind, starts, message",
    [
        (
            SpeciesNotFoundError("Zzz"),
            "warning",
            "Species not found: Zzz",
            "Species lookup failed",
        ),
        (
            APIConnectionError("timeout"),
            "error",
            "API connection error: timeout",
            "API connection failed",
        ),
        (
            ValueError("odd"),
            "error",
            "Error fetching data: odd",
            "Unexpected fetch error",
        ),
    ],
)
def test_an_error_lands_by_its_kind(error, kind, starts, message):
    landing = land_species_fetch(RUNNING, ("error", error), n_requested=2)
    assert landing.table is None
    assert landing.state.status is TaskStatus.ERROR
    assert landing.notice == (kind, starts)
    assert landing.state.message == message
    assert landing.state.error == starts


def test_a_result_that_comes_after_cancel_is_dropped():
    cancelled = finish_task(
        RUNNING, success=False, message="Cancelled by user", error="cancelled"
    )
    assert land_species_fetch(cancelled, ("success", TABLE), n_requested=2) is None


def test_a_result_with_no_fetch_under_way_is_dropped():
    idle = TaskState(run_id="biodata-idle")
    assert land_species_fetch(idle, ("success", TABLE), n_requested=2) is None


def test_a_lookup_under_way_shows_no_made_up_percentage():
    """One call that reports no progress: the line names the work only."""
    from pypath_shiny.pages.data_import import _biodata_task_alert

    _class, _icon, line = _biodata_task_alert(RUNNING)
    assert line == "Fetching data for 2 species..."
    assert "%" not in line


# --- the page -------------------------------------------------------------------

# Each of these waits for a server, a disk or a helper program.
BLOCKING = {
    "list_ecobase_models",
    "search_ecobase_models",
    "get_ecobase_model",
    "ecobase_to_rpath",
    "read_ewemdb",
    "batch_get_species_info",
    "fetch_ecobase_models",
    "download_ecobase_model",
    "import_ewe_database",
    "ewe_source_record",
}


def _server():
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    (server,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "import_server"
    ]
    return server


def test_the_page_calls_no_blocking_function_on_the_loop():
    """Everything in the server function runs on the event loop."""
    called = sorted(
        {
            n.func.id
            for n in ast.walk(_server())
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in BLOCKING
        }
    )
    assert called == []


def test_the_page_hands_each_job_to_a_worker_thread():
    handed = {
        n.args[0].id
        for n in ast.walk(_server())
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "blocking_task"
        and n.args
        and isinstance(n.args[0], ast.Name)
    }
    assert handed == {
        "fetch_ecobase_models",
        "download_ecobase_model",
        "import_ewe_database",
        "batch_get_species_info",
    }


def test_cancel_stops_the_page_waiting_for_the_lookup():
    (cancel,) = [
        n
        for n in ast.walk(_server())
        if isinstance(n, ast.FunctionDef) and n.name == "_cancel_biodata_fetch"
    ]
    assert ".cancel()" in ast.unparse(cancel)


# --- one preview for three sources ----------------------------------------------
#
# The EcoBase download and the EwE import run on worker threads and may end
# in either order; both fill the page's one preview, as does a model made
# from biodiversity data. On the event loop the later request always ended
# last. That is kept: the preview holds what was asked for last and came.
# The rule is tested here; that the page keeps to it, with the page's own
# server function, in test_import_preview_order.py.


def test_requests_that_end_in_their_turn_are_shown():
    order = PreviewOrder()
    first, second = order.start(), order.start()

    assert order.may_show(first) is True
    assert order.may_show(second) is True


def test_a_request_that_ends_after_a_later_one_was_shown_is_not_shown():
    order = PreviewOrder()
    download, database = order.start(), order.start()

    assert order.may_show(database) is True
    assert order.may_show(download) is False


def test_an_earlier_request_is_shown_when_the_later_one_brought_nothing():
    # the later one failed: it never asks to be shown
    order = PreviewOrder()
    download, _failed_import = order.start(), order.start()

    assert order.may_show(download) is True


def test_a_request_can_be_shown_again():
    order = PreviewOrder()
    ticket = order.start()

    assert order.may_show(ticket) is True
    assert order.may_show(ticket) is True
