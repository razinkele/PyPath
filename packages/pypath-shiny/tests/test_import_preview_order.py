"""The Data Import page's preview holds the model that was asked for last.

The preview has three sources. The EcoBase download and the EwE import run
on worker threads and end in either order; a model made from biodiversity
data is made on the spot. A request that ends after a later one has filled
the preview is not shown (``services.import_jobs.PreviewOrder``), and an
import that is not shown leaves the record of the imported database alone.

Here the page's own server function runs in a session in memory
(``shiny.testserver``), with the workers' jobs replaced by ones that end
when the test lets them: the order in which requests end is the test's to
choose. Nothing touches the network or a database.
"""

import asyncio
import queue
import threading

import pandas as pd
from pypath.core.params import create_rpath_params
from shiny import reactive
from shiny.testserver import test_server_async

from pypath_shiny.pages import data_import as page

WAIT = 20  # seconds, the most a step that takes milliseconds is waited for

MODELS = pd.DataFrame(
    {
        "model_number": [101],
        "model_name": ["Baltic proper"],
        "country": ["Sweden"],
        "ecosystem_type": ["Bay/Fjord"],
        "num_groups": [3],
    }
)


def _model(name):
    return create_rpath_params([f"{name} algae", f"{name} zoo", "Detritus"], [1, 0, 2])


def _name(model):
    """Which of the models above this one is."""
    return str(model.model["Group"].iloc[0]).removesuffix(" algae")


def _species(names, **_options):
    return pd.DataFrame(
        {
            "common_name": names,
            "scientific_name": [f"S. {name}" for name in names],
            "trophic_level": [3.0] * len(names),
            "max_length": [10.0] * len(names),
            "occurrence_count": [5] * len(names),
        }
    )


class _Job:
    """What a worker thread runs: it ends when the test says so."""

    def __init__(self, name, record=None):
        model = _model(name)
        self._result = model if record is None else (model, record)
        self._may_end = threading.Event()

    def run(self, *_arguments):
        assert self._may_end.wait(WAIT), "the test never let this job end"
        return self._result

    def end(self):
        self._may_end.set()


class _Inputs:
    """The session's inputs, and the uploaded file a test cannot send."""

    def __init__(self, inputs, uploaded):
        self._inputs = inputs
        self._uploaded = uploaded

    def __getattr__(self, name):
        if name == "ewemdb_upload":
            return self._uploaded
        return getattr(self._inputs, name)

    def __getitem__(self, name):
        return self._inputs[name]


class _Visitor:
    """One session of the page, and what its visitor does there."""

    def __init__(self, monkeypatch):
        self.notes = []  # (type, text) of every notice the page raised
        self._from_species = _model("made from species")
        self._jobs = []
        self._downloads = queue.SimpleQueue()
        self._imports = queue.SimpleQueue()
        self._upload = []
        self._clicks = {}
        self._session = None
        self._model_data = None
        self._ewe_source = None

        def stand_in(name, job):
            monkeypatch.setattr(page, name, job)

        stand_in("fetch_ecobase_models", lambda **_filters: MODELS)
        stand_in(
            "download_ecobase_model", lambda *a: self._downloads.get_nowait().run(*a)
        )
        stand_in("import_ewe_database", lambda *a: self._imports.get_nowait().run(*a))
        stand_in("batch_get_species_info", _species)
        stand_in("collect_biomass", lambda _table, _read: ({}, []))
        stand_in("biodata_to_rpath", lambda _table, **_options: self._from_species)
        stand_in("get_ewemdb_metadata", lambda _path: {})
        stand_in(
            "_notify_legacy",
            lambda message, type="default", duration=None: self.notes.append(
                (type, str(message))
            ),
        )

    def server(self, input, output, session):
        self._model_data = reactive.Value(None)
        self._ewe_source = reactive.Value(None)
        page.import_server(
            _Inputs(input, lambda: self._upload),
            output,
            session,
            self._model_data,
            self._ewe_source,
        )

    # --- waiting for the page ---------------------------------------------------

    def _answers(self):
        """Notices that answer a request; the ones that announce it are plain."""
        return sum(kind != "default" for kind, _text in self.notes)

    async def _answered(self, since):
        """Wait until the page has answered once more."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + WAIT
        while self._answers() <= since:
            assert loop.time() < deadline, f"no answer; the page said {self.notes}"
            await asyncio.sleep(0.005)

    async def _click(self, button):
        self._clicks[button] = self._clicks.get(button, 0) + 1
        await self._session.set_inputs(**{button: self._clicks[button]})

    # --- what the visitor does --------------------------------------------------

    async def list_models_and_pick_one(self):
        asked = self._answers()
        await self._click("btn_list_all")
        await self._answered(asked)
        await self._session.set_inputs(ecobase_models_table_selected_rows=[0])

    async def ask_for_the_download(self, name="EcoBase"):
        job = _Job(name)
        self._jobs.append(job)
        self._downloads.put(job)
        await self._click("btn_download_ecobase")
        return job

    async def ask_for_the_database(self, name):
        job = _Job(name, record={"name": name})
        self._jobs.append(job)
        self._imports.put(job)
        self._upload = [{"datapath": f"/nowhere/{name}", "name": name}]
        await self._session.set_inputs(ewemdb_scenario=1)
        await self._click("btn_import_ewemdb")
        return job

    async def make_a_model_from_species(self):
        asked = self._answers()
        await self._session.set_inputs(
            biodata_species_list="Cod\nHerring",
            biodata_include_occurrences=False,
            biodata_include_traits=False,
            biodata_area=100,
        )
        await self._click("btn_fetch_biodata")
        await self._answered(asked)
        asked = self._answers()
        await self._click("btn_create_biodata_model")
        await self._answered(asked)

    async def ends(self, job):
        """Let a worker's job end, and wait until the page has taken it."""
        asked = self._answers()
        job.end()
        await self._answered(asked)

    async def use_the_previewed_model(self):
        """Press "Use This Model in Ecopath"; the name of what it hands over."""
        asked = self._answers()
        await self._click("btn_use_imported")
        await self._answered(asked)
        with reactive.isolate():
            return _name(self._model_data.get())

    # --- what another page does ---------------------------------------------------

    def another_page_records(self, record):
        """As Home does for an example it opens: the record is shared."""
        self._ewe_source.set(record)

    # --- what the page shows -----------------------------------------------------

    def imported_database(self):
        with reactive.isolate():
            return self._ewe_source.get()

    def not_shown(self):
        """The notices that say a finished request was not shown."""
        return [text for kind, text in self.notes if kind == "warning"]

    def end_every_job(self):
        for job in self._jobs:
            job.end()


def _visit(monkeypatch, visit):
    """Run ``visit(visitor)`` in a session of the page."""
    visitor = _Visitor(monkeypatch)

    async def in_a_session():
        try:
            async with test_server_async(visitor.server, timeout_secs=WAIT) as session:
                visitor._session = session
                await visit(visitor)
        finally:
            visitor.end_every_job()  # no worker thread is left waiting

    asyncio.run(in_a_session())


def test_requests_that_end_in_their_turn_are_each_shown(monkeypatch):
    async def visit(visitor):
        await visitor.list_models_and_pick_one()
        download = await visitor.ask_for_the_download()
        database = await visitor.ask_for_the_database("A.eweaccdb")
        await visitor.ends(download)
        assert await visitor.use_the_previewed_model() == "EcoBase"
        await visitor.ends(database)

        assert await visitor.use_the_previewed_model() == "A.eweaccdb"
        assert visitor.imported_database() == {"name": "A.eweaccdb"}
        assert visitor.not_shown() == []

    _visit(monkeypatch, visit)


def test_a_download_that_ends_after_a_later_import_is_not_shown(monkeypatch):
    async def visit(visitor):
        await visitor.list_models_and_pick_one()
        download = await visitor.ask_for_the_download()
        database = await visitor.ask_for_the_database("A.eweaccdb")
        await visitor.ends(database)
        await visitor.ends(download)

        assert await visitor.use_the_previewed_model() == "A.eweaccdb"
        assert visitor.imported_database() == {"name": "A.eweaccdb"}
        assert len(visitor.not_shown()) == 1

    _visit(monkeypatch, visit)


def test_an_import_that_ends_after_a_later_download_is_not_shown(monkeypatch):
    async def visit(visitor):
        await visitor.list_models_and_pick_one()
        database = await visitor.ask_for_the_database("A.eweaccdb")
        download = await visitor.ask_for_the_download()
        await visitor.ends(download)
        await visitor.ends(database)

        assert await visitor.use_the_previewed_model() == "EcoBase"
        # the database's record goes with its model, or not at all
        assert visitor.imported_database() is None
        assert len(visitor.not_shown()) == 1

    _visit(monkeypatch, visit)


def test_an_import_that_is_not_shown_leaves_the_record_of_an_earlier_one(monkeypatch):
    async def visit(visitor):
        await visitor.list_models_and_pick_one()
        earlier = await visitor.ask_for_the_database("A.eweaccdb")
        await visitor.ends(earlier)
        database = await visitor.ask_for_the_database("B.eweaccdb")
        download = await visitor.ask_for_the_download()
        await visitor.ends(download)
        await visitor.ends(database)

        assert await visitor.use_the_previewed_model() == "EcoBase"
        # neither replaced by the record of the import not shown, nor cleared
        assert visitor.imported_database() == {"name": "A.eweaccdb"}
        assert len(visitor.not_shown()) == 1

    _visit(monkeypatch, visit)


def test_an_import_that_is_not_shown_leaves_a_record_that_another_page_set(monkeypatch):
    example = {"kind": "ewef_example", "name": "an example"}

    async def visit(visitor):
        await visitor.list_models_and_pick_one()
        visitor.another_page_records(example)
        database = await visitor.ask_for_the_database("A.eweaccdb")
        download = await visitor.ask_for_the_download()
        await visitor.ends(download)
        await visitor.ends(database)

        assert await visitor.use_the_previewed_model() == "EcoBase"
        # the example's record is not this page's to replace or to clear
        assert visitor.imported_database() == example
        assert len(visitor.not_shown()) == 1

    _visit(monkeypatch, visit)


def test_an_import_made_again_is_shown_with_its_record(monkeypatch):
    async def visit(visitor):
        await visitor.list_models_and_pick_one()
        first = await visitor.ask_for_the_database("A.eweaccdb")
        download = await visitor.ask_for_the_download()
        await visitor.ends(download)
        await visitor.ends(first)
        assert visitor.imported_database() is None
        again = await visitor.ask_for_the_database("A.eweaccdb")
        await visitor.ends(again)

        # what the notice of the first import asks for gives both
        assert await visitor.use_the_previewed_model() == "A.eweaccdb"
        assert visitor.imported_database() == {"name": "A.eweaccdb"}
        assert len(visitor.not_shown()) == 1

    _visit(monkeypatch, visit)


def test_a_model_made_from_species_is_not_replaced_by_an_earlier_download(
    monkeypatch,
):
    async def visit(visitor):
        await visitor.list_models_and_pick_one()
        download = await visitor.ask_for_the_download()
        await visitor.make_a_model_from_species()
        await visitor.ends(download)

        assert await visitor.use_the_previewed_model() == "made from species"
        assert len(visitor.not_shown()) == 1

    _visit(monkeypatch, visit)


def test_a_download_that_was_not_shown_is_shown_when_asked_for_again(monkeypatch):
    async def visit(visitor):
        await visitor.list_models_and_pick_one()
        first = await visitor.ask_for_the_download()
        database = await visitor.ask_for_the_database("A.eweaccdb")
        await visitor.ends(database)
        await visitor.ends(first)
        again = await visitor.ask_for_the_download("EcoBase, again")
        await visitor.ends(again)

        assert await visitor.use_the_previewed_model() == "EcoBase, again"
        # the record of the database stays: it is the one last imported
        assert visitor.imported_database() == {"name": "A.eweaccdb"}
        assert len(visitor.not_shown()) == 1

    _visit(monkeypatch, visit)
