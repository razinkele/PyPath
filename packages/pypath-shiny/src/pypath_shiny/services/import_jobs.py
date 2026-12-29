"""What the Data Import page's worker threads run, and how a result lands.

The first group of functions waits for a server or a disk: the EcoBase
list and one of its models, an EwE database. The page hands them to a
worker thread (``services.io_tasks.blocking_task``), so they read no input
and show nothing. The second group is what the page does with a finished
job, kept here so that it can be tested without a session. This module
imports no Shiny.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd
from pypath.io.biodata import APIConnectionError, SpeciesNotFoundError
from pypath.io.ecobase import (
    ecobase_to_rpath,
    get_ecobase_model,
    list_ecobase_models,
    search_ecobase_models,
)
from pypath.io.ewemdb import read_ewemdb

from pypath_shiny.services.tasks import TaskState, TaskStatus, finish_task

logger = logging.getLogger(__name__)

__all__ = [
    "PreviewOrder",
    "SpeciesLanding",
    "count_diet_entries",
    "download_ecobase_model",
    "ewe_import_note",
    "fetch_ecobase_models",
    "import_ewe_database",
    "land_species_fetch",
]


# --- on a worker thread ---------------------------------------------------------


def fetch_ecobase_models(search_term: str = "", ecosystem: str = "") -> pd.DataFrame:
    """The public EcoBase models, filtered where a filter is given.

    One download of the list either way. ``search_term`` is looked for in
    every text field, ``ecosystem`` in the ecosystem type, both without
    regard to case. The rows are numbered from 0: the page's table selects
    a model by its position.
    """
    models = list_ecobase_models()
    if search_term:
        models = search_ecobase_models(search_term, models_df=models)
    models = models.reset_index(drop=True)
    if ecosystem:
        wanted = (
            models["ecosystem_type"]
            .str.lower()
            .str.contains(ecosystem.lower(), na=False)
        )
        models = models[wanted].reset_index(drop=True)
    return models


def download_ecobase_model(model_id: Any):
    """One EcoBase model as Ecopath parameters."""
    return ecobase_to_rpath(get_ecobase_model(int(model_id)))


def import_ewe_database(
    filepath: str, display_name: str, scenario: int, with_source: bool
) -> tuple[Any, Optional[dict]]:
    """An EwE database's Ecopath model, and what else the database holds.

    Returns ``(params, record)``. The record (the database's Ecosim
    scenarios, time-series datasets and Ecospace scenarios, for the other
    pages) is made when ``with_source`` is true; it is None when the
    listing fails, and the model still stands.
    """
    params = read_ewemdb(filepath, scenario=scenario)
    record = None
    if with_source:
        # here, not at the top: the pages import this module
        from pypath_shiny.pages import ewe_scenario

        try:
            record = ewe_scenario.ewe_source_record(
                filepath, display_name, scenario, params
            )
        except Exception as error:
            logger.debug("EwE Ecosim scenarios not listed: %s", error)
    return params, record


# --- on the loop, with a finished job --------------------------------------------


class PreviewOrder:
    """Which finished request may fill the page's one preview.

    An EcoBase download and an EwE import run on worker threads and may end
    in either order; both fill the one preview, as does a model made from
    biodiversity data. Each request takes a number when it starts
    (``start``) and asks with it before it fills the preview (``may_show``).
    One that ends after a later request has filled the preview is not
    shown, so the preview holds what was asked for last and came, as it did
    when every request ran to its end before the next began.
    """

    def __init__(self) -> None:
        self._started = 0
        self._shown = 0

    def start(self) -> int:
        """The number of a request that starts now."""
        self._started += 1
        return self._started

    def may_show(self, ticket: int) -> bool:
        """Whether the request numbered ``ticket`` may fill the preview now.

        It may unless a later one has; saying yes notes it as shown.
        """
        # TODO(maintainer): the other way is to start no second import while
        # one is under way (a notice instead of a second worker). That needs
        # no numbers, and makes the visitor wait for a slow EcoBase.
        if ticket < self._shown:
            return False
        self._shown = ticket
        return True


def count_diet_entries(params) -> int:
    """How many prey a model's predators eat: the positive diet cells."""
    diet = params.diet.drop(columns="Group", errors="ignore")
    values = diet.apply(pd.to_numeric, errors="coerce")
    return int((values > 0).sum().sum())


def ewe_import_note(params) -> str:
    """One line on an imported model: groups, remarks, age structure."""
    note = f"Imported model with {len(params.model)} groups"
    remarks = getattr(params, "remarks", None)
    if remarks is not None:
        said = sum(
            1
            for column in remarks.columns
            if column != "Group"
            for value in remarks[column]
            if str(value).strip()
        )
        note += f", {said} remarks"
    stanzas = getattr(params, "stanzas", None)
    if stanzas is not None and stanzas.n_stanza_groups > 0:
        stages = len(stanzas.stindiv) if stanzas.stindiv is not None else 0
        note += f", {stanzas.n_stanza_groups} stanza group(s) with {stages} life stages"
    return note


@dataclass(frozen=True)
class SpeciesLanding:
    """What a finished species lookup puts on the page.

    Parameters
    ----------
    state : TaskState
        The lookup's state after it.
    notice : tuple of str
        ``(kind, text)`` of the notification: "message", "warning" or
        "error".
    table : pandas.DataFrame, optional
        The species found, when there are any.
    """

    state: TaskState
    notice: tuple[str, str]
    table: Optional[pd.DataFrame] = None


def land_species_fetch(
    state: TaskState, outcome: tuple[str, Any], n_requested: int
) -> Optional[SpeciesLanding]:
    """What to show for a finished species lookup, or None to drop it.

    ``outcome`` is ``services.io_tasks.task_outcome``'s. A lookup whose
    state is no longer running was cancelled meanwhile: its result is
    dropped.
    """
    if state.status is not TaskStatus.RUNNING:
        return None
    kind, value = outcome
    if kind == "error":
        if isinstance(value, SpeciesNotFoundError):
            notice = ("warning", f"Species not found: {value}")
            message = "Species lookup failed"
        elif isinstance(value, APIConnectionError):
            notice = ("error", f"API connection error: {value}")
            message = "API connection failed"
        else:
            notice = ("error", f"Error fetching data: {value}")
            message = "Unexpected fetch error"
        failed = finish_task(state, success=False, message=message, error=notice[1])
        return SpeciesLanding(failed, notice)
    if value is None or len(value) == 0:
        warning = "No species data retrieved. Check species names and try again."
        failed = finish_task(
            state, success=False, message="Fetch returned no data", error=warning
        )
        return SpeciesLanding(failed, ("warning", warning))
    done = f"Successfully fetched data for {len(value)}/{n_requested} species!"
    return SpeciesLanding(
        finish_task(state, success=True, message=done), ("message", done), value
    )
