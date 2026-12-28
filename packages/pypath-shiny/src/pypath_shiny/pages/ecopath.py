"""Ecopath model page module."""

import itertools
import logging
from typing import List, Union

import numpy as np
import pandas as pd
from pypath.core.ecopath import Rpath, rpath

# pypath imports (path setup handled by app/__init__.py)
from pypath.core.params import RpathParams, create_rpath_params, read_rpath_params
from shiny import Inputs, Outputs, Session, reactive, render, ui

try:
    from shinywidgets import output_widget, render_widget
except ImportError:  # pragma: no cover

    def output_widget(*args, **kwargs):
        kwargs.pop("fillable", None)  # output_plot has no fillable
        return ui.output_plot(*args, **kwargs)

    def render_widget(func):
        return render.plot(func)


# Configuration imports
from pypath_shiny.components import download_icon
from pypath_shiny.config import DEFAULTS, THRESHOLDS, UI
from pypath_shiny.services.balanced_source import record_balance
from pypath_shiny.services.cell_tables import (
    cell_tips_data,
    remarks_by_row,
    with_cell_tips,
)
from pypath_shiny.services.gt_formatters import (
    format_dataframe,
    format_results_summary,
)
from pypath_shiny.services.notifications import (
    notify_error,
    notify_info,
    notify_success,
    notify_warning,
)
from pypath_shiny.services.page_theme import page_themed
from pypath_shiny.services.pedigree_view import (
    has_ewe_pedigree,
    pedigree_cv_table,
    pedigree_index_table,
    pedigree_summary,
)
from pypath_shiny.services.plotly_viz import (  # noqa: E402
    build_ee_figure,
    build_tl_bar_figure,
)
from pypath_shiny.services.tasks import (
    TaskState,
    TaskStatus,
    finish_task,
    new_running_task,
    update_task_progress,
)
from pypath_shiny.services.validation import (
    ValidationIssue,
    ValidationSeverity,
    sort_issues,
    summarize_issues,
)

from .import_validation import (
    get_import_error_suggestion,
    validate_csv_file_pair,
)

# Import shared utilities
from .utils import (
    COLUMN_TOOLTIPS,
    SHADE_DIET,
    SHADE_DISCARDS,
    SHADE_LANDINGS,
    create_cell_styles,
    diet_matrix_labels,
    format_dataframe_for_display,
    is_balanced_model,
    is_rpath_params,
    living_biomass_sum,
    living_production_sum,
    value_shading_styles,
)
from .validation import (
    diet_sum_problems,
    parse_group_types,
    validate_biomass,
    validate_ee,
    validate_model_parameters,
    validate_pb,
)


def _get_groups_from_model(model: Union[Rpath, RpathParams]) -> List[str]:
    """Safely extract group names from Rpath or RpathParams object.

    This helper function provides a unified interface for getting group names
    from either a balanced Rpath model or an unbalanced RpathParams object,
    handling their different internal structures.

    Parameters
    ----------
    model : Union[Rpath, RpathParams]
        Either a balanced Rpath object or unbalanced RpathParams object

    Returns
    -------
    List[str]
        List of group names in the order they appear in the model

    Raises
    ------
    ValueError
        If the model object doesn't have recognizable group information

    Notes
    -----
    **Rpath objects** store group names directly in the `Group` attribute.
    **RpathParams objects** store them in `model` DataFrame under 'Group' column.

    Examples
    --------
    >>> from pypath.core.params import create_rpath_params
    >>> params = create_rpath_params(['Fish', 'Plankton'], [0, 1])
    >>> groups = _get_groups_from_model(params)
    >>> groups
    ['Fish', 'Plankton']
    """
    if is_balanced_model(model):
        # It's a balanced Rpath object
        return list(model.Group)
    elif is_rpath_params(model):
        # It's an RpathParams object
        return list(model.model["Group"])
    else:
        raise ValueError("Cannot determine group names from model object")


logger = logging.getLogger(__name__)


def ecopath_balance_task_alert(task_state: TaskState) -> tuple[str, str, str]:
    """Map Ecopath balancing task state to alert class, icon and message."""
    if task_state.status is TaskStatus.RUNNING:
        return (
            "alert alert-info",
            "bi bi-arrow-repeat me-2",
            f"{task_state.message} ({task_state.progress:.0f}%)",
        )
    if task_state.status is TaskStatus.ERROR:
        msg = task_state.error or task_state.message or "Model balancing failed."
        return ("alert alert-danger", "bi bi-exclamation-triangle me-2", msg)
    if task_state.status is TaskStatus.SUCCESS:
        return (
            "alert alert-success",
            "bi bi-check-circle me-2",
            task_state.message or "Model balanced successfully!",
        )
    return ("", "", "")


STALE_BALANCE_NOTE = (
    "The results shown, and the model the other pages use, are from the last "
    "successful balance."
)


def keeps_its_balance(loaded, attempt_for) -> bool:
    """True when the last balance attempt was made for this very model.

    The page holds one set of parameters at a time; a balance, or a failed
    attempt, belongs to the parameters object it was made for.
    """
    return loaded is not None and loaded is attempt_for


def balance_status_alert(model, task_state: TaskState) -> tuple[str, str, str]:
    """Alert class, icon and message of the balance status card.

    The last attempt comes first: a balance that failed is shown as failed
    even when an earlier one succeeded, and the card then says that the
    results on the page are the earlier ones.
    """
    if model is None:
        alert_class, icon_class, message = ecopath_balance_task_alert(task_state)
        if message:
            return alert_class, icon_class, message
        return (
            "alert alert-info",
            "bi bi-exclamation-circle me-2",
            "Model not yet balanced. Enter parameters and click 'Balance Model'.",
        )

    if task_state.status is TaskStatus.ERROR:
        alert_class, icon_class, message = ecopath_balance_task_alert(task_state)
        return alert_class, icon_class, f"{message} {STALE_BALANCE_NOTE}"

    # Check for issues - convert to int for display
    ee_issues = int(np.sum((model.EE > 1) | (model.EE < 0)))
    if ee_issues > 0:
        return (
            "alert alert-warning",
            "bi bi-exclamation-triangle me-2",
            f"Model balanced with warnings: {ee_issues} groups have EE outside [0,1]",
        )

    model_name = model.eco_name if model.eco_name else "Ecopath"
    return (
        "alert alert-success",
        "bi bi-check-circle me-2",
        f"Model '{model_name}' balanced successfully!",
    )


def living_and_dead_groups(model) -> tuple[List[str], np.ndarray]:
    """(names, row positions) of a balanced model's living and detritus
    groups, fleets left out.

    Groups are picked by type (below 3), not as the first
    ``NUM_LIVING + NUM_DEAD`` rows: Ecopath keeps the model's group order, so
    a fleet listed before a living or detritus group would otherwise be
    plotted and that group dropped. An unbalanced model gives every group.
    """
    groups = _get_groups_from_model(model)
    if is_balanced_model(model):
        types = np.asarray(model.type, dtype=float)[: len(groups)]
        rows = np.flatnonzero(types < 3)
    else:
        rows = np.arange(len(groups))
    return [groups[i] for i in rows], rows


def _recreate_params_from_model(model: Rpath) -> RpathParams:
    """Recreate RpathParams from a balanced Rpath model.

    This function reconstructs an editable RpathParams object from a balanced
    Rpath model, allowing users to modify parameters and re-balance. The
    reconstruction preserves biomass, production, consumption, and diet
    information from the balanced model.

    Parameters
    ----------
    model : Rpath
        A balanced Rpath model object with computed parameters

    Returns
    -------
    RpathParams
        Unbalanced parameter object with values populated from the balanced model.
        This can be edited and re-balanced.

    Raises
    ------
    ValueError
        If model doesn't have required attributes (Group, type, etc.)

    Notes
    -----
    **Reconstructed Parameters:**
    - Biomass, PB, QB, EE, Unassim, BioAcc from balanced model
    - Diet matrix from DC (diet composition) matrix
    - Group types preserved
    - The model's origin (``compat``), which picks Ecosim's default rule

    - Landings/discards per fleet and detritus fate columns

    **Not Reconstructed:**
    - Multi-stanza parameters and remarks - would need separate handling

    The resulting RpathParams object is unbalanced and will need to be
    re-balanced with `rpath()` after any modifications.

    Examples
    --------
    >>> from pypath.core.params import create_rpath_params
    >>> from pypath.core.ecopath import rpath
    >>> params = create_rpath_params(['Fish', 'Plankton'], [0, 1])
    >>> # ... set parameters ...
    >>> balanced = rpath(params)
    >>> # Now recreate editable params
    >>> params_copy = _recreate_params_from_model(balanced)
    >>> # Modify and re-balance
    >>> params_copy.model.loc[0, 'PB'] = 1.5
    >>> new_balanced = rpath(params_copy)
    """
    # Create basic params structure
    groups = _get_groups_from_model(model)

    # Get types
    if is_balanced_model(model) and hasattr(model, "type"):
        types = list(model.type)
    elif is_rpath_params(model) and "Type" in model.model.columns:
        types = list(model.model["Type"])
    else:
        raise ValueError("Cannot determine types from model object")

    params = create_rpath_params(groups, types)
    # The model's origin (roadmap D1): an EwE import keeps EwE's rules.
    params.compat = getattr(model, "compat", "rpath")

    # Fill in the balanced parameter values
    params.model["Biomass"] = model.Biomass
    params.model["PB"] = model.PB
    params.model["QB"] = model.QB
    params.model["EE"] = model.EE
    params.model["Unassim"] = model.Unassim
    params.model["BioAcc"] = model.BA

    # Set types
    params.model["Type"] = types

    # Reconstruct diet matrix from DC (diet composition), by name: DC rows
    # follow every group in the model's order (fleets included) and end with
    # Import; its columns are the living groups (type below 2), in order.
    prey_names, pred_names = diet_matrix_labels(model)
    nliving = len(pred_names)
    dc = np.asarray(model.DC, dtype=float)
    if dc.shape[0] >= len(prey_names) and dc.shape[1] >= nliving:
        diet = params.diet.set_index("Group")
        for j, pred in enumerate(pred_names):
            if pred not in diet.columns:
                continue
            for i, prey in enumerate(prey_names):
                if prey in diet.index:
                    diet.loc[prey, pred] = dc[i, j]
        params.diet = diet.reset_index()
    else:
        logger.warning(
            "DC shape %s does not match %d prey x %d predators; diet not copied",
            dc.shape,
            len(prey_names),
            nliving,
        )

    # Landings / discards per fleet and detritus fate, for non-fleet rows
    type_arr = np.asarray(model.type)
    non_fleet = params.model["Type"] < 3
    fleet_names = [str(g) for g in np.asarray(model.Group)[type_arr == 3]]
    landings = getattr(model, "Landings", None)
    discards = getattr(model, "Discards", None)
    for k, fleet in enumerate(fleet_names):
        if landings is not None and landings.ndim == 2 and landings.shape[1] > k:
            if fleet in params.model.columns:
                params.model.loc[non_fleet, fleet] = landings[type_arr < 3, k]
        if discards is not None and discards.ndim == 2 and discards.shape[1] > k:
            if f"{fleet}.disc" in params.model.columns:
                params.model.loc[non_fleet, f"{fleet}.disc"] = discards[type_arr < 3, k]

    # Detritus fate for every row: fleet rows carry where their discards go
    det_names = [str(g) for g in np.asarray(model.Group)[type_arr == 2]]
    det_fate = getattr(model, "DetFate", None)
    for k, det in enumerate(det_names):
        if det_fate is not None and det_fate.ndim == 2 and det_fate.shape[1] > k:
            if det in params.model.columns and det_fate.shape[0] == len(params.model):
                params.model[det] = det_fate[:, k]

    return params


def _fill_default_detritus_fate(model_df: pd.DataFrame) -> None:
    """Fill missing detritus-fate cells in place before balancing.

    Only empty (NaN) cells get the default, split evenly over the detritus
    groups; values that are present, including fleet rows' discard fates
    from the EwE database, are kept. Detritus rows default to 0: a pool's
    unused surplus leaves the system (as in Rpath and EwE). A fate to
    itself would keep that surplus in the pool, and Ecosim would grow it
    away from the Ecopath balance.
    """
    det_groups = model_df.loc[model_df["Type"] == 2, "Group"].tolist()
    if not det_groups:
        return
    is_dead = model_df["Type"] == 2
    for det in det_groups:
        if det not in model_df.columns:
            model_df[det] = np.nan
        model_df.loc[is_dead, det] = model_df.loc[is_dead, det].fillna(0.0)
        model_df[det] = model_df[det].fillna(1.0 / len(det_groups))


# Public helper to convert DataGrid edits to numeric values
def _convert_input_to_numeric(new_value):
    """Convert a new_value from a DataGrid edit to a numeric value.

    Treat explicit zeros (0 or '0') as valid numeric zero. Treat blank
    strings and None as np.nan.
    """
    if new_value is None:
        return np.nan
    if isinstance(new_value, str) and new_value.strip() == "":
        return np.nan
    try:
        return float(new_value)
    except (ValueError, TypeError):
        # Let caller handle exceptions for invalid numeric formats
        raise


def _notify_legacy(message: str, type: str = "default", duration: int | None = None):
    """Compatibility wrapper while migrating this page to notification services."""
    if type == "error":
        notify_error(message, duration=duration)
    elif type == "warning":
        notify_warning(message, duration=duration)
    elif type == "message":
        notify_success(message, duration=duration)
    else:
        notify_info(message, duration=duration)


def collect_ecopath_validation_issues(
    params_obj: RpathParams | None,
) -> list[ValidationIssue]:
    """Collect pre-balance validation issues for the Ecopath parameter model."""
    issues: list[ValidationIssue] = []

    if params_obj is None or not hasattr(params_obj, "model"):
        issues.append(
            ValidationIssue(
                field="model",
                message="No parameter table loaded.",
                severity=ValidationSeverity.ERROR,
                section="Setup",
            )
        )
        return issues

    model_df = params_obj.model
    if model_df is None or len(model_df) == 0:
        issues.append(
            ValidationIssue(
                field="model",
                message="Parameter table is empty.",
                severity=ValidationSeverity.ERROR,
                section="Setup",
            )
        )
        return issues

    ok, errors = validate_model_parameters(
        model_df,
        check_groups=True,
        check_biomass=True,
        check_pb=True,
        check_ee=False,
    )
    if not ok:
        for idx, message in enumerate(errors):
            issues.append(
                ValidationIssue(
                    field=f"model_{idx}",
                    message=message.splitlines()[0],
                    severity=ValidationSeverity.ERROR,
                    section="Model",
                )
            )

    if hasattr(params_obj, "diet") and params_obj.diet is not None:
        off = diet_sum_problems(model_df, params_obj.diet)
        if off:
            issues.append(
                ValidationIssue(
                    field="diet",
                    message=(
                        "Diet columns do not sum to what their group's type "
                        "calls for; check " + ", ".join(off[:5])
                    ),
                    severity=ValidationSeverity.WARNING,
                    section="Diet",
                )
            )

    if not issues:
        issues.append(
            ValidationIssue(
                field="summary",
                message="No validation issues detected.",
                severity=ValidationSeverity.INFO,
                section="Summary",
            )
        )

    return sort_issues(issues)


def summarize_ecopath_validation_issues(issues: list[ValidationIssue]) -> str:
    """Summarize Ecopath validation issues."""
    return summarize_issues(issues)


def ecopath_ui():
    """Ecopath model page UI."""
    return ui.div(
        ui.h2("Ecopath Mass-Balance Model", class_="mb-4"),
        ui.layout_sidebar(
            # Sidebar for model setup
            ui.sidebar(
                # Run Model section at the top
                ui.h5("Run Model"),
                ui.input_action_button(
                    "btn_balance", "Balance Model", class_="btn-success w-100"
                ),
                ui.download_button(
                    "download_params",
                    "Download Parameters",
                    icon=download_icon(),
                    class_="btn-outline-secondary w-100 mt-2",
                ),
                ui.tags.hr(),
                # Collapsible Model Setup section
                ui.tags.details(
                    ui.tags.summary(
                        ui.tags.strong("Model Setup"),
                        style="cursor: pointer; padding: 5px 0;",
                    ),
                    ui.div(
                        # Model name
                        ui.input_text("eco_name", "Model Name", value="My Ecosystem"),
                        ui.tags.hr(),
                        # Group definition section
                        ui.h6("Define Groups"),
                        ui.input_text_area(
                            "group_names",
                            "Group Names (one per line)",
                            value="Phytoplankton\nZooplankton\nSmall Fish\nLarge Fish\nDetritus\nFleet",
                            rows=6,
                        ),
                        ui.input_text_area(
                            "group_types",
                            "Group Types (one per line: 1=producer, 0=consumer, "
                            "2=detritus, 3=fleet; between 0 and 1 = mixotroph, "
                            "the share of its production that is primary)",
                            value="1\n0\n0\n0\n2\n3",
                            rows=6,
                        ),
                        ui.input_action_button(
                            "btn_create_params",
                            "Create Parameter Template",
                            class_="btn-primary w-100 mt-3",
                        ),
                        ui.tags.hr(),
                        # File upload
                        ui.h6("Or Load from File"),
                        ui.input_file(
                            "upload_params",
                            "Upload model.csv and diet.csv",
                            accept=[".csv"],
                            multiple=True,
                        ),
                        style="padding-top: 10px;",
                    ),
                ),
                role="complementary",
                aria_label="Ecopath settings",
                width=300,
            ),
            # Main content area
            ui.navset_card_tab(
                ui.nav_panel(
                    "Model Parameters",
                    ui.h4("Basic Parameters", class_="mt-3"),
                    # Legend for cell styling
                    ui.div(
                        ui.tags.span(
                            ui.tags.span(
                                "",
                                style="display: inline-block; width: 16px; height: 16px; background-color: var(--pp-cell-nodata-bg, #f0f0f0); border: 1px solid var(--pp-border, #ccc); margin-right: 4px; vertical-align: middle;",
                            ),
                            " No data (was 9999)",
                            style="margin-right: 16px; font-size: 0.85em; color: #666;",
                        ),
                        ui.tags.span(
                            ui.tags.span(
                                "",
                                style="display: inline-block; width: 16px; height: 16px; background-color: var(--pp-cell-remark-bg, #fff9e6); border-bottom: 2px dashed var(--pp-cell-remark-line, #f0ad4e); border-left: 1px solid #ccc; border-right: 1px solid #ccc; border-top: 1px solid #ccc; margin-right: 4px; vertical-align: middle;",
                            ),
                            " Has remark (from EwE file)",
                            style="font-size: 0.85em; color: #666;",
                        ),
                        class_="mb-2",
                    ),
                    ui.output_data_frame("model_params_table"),
                    ui.output_ui("model_params_table_tips"),
                    # Parameter help section
                    ui.div(
                        ui.tags.details(
                            ui.tags.summary(
                                ui.tags.i(class_="bi bi-info-circle me-2"),
                                "Parameter Descriptions",
                                style="cursor: pointer; color: #0066cc;",
                            ),
                            ui.div(
                                ui.tags.dl(
                                    ui.tags.dt("Group"),
                                    ui.tags.dd(
                                        "Name of the functional group (species or group of species)"
                                    ),
                                    ui.tags.dt("Type"),
                                    ui.tags.dd(
                                        "Group type: 0=Consumer, 1=Producer, 2=Detritus, 3=Fleet"
                                    ),
                                    ui.tags.dt("Biomass"),
                                    ui.tags.dd(
                                        "Biomass (t/km²) - standing stock of the group"
                                    ),
                                    ui.tags.dt("PB"),
                                    ui.tags.dd(
                                        "Production/Biomass ratio (1/year) - turnover rate"
                                    ),
                                    ui.tags.dt("QB"),
                                    ui.tags.dd(
                                        "Consumption/Biomass ratio (1/year) - feeding rate (grey for producers/detritus)"
                                    ),
                                    ui.tags.dt("EE"),
                                    ui.tags.dd(
                                        "Ecotrophic Efficiency (0-1) - fraction of production used in the system"
                                    ),
                                    ui.tags.dt("Unassim"),
                                    ui.tags.dd(
                                        "Unassimilated consumption (0-1) - fraction of food not assimilated (grey for producers/detritus)"
                                    ),
                                    ui.tags.dt("BioAcc"),
                                    ui.tags.dd(
                                        "Biomass accumulation rate (t/km²/year) - change in biomass over time"
                                    ),
                                    class_="row",
                                ),
                                class_="mt-3 p-3 border rounded",
                            ),
                        ),
                        class_="mt-2",
                    ),
                    # Show remarks panel if any exist
                    ui.output_ui("remarks_panel"),
                ),
                ui.nav_panel(
                    "Diet Matrix",
                    ui.h4("Diet Composition", class_="mt-3"),
                    ui.p(
                        "Enter diet fractions (columns must sum to 1.0 for each predator)"
                    ),
                    ui.output_data_frame("diet_matrix_table"),
                    ui.p(
                        "Shading: the darker a cell, the larger the share of the "
                        "predator's diet.",
                        class_="text-muted small mt-1",
                    ),
                    ui.output_ui("diet_matrix_table_tips"),
                ),
                ui.nav_panel(
                    "Fisheries",
                    ui.h4("Landings & Discards", class_="mt-3"),
                    ui.output_data_frame("fisheries_table"),
                    ui.p(
                        "Shading: landings blue, discards orange; the darker a "
                        "cell, the larger the catch.",
                        class_="text-muted small mt-1",
                    ),
                ),
                ui.nav_panel(
                    "Model Results",
                    ui.h4("Balanced Model Results", class_="mt-3"),
                    ui.output_ui("balance_validation_summary"),
                    ui.output_ui("balance_status"),
                    ui.output_ui(
                        "model_results_table",
                        style="max-height: 500px; overflow: auto;",
                    ),
                ),
                ui.nav_panel(
                    "Multi-Stanza",
                    ui.h4("Multi-Stanza Groups", class_="mt-3"),
                    ui.p(
                        "Multi-stanza groups link age-structured life stages (e.g., juvenile/adult) "
                        "that share growth and mortality parameters.",
                        class_="text-muted",
                    ),
                    ui.output_ui("stanza_status"),
                    ui.h5("Stanza Group Configuration", class_="mt-3"),
                    ui.output_data_frame("stanza_groups_table"),
                    ui.output_ui("stanza_groups_table_tips"),
                    ui.h5("Individual Life Stages", class_="mt-3"),
                    ui.output_data_frame("stanza_indiv_table"),
                ),
                ui.nav_panel(
                    "Pedigree",
                    ui.h4("Data Pedigree", class_="mt-3"),
                    ui.p(
                        "Where each input came from, as classified in EwE. "
                        "The index value rates the data (0-1, higher is "
                        "better); the CV is the uncertainty Monte Carlo "
                        "samples with.",
                        class_="text-muted",
                    ),
                    ui.output_ui("pedigree_status"),
                    ui.output_ui("pedigree_tables"),
                ),
                ui.nav_panel(
                    "Diagnostics",
                    ui.h4("Model Diagnostics", class_="mt-3"),
                    ui.output_ui("diagnostics_output"),
                    ui.layout_columns(
                        output_widget(
                            "trophic_level_plot",
                            height=UI.plot_height_small_px,
                            fillable=True,
                        ),
                        output_widget(
                            "ee_plot", height=UI.plot_height_small_px, fillable=True
                        ),
                        col_widths=[6, 6],
                    ),
                ),
                full_screen=True,
            ),
        ),
    )


def ecopath_server(
    input: Inputs,
    output: Outputs,
    session: Session,
    model_data: reactive.Value,
    rebalance_mark: reactive.Value | None = None,
    balance_request: reactive.Value | None = None,
    balanced_from: reactive.Value | None = None,
):
    """Ecopath model page server logic.

    ``balance_request``, when given, receives an RpathParams another page
    opened and wants balanced in one step (the Ecosim page's example
    picker): this page adopts it as its parameters and balances it as its
    Balance button does, publishing the balanced model as a new model.

    ``balanced_from``, when given, receives at each balance the model and
    the stanza tables of the parameters it was solved from (see
    :mod:`pypath_shiny.services.balanced_source`).
    """

    # Reactive values for this page
    params = reactive.Value(None)
    # A grid edit changes the model in place, which ``params`` does not see:
    # the edit handlers count here so the grids' tooltip data is rebuilt.
    cell_edits = reactive.value(0)

    def _note_cell_edit() -> None:
        with reactive.isolate():
            cell_edits.set(cell_edits.get() + 1)

    balanced_model = reactive.Value(None)
    balance_task_state = reactive.Value(TaskState(run_id="ecopath-balance-idle"))
    # Plain state, not reactive: set by "Create parameters", which builds a
    # different model without a load; that model's first Balance is not a
    # re-balance, so it leaves the mark clear. Cleared by a successful
    # Balance, and by a load: a load supersedes the created params and
    # clears the switching settings itself, so its first Balance re-balances
    # the loaded model.
    params_status = {"new_since_balance": False}

    # Watch for changes in model_data (from imports or other sources)
    @reactive.effect
    def _sync_model_data():
        """Sync local params with shared model_data."""
        imported = model_data.get()
        if imported is not None:
            # Check if it's an RpathParams (not a balanced Rpath model)
            if is_rpath_params(imported) and hasattr(imported, "diet"):
                # It's RpathParams - use it
                params.set(imported)
                params_status["new_since_balance"] = False
                n_groups = len(imported.model)
                n_diet = imported.diet.iloc[:, 1:].notna().sum().sum()
                _notify_legacy(
                    f"Loaded model: {n_groups} groups, {n_diet} diet values",
                    type="message",
                )
            elif is_balanced_model(imported):
                # If this is the model we just balanced from our own params, keep
                # those params: recreating them from the Rpath would drop
                # stanzas and remarks and round-trip every other column.
                with reactive.isolate():
                    own = balanced_model.get()
                if own is imported:
                    return
                # A balanced Rpath from elsewhere - recreate editable params
                recreated_params = _recreate_params_from_model(imported)
                params.set(recreated_params)
                params_status["new_since_balance"] = False
                _notify_legacy(
                    f"Loaded balanced model: {imported.NUM_GROUPS} groups",
                    type="message",
                )

    @reactive.effect
    def _forget_the_balance_of_another_model():
        """A model that replaces a balanced one has no balance yet.

        Without this the card went on saying that the earlier model "balanced
        successfully", above that model's results. The balance stays when
        the parameters now held are the ones the last attempt was made for
        (a balance another page asked for sets both in one step).
        """
        if keeps_its_balance(params.get(), params_status.get("attempt_for")):
            return
        with reactive.isolate():
            untouched = (
                balanced_model.get() is None
                and balance_task_state.get().status is TaskStatus.IDLE
            )
        if not untouched:
            balanced_model.set(None)
            balance_task_state.set(TaskState(run_id="ecopath-balance-idle"))

    @reactive.effect
    @reactive.event(input.btn_create_params)
    def _create_params():
        """Create parameter template from group definitions."""
        try:
            # Parse group names
            names = [n.strip() for n in input.group_names().split("\n") if n.strip()]
            types_str = [
                t.strip() for t in input.group_types().split("\n") if t.strip()
            ]

            if len(names) != len(types_str):
                _notify_legacy(
                    f"Number of names ({len(names)}) must match number of types ({len(types_str)})",
                    type="error",
                )
                return

            types = parse_group_types(types_str)

            # Create parameters
            new_params = create_rpath_params(names, types)
            params.set(new_params)
            params_status["new_since_balance"] = True

            _notify_legacy(
                f"Created parameter template with {len(names)} groups", type="message"
            )
        except Exception as e:
            _notify_legacy(f"Error creating parameters: {str(e)}", type="error")

    def add_header_tooltips(columns: list) -> list:
        """Create column definitions with tooltips for DataGrid headers."""
        col_defs = []
        for col in columns:
            tooltip = COLUMN_TOOLTIPS.get(col, f"{col} parameter")
            col_defs.append(
                {
                    "id": col,
                    "name": col,
                    "title": tooltip,  # Tooltip on hover
                }
            )
        return col_defs

    @render.data_frame
    def model_params_table():
        """Render editable model parameters table."""
        p = params.get()
        if p is None:
            return render.DataGrid(
                pd.DataFrame({"Message": ["Load or create a model first"]})
            )

        # Select key columns for display
        display_cols = [
            "Group",
            "Type",
            "Biomass",
            "PB",
            "QB",
            "EE",
            "Unassim",
            "BioAcc",
        ]
        cols = [c for c in display_cols if c in p.model.columns]

        df = p.model[cols].copy()

        # Get remarks if available
        remarks_df = (
            p.remarks if hasattr(p, "remarks") and p.remarks is not None else None
        )

        # Get stanza group names if available
        stanza_groups = None
        if hasattr(p, "stanzas") and p.stanzas is not None:
            stindiv = (
                p.stanzas.stindiv
            )  # RpathStanzaParams is a dataclass, access attribute directly
            if stindiv is not None and len(stindiv) > 0:
                stanza_groups = (
                    stindiv["Group"].tolist() if "Group" in stindiv.columns else []
                )

        # Format for display: handle 9999 values, round to 3 decimals, mark cells with remarks
        formatted_df, no_data_mask, remarks_mask, stanza_mask = (
            format_dataframe_for_display(
                df, decimal_places=3, remarks_df=remarks_df, stanza_groups=stanza_groups
            )
        )
        styles = create_cell_styles(
            formatted_df, no_data_mask, remarks_mask, stanza_mask
        )

        return render.DataGrid(
            formatted_df, editable=True, filters=False, styles=styles, width="100%"
        )

    @render.ui
    def model_params_table_tips():
        """What the parameter grid's cell tooltips add: the unrounded values
        and the model's remarks (the grid shows 3 decimals)."""
        cell_edits.get()  # rebuilt after an edit in a grid
        p = params.get()
        if p is None:
            return None
        return cell_tips_data(
            "model_params_table",
            p.model,
            remarks=remarks_by_row(p.model, getattr(p, "remarks", None)),
        )

    @render.ui
    def stanza_groups_table_tips():
        """The unrounded stanza parameters, for that grid's cell tooltips."""
        cell_edits.get()  # rebuilt after an edit in a grid
        p = params.get()
        stanzas = getattr(p, "stanzas", None)
        groups = getattr(stanzas, "stgroups", None)
        if groups is None or len(groups) == 0:
            return None
        return cell_tips_data("stanza_groups_table", groups)

    @render.ui
    def diet_matrix_table_tips():
        """The unrounded diet fractions, for the diet grid's cell tooltips."""
        cell_edits.get()  # rebuilt after an edit in a grid
        p = params.get()
        if p is None:
            return None
        return cell_tips_data("diet_matrix_table", p.diet)

    @render.ui
    def remarks_panel():
        """Show remarks if any exist in the model."""
        p = params.get()
        if p is None:
            return ui.div()  # Return empty div instead of None

        remarks_df = (
            p.remarks if hasattr(p, "remarks") and p.remarks is not None else None
        )
        if remarks_df is None:
            return ui.p(
                ui.tags.i(class_="bi bi-info-circle me-1"),
                "No remarks available. Remarks are imported from EwE database files.",
                class_="text-muted small mt-3",
            )

        # Build list of non-empty remarks
        remarks_list = []
        for idx, row in remarks_df.iterrows():
            group_name = str(row.get("Group", f"Row {idx}"))  # Ensure string
            for col in remarks_df.columns:
                if col != "Group":
                    remark = row.get(col, "")
                    if isinstance(remark, str) and remark.strip():
                        remarks_list.append(
                            {
                                "group": group_name,
                                "parameter": str(col),
                                "remark": str(remark.strip()),
                            }
                        )

        if not remarks_list:
            return ui.p(
                ui.tags.i(class_="bi bi-info-circle me-1"),
                "No remarks found in this model.",
                class_="text-muted small mt-3",
            )

        # Show remarks count
        return ui.p(
            ui.tags.i(class_="bi bi-chat-quote me-1"),
            f"Model has {len(remarks_list)} remarks.",
            class_="text-muted small mt-3",
        )

    @render.data_frame
    def diet_matrix_table():
        """Render editable diet matrix."""
        p = params.get()
        if p is None:
            return render.DataGrid(
                pd.DataFrame({"Message": ["Load or create a model first"]})
            )

        # Format for display: handle 9999 values and round to 3 decimals
        df = p.diet.copy()
        formatted_df, no_data_mask, remarks_mask, _ = format_dataframe_for_display(
            df, decimal_places=3
        )
        base = create_cell_styles(formatted_df, no_data_mask, remarks_mask)
        # each diet fraction shaded by its size (0 to 1, by the square root
        # so that the many small fractions show); a function of the grid's
        # data, so Shiny shades again after a cell edit
        diet_cols = {c: SHADE_DIET for c in formatted_df.columns if c != "Group"}

        def styles(data: pd.DataFrame) -> list:
            return base + value_shading_styles(
                data, diet_cols, scale_max=1.0, sqrt=True, skip=base
            )

        return render.DataGrid(
            formatted_df, editable=True, filters=False, styles=styles
        )

    @render.data_frame
    def fisheries_table():
        """Render fisheries (landings/discards) table."""
        p = params.get()
        if p is None:
            return render.DataGrid(
                pd.DataFrame({"Message": ["Load or create a model first"]})
            )

        model_df = p.model

        # Find fleet columns by looking for columns that are also Type==3 groups
        fleet_groups = model_df[model_df["Type"] == 3]["Group"].tolist()

        # Also check for columns that look like fleet names (not standard params)
        standard_cols = {
            "Group",
            "Type",
            "Biomass",
            "PB",
            "QB",
            "EE",
            "ProdCons",
            "BioAcc",
            "Unassim",
            "DetInput",
            "Detritus",
        }
        potential_fleets = [
            c
            for c in model_df.columns
            if c not in standard_cols and not c.endswith(".disc")
        ]

        # Use fleet groups if available, otherwise use potential fleet columns
        if fleet_groups:
            fleet_names = fleet_groups
        elif potential_fleets:
            fleet_names = potential_fleets
        else:
            return render.DataGrid(
                pd.DataFrame({"Message": ["No fleets defined in the model."]})
            )

        # Build a DataFrame with Group + fleet landings/discards
        living_groups = model_df[model_df["Type"] < 2]

        data = {"Group": living_groups["Group"].tolist()}
        for fleet in fleet_names:
            # Landings
            if fleet in model_df.columns:
                data[f"{fleet}_Land"] = living_groups.index.map(
                    lambda idx: (
                        model_df.at[idx, fleet]
                        if pd.notna(model_df.at[idx, fleet])
                        else None
                    )
                ).tolist()
            else:
                data[f"{fleet}_Land"] = [None] * len(living_groups)

            # Discards
            disc_col = f"{fleet}.disc"
            if disc_col in model_df.columns:
                data[f"{fleet}_Disc"] = living_groups.index.map(
                    lambda idx: (
                        model_df.at[idx, disc_col]
                        if pd.notna(model_df.at[idx, disc_col])
                        else None
                    )
                ).tolist()
            else:
                data[f"{fleet}_Disc"] = [None] * len(living_groups)

        df = pd.DataFrame(data)
        # Format for display: handle 9999 values and round to 3 decimals
        formatted_df, no_data_mask, remarks_mask, _ = format_dataframe_for_display(
            df, decimal_places=3
        )
        base = create_cell_styles(formatted_df, no_data_mask, remarks_mask)
        # landings blue, discards orange, by the square root of the catch over
        # the table's largest (taken again from the data after an edit)
        catch_cols = {
            c: SHADE_DISCARDS if c.endswith("_Disc") else SHADE_LANDINGS
            for c in formatted_df.columns
            if c.endswith("_Land") or c.endswith("_Disc")
        }

        def styles(data: pd.DataFrame) -> list:
            return base + value_shading_styles(data, catch_cols, sqrt=True, skip=base)

        return render.DataGrid(
            formatted_df, editable=True, filters=False, styles=styles
        )

    # === Multi-Stanza Functions ===

    @render.ui
    def pedigree_status():
        """Model pedigree index and measure of fit, or why there is none."""
        cell_edits.get()  # a grid edit changes the model in place
        p = params.get()
        if p is None:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "Load a model to see its pedigree.",
                class_="alert alert-info",
            )
        if not has_ewe_pedigree(p):
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "This model has no EwE pedigree. Pedigree is read from EwE "
                "database files (.ewemdb, .eweaccdb) whose inputs were "
                "classified in EwE (Ecopath > Input > Tools > Pedigree).",
                class_="alert alert-info",
            )
        res = pedigree_summary(p)
        if res is None:
            return ui.div()

        def _fmt(v, digits):
            return "–" if v is None else f"{v:.{digits}f}"

        def _card(title, value, note):
            return ui.div(
                ui.div(title, class_="text-muted small"),
                ui.div(value, class_="fs-4 fw-semibold"),
                ui.div(note, class_="text-muted small"),
                class_="border rounded p-2",
            )

        return ui.div(
            ui.layout_columns(
                _card("Pedigree index", _fmt(res.index, 3), "as EwE reports it"),
                _card("Measure of fit, t*", _fmt(res.t_star, 3), "from that index"),
                _card(
                    "Mean index value",
                    _fmt(res.mean_index, 3),
                    f"t* {_fmt(res.mean_t_star, 3)}",
                ),
                _card(
                    "Inputs rated",
                    str(res.n_inputs),
                    f"{res.n_unassigned} without an index value (count as 0)",
                ),
                col_widths=[3, 3, 3, 3],
            ),
            ui.p(
                "EwE 6.7 adds the index values into a whole-number total, "
                "so the pedigree index it shows can differ from the plain "
                "mean; both are given. Detritus, producers' P/B and Q/B, and "
                "the catch of groups without catch are not rated.",
                class_="text-muted small mt-2",
            ),
        )

    @render.ui
    def pedigree_tables():
        """The pedigree index values and sampling CVs, by group and input."""
        cell_edits.get()  # a grid edit changes the model in place
        p = params.get()
        if p is None or not has_ewe_pedigree(p):
            return ui.div()
        return ui.div(
            ui.h5("Index values (data quality)", class_="mt-3"),
            ui.output_data_frame("pedigree_index_grid"),
            ui.p(
                "Shading: the darker a cell, the better the data; blank = no index "
                "value (no level, or a level without one).",
                class_="text-muted small mt-1",
            ),
            ui.h5("Sampling CV (Monte Carlo)", class_="mt-3"),
            ui.output_data_frame("pedigree_cv_grid"),
            ui.p(
                "CV = the level's confidence range / 200 (EwE samples within "
                "mean ± 2 CV). Inputs without a level keep the default CV of "
                "1.0; blank = not sampled for that group. Catch is shown as "
                "EwE classifies it; PyPath's Monte Carlo does not sample "
                "catches. Shading: the darker a cell, the larger the "
                "uncertainty.",
                class_="text-muted small mt-1",
            ),
        )

    @render.data_frame
    def pedigree_index_grid():
        cell_edits.get()  # a grid edit changes the model in place
        p = params.get()
        if p is None or not has_ewe_pedigree(p):
            return render.DataGrid(pd.DataFrame())
        df = pedigree_index_table(p).round(2)
        cols = {c: SHADE_DIET for c in df.columns if c != "Group"}
        return render.DataGrid(
            df,
            filters=False,
            styles=value_shading_styles(df, cols, scale_max=1.0),
        )

    @render.data_frame
    def pedigree_cv_grid():
        cell_edits.get()  # a grid edit changes the model in place
        p = params.get()
        if p is None or not has_ewe_pedigree(p):
            return render.DataGrid(pd.DataFrame())
        df = pedigree_cv_table(p).round(3)
        cols = {c: SHADE_DISCARDS for c in df.columns if c != "Group"}
        return render.DataGrid(
            df,
            filters=False,
            styles=value_shading_styles(df, cols, scale_max=1.0),
        )

    @render.ui
    def stanza_status():
        """Show multi-stanza status."""
        p = params.get()
        if p is None:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "Load a model to see multi-stanza information.",
                class_="alert alert-info",
            )

        # Check if stanza data exists
        has_stanzas = (
            hasattr(p, "stanzas")
            and p.stanzas is not None
            and p.stanzas.n_stanza_groups > 0
        )

        if not has_stanzas:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "This model has no multi-stanza groups defined. "
                "Multi-stanza groups are used to model age-structured populations "
                "(e.g., juvenile and adult life stages of the same species).",
                class_="alert alert-info",
            )

        n_groups = int(p.stanzas.n_stanza_groups)
        n_stages = int(len(p.stanzas.stindiv)) if p.stanzas.stindiv is not None else 0

        return ui.div(
            ui.tags.i(class_="bi bi-check-circle-fill text-success me-2"),
            f"Model has {n_groups} multi-stanza group(s) with {n_stages} total life stages.",
            class_="alert alert-success",
        )

    @render.data_frame
    def stanza_groups_table():
        """Render stanza groups configuration table."""
        p = params.get()
        if p is None:
            return render.DataGrid(pd.DataFrame({"Message": ["Load a model first"]}))

        has_stanzas = (
            hasattr(p, "stanzas")
            and p.stanzas is not None
            and p.stanzas.stgroups is not None
            and len(p.stanzas.stgroups) > 0
        )

        if not has_stanzas:
            return render.DataGrid(
                pd.DataFrame({"Message": ["No multi-stanza groups in this model"]})
            )

        df = p.stanzas.stgroups.copy()

        # Format for display
        formatted_df, no_data_mask, _, _ = format_dataframe_for_display(
            df, decimal_places=3
        )
        styles = create_cell_styles(formatted_df, no_data_mask, None)

        return render.DataGrid(formatted_df, styles=styles)

    @render.data_frame
    def stanza_indiv_table():
        """Render individual stanza life stages table."""
        p = params.get()
        if p is None:
            return render.DataGrid(pd.DataFrame({"Message": ["Load a model first"]}))

        has_stanzas = (
            hasattr(p, "stanzas")
            and p.stanzas is not None
            and p.stanzas.stindiv is not None
            and len(p.stanzas.stindiv) > 0
        )

        if not has_stanzas:
            return render.DataGrid(
                pd.DataFrame({"Message": ["No multi-stanza life stages in this model"]})
            )

        df = p.stanzas.stindiv.copy()

        # Reorder columns for better display
        preferred_order = [
            "StanzaGroup",
            "Group",
            "StanzaNum",
            "First",
            "Last",
            "Z",
            "Leading",
        ]
        cols = [c for c in preferred_order if c in df.columns]
        cols += [c for c in df.columns if c not in cols]
        df = df[cols]

        # Format for display
        formatted_df, no_data_mask, _, _ = format_dataframe_for_display(
            df, decimal_places=3
        )
        styles = create_cell_styles(formatted_df, no_data_mask, None)

        return render.DataGrid(formatted_df, styles=styles)

    # Cell edits from the editable DataGrids arrive through Shiny's patch
    # mechanism (``@<grid>.set_patch_fn``), not through an input value. The
    # patch function returns the value the grid should display; returning the
    # original cell value reverts an invalid edit.
    def _resolve_patch(renderer, patch):
        """Map a grid patch to (display_df, column_name, group_name)."""
        with reactive.isolate():
            df = renderer.data()
        col_name = df.columns[patch["column_index"]]
        row = df.iloc[patch["row_index"]]
        group_name = str(row["Group"]) if "Group" in df.columns else None
        return df, col_name, group_name

    def _original_cell(df, patch):
        """Return the currently displayed value so an invalid edit is reverted."""
        val = df.iat[patch["row_index"], patch["column_index"]]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        return val

    @model_params_table.set_patch_fn
    def _handle_model_params_edit(*, patch: render.CellPatch) -> render.CellValue:
        """Handle edits to the model parameters table."""
        _note_cell_edit()
        df, col_name, group_name = _resolve_patch(model_params_table, patch)
        original = _original_cell(df, patch)
        new_value = patch["value"]

        with reactive.isolate():
            p = params.get()
        if p is None or group_name is None:
            return original

        if col_name in ("Group", "Type") or col_name not in p.model.columns:
            _notify_legacy(
                f"Column '{col_name}' cannot be edited here",
                type="warning",
                duration=3,
            )
            return original

        # Locate the row by group name: the displayed frame may be a
        # filtered/reordered view of p.model, so positional indices are unsafe.
        matches = p.model.index[p.model["Group"].astype(str) == group_name]
        if len(matches) == 0:
            return original
        row_idx = matches[0]

        try:
            numeric_value = _convert_input_to_numeric(new_value)
        except (ValueError, TypeError):
            _notify_legacy(
                f"Invalid numeric value for {col_name}: '{new_value}'",
                type="error",
                duration=4,
            )
            return original

        is_valid, error_msg = True, None
        if col_name == "Biomass" and not np.isnan(numeric_value):
            is_valid, error_msg = validate_biomass(numeric_value, group_name)
        elif col_name == "PB" and not np.isnan(numeric_value):
            group_type = (
                p.model.loc[row_idx, "Type"] if "Type" in p.model.columns else None
            )
            is_valid, error_msg = validate_pb(numeric_value, group_name, group_type)
        elif col_name == "EE" and not np.isnan(numeric_value):
            is_valid, error_msg = validate_ee(numeric_value, group_name)

        if not is_valid:
            _notify_legacy(
                f"Invalid value for {col_name}: {error_msg}",
                type="warning",
                duration=5,
            )
            return original

        p.model.loc[row_idx, col_name] = numeric_value
        _notify_legacy(
            f"Updated {col_name} for {group_name}", type="message", duration=2
        )
        return "" if np.isnan(numeric_value) else round(float(numeric_value), 3)

    @diet_matrix_table.set_patch_fn
    def _handle_diet_matrix_edit(*, patch: render.CellPatch) -> render.CellValue:
        """Handle edits to the diet matrix table."""
        _note_cell_edit()
        df, col_name, prey_name = _resolve_patch(diet_matrix_table, patch)
        original = _original_cell(df, patch)
        new_value = patch["value"]

        with reactive.isolate():
            p = params.get()
        if p is None or prey_name is None:
            return original

        if col_name == "Group" or col_name not in p.diet.columns:
            _notify_legacy(
                f"Column '{col_name}' cannot be edited here",
                type="warning",
                duration=3,
            )
            return original

        matches = p.diet.index[p.diet["Group"].astype(str) == prey_name]
        if len(matches) == 0:
            return original
        row_idx = matches[0]

        try:
            numeric_value = float(new_value) if new_value not in (None, "") else 0.0
        except (ValueError, TypeError):
            _notify_legacy(
                f"Invalid numeric value for diet: '{new_value}'",
                type="error",
                duration=4,
            )
            return original

        if numeric_value < 0:
            _notify_legacy(
                f"Diet proportion cannot be negative: {numeric_value:.3f}",
                type="error",
                duration=4,
            )
            return original
        if numeric_value > 1:
            _notify_legacy(
                f"Diet proportion cannot exceed 1.0: {numeric_value:.3f}",
                type="warning",
                duration=4,
            )
            return original

        p.diet.loc[row_idx, col_name] = numeric_value
        _notify_legacy(
            f"Updated diet: {prey_name} → {col_name}", type="message", duration=2
        )
        return round(numeric_value, 3)

    @fisheries_table.set_patch_fn
    def _handle_fisheries_edit(*, patch: render.CellPatch) -> render.CellValue:
        """Persist landings/discards edits into params.model."""
        _note_cell_edit()
        df, col_name, group_name = _resolve_patch(fisheries_table, patch)
        original = _original_cell(df, patch)
        new_value = patch["value"]

        with reactive.isolate():
            p = params.get()
        if p is None or group_name is None or col_name == "Group":
            return original

        # Display columns are "<fleet>_Land" / "<fleet>_Disc"; the params table
        # stores them as "<fleet>" and "<fleet>.disc".
        if col_name.endswith("_Land"):
            target = col_name[: -len("_Land")]
        elif col_name.endswith("_Disc"):
            target = col_name[: -len("_Disc")] + ".disc"
        else:
            return original

        if target not in p.model.columns:
            _notify_legacy(
                f"Column '{target}' is not part of this model",
                type="warning",
                duration=3,
            )
            return original

        matches = p.model.index[p.model["Group"].astype(str) == group_name]
        if len(matches) == 0:
            return original
        row_idx = matches[0]

        try:
            numeric_value = _convert_input_to_numeric(new_value)
        except (ValueError, TypeError):
            _notify_legacy(
                f"Invalid numeric value: '{new_value}'", type="error", duration=4
            )
            return original

        if not np.isnan(numeric_value) and numeric_value < 0:
            _notify_legacy(
                "Landings and discards cannot be negative",
                type="error",
                duration=4,
            )
            return original

        p.model.loc[row_idx, target] = numeric_value
        _notify_legacy(
            f"Updated {col_name} for {group_name}", type="message", duration=2
        )
        return "" if np.isnan(numeric_value) else round(float(numeric_value), 3)

    @reactive.effect
    @reactive.event(input.upload_params)
    def _load_params_from_csv():
        """Build RpathParams from an uploaded model.csv + diet.csv pair."""
        files = input.upload_params()
        if not files:
            return

        model_file = diet_file = None
        for f in files:
            try:
                cols = set(pd.read_csv(f["datapath"], nrows=0).columns)
            except (OSError, ValueError, pd.errors.ParserError) as e:
                logger.debug("Could not read %s: %s", f["name"], e)
                _notify_legacy(
                    f"Could not read {f['name']}: {e!s}", type="error", duration=6
                )
                return
            # The model table carries a Type column; the diet matrix does not.
            if "Type" in cols:
                model_file = f["datapath"]
            else:
                diet_file = f["datapath"]

        if model_file is None or diet_file is None:
            _notify_legacy(
                "Upload both files together: a model CSV (with a Type column) "
                "and a diet composition CSV.",
                type="warning",
                duration=8,
            )
            return

        # Pre-import validation
        try:
            model_df = pd.read_csv(model_file)
            diet_df = pd.read_csv(diet_file)
        except Exception as e:
            logger.debug("Could not read CSV files: %s", e)
            _notify_legacy(
                f"Could not read uploaded files: {e!s}", type="error", duration=6
            )
            return

        # Validate CSV structure and consistency
        is_valid, validation_errors = validate_csv_file_pair(model_df, diet_df)
        if not is_valid:
            for error_msg in validation_errors:
                suggestion = get_import_error_suggestion(error_msg)
                full_msg = error_msg
                if suggestion:
                    full_msg = f"{error_msg}\n\n{suggestion}"
                _notify_legacy(full_msg, type="error", duration=8)
            return

        try:
            new_params = read_rpath_params(model_file, diet_file)
        except Exception as e:
            logger.exception("Reading uploaded parameter CSVs failed")
            _notify_legacy(
                f"Could not build parameters: {e!s}", type="error", duration=8
            )
            return

        params.set(new_params)
        params_status["new_since_balance"] = False
        model_data.set(new_params)
        _notify_legacy(
            f"Loaded {len(new_params.model)} groups from uploaded CSVs",
            type="message",
            duration=5,
        )

    @reactive.effect
    @reactive.event(input.btn_balance)
    def _balance_model():
        """Balance the Ecopath model."""
        p = params.get()
        if p is None:
            _notify_legacy("Create parameters first", type="warning")
            return
        _balance(p, f"ecopath-balance-{input.btn_balance()}")

    if balance_request is not None:
        balance_requests = itertools.count(1)

        @reactive.effect
        @reactive.event(balance_request, ignore_init=True)
        def _balance_on_request():
            """Adopt and balance a model another page opened, in one step."""
            requested = balance_request.get()
            if requested is None:
                return
            params.set(requested)
            # one model change for the other pages, and a new model, not a
            # re-balance of the one they hold
            params_status["new_since_balance"] = True
            _balance(requested, f"ecopath-balance-request-{next(balance_requests)}")

    def _balance(p, run_id: str) -> None:
        """Balance ``p`` and publish the balanced model."""
        params_status["attempt_for"] = p
        balance_task_state.set(new_running_task(run_id, "Validating model inputs"))

        try:
            # Set defaults for missing values
            if "BioAcc" not in p.model.columns:
                p.model["BioAcc"] = DEFAULTS.ba_consumers
            else:
                p.model["BioAcc"] = p.model["BioAcc"].fillna(DEFAULTS.ba_consumers)

            if "Unassim" not in p.model.columns:
                p.model["Unassim"] = DEFAULTS.unassim_consumers
            else:
                p.model["Unassim"] = p.model["Unassim"].fillna(
                    DEFAULTS.unassim_consumers
                )

            if "DetInput" not in p.model.columns:
                p.model["DetInput"] = 0.0
            else:
                p.model["DetInput"] = p.model["DetInput"].fillna(0.0)

            # Consumers (Type < 1) with Unassim 0 get the default; producers
            # (Type == 1) legitimately have Unassim 0 and are left alone.
            living_mask = p.model["Type"] < 1
            p.model.loc[living_mask & (p.model["Unassim"] == 0), "Unassim"] = (
                DEFAULTS.unassim_consumers
            )

            _fill_default_detritus_fate(p.model)

            balance_task_state.set(
                update_task_progress(
                    balance_task_state.get(),
                    message="Running pre-balance validation",
                    progress=40.0,
                )
            )

            # Validate model parameters before balancing
            is_valid, validation_errors = validate_model_parameters(
                p.model,
                check_groups=True,
                check_biomass=True,
                check_pb=True,
                check_ee=False,  # EE is calculated, not input
            )

            if not is_valid:
                # Show first error in notification
                error_summary = (
                    validation_errors[0]
                    if len(validation_errors) == 1
                    else f"{len(validation_errors)} validation errors found. First error:\n{validation_errors[0]}"
                )
                _notify_legacy(error_summary, type="error", duration=10)
                balance_task_state.set(
                    finish_task(
                        balance_task_state.get(),
                        success=False,
                        message="Input validation failed",
                        error=error_summary,
                    )
                )
                return

            balance_task_state.set(
                update_task_progress(
                    balance_task_state.get(),
                    message="Solving Ecopath mass balance",
                    progress=80.0,
                )
            )

            # Balance the model
            model = rpath(p, eco_name=input.eco_name())
            balanced_model.set(model)
            # Before the model is published: a page that reacts to it must
            # already find the stanza tables it was solved with.
            if balanced_from is not None:
                balanced_from.set(record_balance(model, p))
            if rebalance_mark is not None and not params_status["new_since_balance"]:
                rebalance_mark.set(True)
            model_data.set(model)
            params_status["new_since_balance"] = False

            _notify_legacy("Model balanced successfully!", type="message")
            balance_task_state.set(
                finish_task(
                    balance_task_state.get(),
                    success=True,
                    message=f"Model '{model.eco_name or 'Ecopath'}' balanced successfully!",
                )
            )

        except Exception as e:
            logger.exception("Model balancing failed")
            err = f"Error balancing model: {str(e)}"
            _notify_legacy(err, type="error")
            balance_task_state.set(
                finish_task(
                    balance_task_state.get(),
                    success=False,
                    message="Model balancing failed",
                    error=err,
                )
            )

    @render.ui
    def balance_button_ui():
        """Render balance button with state based on validation errors."""
        issues = collect_ecopath_validation_issues(params.get())
        has_critical_errors = any(
            i.severity is ValidationSeverity.ERROR for i in issues
        )

        disabled = has_critical_errors
        tooltip = (
            "Fix validation errors before balancing"
            if has_critical_errors
            else "Balance the Ecopath model"
        )

        return ui.div(
            ui.input_action_button(
                "btn_balance",
                "Balance Model",
                class_="btn-success w-100",
                disabled=disabled,
                title=tooltip,
            ),
            ui.tags.small(
                "(" + tooltip + ")",
                class_="text-muted d-block mt-1",
            )
            if has_critical_errors
            else ui.div(),
        )

    @render.ui
    def balance_validation_summary():
        """Show validation summary panel with inline errors and quick fixes."""
        issues = collect_ecopath_validation_issues(params.get())

        if not issues or (
            len(issues) == 1 and issues[0].severity is ValidationSeverity.INFO
        ):
            return ui.div()

        summary = summarize_ecopath_validation_issues(issues)
        has_error = any(i.severity is ValidationSeverity.ERROR for i in issues)
        has_warning = any(i.severity is ValidationSeverity.WARNING for i in issues)

        if has_error:
            alert_class = "alert alert-danger"
            icon = "bi bi-exclamation-triangle me-2"
            title = "Validation Errors - Balance blocked"
        elif has_warning:
            alert_class = "alert alert-warning"
            icon = "bi bi-exclamation-circle me-2"
            title = "Validation Warnings"
        else:
            alert_class = "alert alert-info"
            icon = "bi bi-info-circle me-2"
            title = "Validation Info"

        details = []
        for issue in issues:
            if issue.severity is not ValidationSeverity.INFO:
                from .validation import get_quick_fix_for_issue

                quick_fix = get_quick_fix_for_issue(issue.message)

                detail_item = ui.tags.li(f"[{issue.section}] {issue.message}")
                if quick_fix:
                    detail_item = ui.div(
                        detail_item,
                        ui.tags.small(
                            quick_fix,
                            class_="d-block text-muted mt-1",
                        ),
                    )
                details.append(detail_item)

        return ui.div(
            ui.tags.i(class_=icon),
            ui.tags.strong(f"{title}: "),
            summary,
            ui.tags.ul(*details) if details else ui.div(),
            class_=alert_class,
        )

    @render.ui
    def balance_status():
        """Show balance status."""
        alert_class, icon_class, message = balance_status_alert(
            balanced_model.get(), balance_task_state.get()
        )
        return ui.div(ui.tags.i(class_=icon_class), message, class_=alert_class)

    @render.ui
    def model_results_table():
        """Display balanced model results with great_tables formatting."""
        model = balanced_model.get()
        if model is None:
            return format_dataframe(
                pd.DataFrame({"Message": ["Balance the model to see results"]}),
                title="Model Results",
            )

        # Get the summary DataFrame
        df = model.summary()

        # Format with great_tables
        return with_cell_tips(
            format_results_summary(df, title="Balanced Model Results"), df
        )

    @render.ui
    def diagnostics_output():
        """Display model diagnostics."""
        model = balanced_model.get()
        if model is None:
            return ui.p("Balance the model to see diagnostics.", class_="text-muted")

        # Calculate diagnostics - convert numpy values to Python types
        total_biomass = living_biomass_sum(model.Biomass, model.type)
        total_production = living_production_sum(model.Biomass, model.PB, model.type)

        return ui.div(
            ui.layout_columns(
                ui.value_box(
                    "Total Groups",
                    str(model.NUM_GROUPS),
                    showcase=ui.tags.i(class_="bi bi-diagram-3"),
                ),
                ui.value_box(
                    "Living Groups",
                    str(model.NUM_LIVING),
                    showcase=ui.tags.i(class_="bi bi-heart"),
                ),
                ui.value_box(
                    "Living biomass",
                    f"{total_biomass:.2f}",
                    showcase=ui.tags.i(class_="bi bi-box"),
                ),
                ui.value_box(
                    "Total Production",
                    f"{total_production:.2f}",
                    showcase=ui.tags.i(class_="bi bi-arrow-up-circle"),
                ),
                col_widths=[3, 3, 3, 3],
            ),
        )

    @render_widget
    @page_themed(input)
    def trophic_level_plot():
        """Interactive trophic levels, coloured by role (Plotly)."""
        model = balanced_model.get()
        if model is None:
            return build_tl_bar_figure([], [], title="Trophic Levels by Group")
        groups, rows = living_and_dead_groups(model)
        return build_tl_bar_figure(
            groups,
            np.asarray(model.TL, dtype=float)[rows],
            title="Trophic Levels by Group",
            top_predator_tl=THRESHOLDS.type_threshold_consumer_toppred,
        )

    @render_widget
    @page_themed(input)
    def ee_plot():
        """Interactive ecotrophic efficiency (Plotly)."""
        model = balanced_model.get()
        if model is None:
            return build_ee_figure([], np.array([]))
        groups, rows = living_and_dead_groups(model)
        return build_ee_figure(groups, np.asarray(model.EE, dtype=float)[rows])

    @render.download_button(filename="pypath_params.csv")
    def download_params():
        """Download parameters as CSV."""
        p = params.get()
        if p is not None:
            yield p.model.to_csv(index=False)
        else:
            yield ""
