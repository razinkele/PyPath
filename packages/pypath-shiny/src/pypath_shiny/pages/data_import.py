"""Data Import page module - EcoBase and EwE database import."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)
from pypath.io.biodata import (  # noqa: E402
    batch_get_species_info,
    biodata_to_rpath,
)

# pypath imports (path setup handled by app/__init__.py)
from pypath.io.ewemdb import (  # noqa: E402
    EwEDatabaseError,
    check_ewemdb_support,
    get_ewemdb_metadata,
)
from shiny import Inputs, Outputs, Session, reactive, render, ui  # noqa: E402

from pypath_shiny.components import empty_state  # noqa: E402
from pypath_shiny.config import PARAM_RANGES, UI  # noqa: E402

# Configuration imports
from pypath_shiny.services.biodata_biomass import (  # noqa: E402
    biomass_fields,
    collect_biomass,
    missing_biomass_note,
)
from pypath_shiny.services.cell_tables import (  # noqa: E402
    remarks_by_row,
    with_cell_tips,
)
from pypath_shiny.services.gt_formatters import format_dataframe  # noqa: E402
from pypath_shiny.services.import_jobs import (  # noqa: E402
    PreviewOrder,
    count_diet_entries,
    download_ecobase_model,
    ewe_import_note,
    fetch_ecobase_models,
    import_ewe_database,
    land_species_fetch,
)
from pypath_shiny.services.io_tasks import blocking_task, task_outcome  # noqa: E402
from pypath_shiny.services.notifications import (  # noqa: E402
    notify_error,
    notify_info,
    notify_success,
    notify_warning,
)
from pypath_shiny.services.tasks import (  # noqa: E402
    TaskState,
    TaskStatus,
    finish_task,
    new_running_task,
)

# Import shared utilities
from .utils import (  # noqa: E402
    format_dataframe_for_display,
    living_biomass_sum,
)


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


def _biodata_task_alert(
    task_state: TaskState, success_message: str | None = None
) -> tuple[str, str, str]:
    """Map biodata task state to alert style, icon and message."""
    if task_state.status is TaskStatus.RUNNING:
        # A lookup is one call that reports no progress: no figure then.
        done = f" ({task_state.progress:.0f}%)" if task_state.progress > 0 else "..."
        return (
            "alert alert-info small",
            "bi bi-arrow-repeat me-2",
            f"{task_state.message}{done}",
        )
    if task_state.status is TaskStatus.ERROR:
        msg = task_state.error or task_state.message or "Biodata operation failed."
        return ("alert alert-danger small", "bi bi-exclamation-triangle-fill me-2", msg)
    if task_state.status is TaskStatus.SUCCESS:
        return (
            "alert alert-success small",
            "bi bi-check-circle-fill text-success me-2",
            success_message or task_state.message or "Biodata operation completed.",
        )
    return ("", "", "")


def import_ui():
    """Data import page UI."""
    # The sidebar must be a direct child of layout_sidebar: inside a plain
    # div bslib never initialises it and the import panel stays hidden.
    return ui.layout_sidebar(
        # Sidebar with import options (tabs)
        ui.sidebar(
            ui.navset_pill(
                # EcoBase tab
                ui.nav_panel(
                    "EcoBase",
                    ui.div(
                        ui.p(
                            "Download models from ",
                            ui.tags.a(
                                "EcoBase",
                                href="http://ecobase.ecopath.org/",
                                target="_blank",
                            ),
                            class_="small text-muted",
                        ),
                        # Search section
                        ui.input_text(
                            "ecobase_search",
                            "Search",
                            placeholder="e.g., Baltic, coral",
                        ),
                        ui.input_select(
                            "ecobase_ecosystem",
                            "Ecosystem Type",
                            choices={
                                "": "All Types",
                                "marine": "Marine",
                                "freshwater": "Freshwater",
                                "estuarine": "Estuarine",
                            },
                        ),
                        ui.div(
                            ui.input_action_button(
                                "btn_search_ecobase",
                                ui.tags.span(
                                    ui.tags.i(class_="bi bi-search me-1"), "Search"
                                ),
                                class_="btn-primary btn-sm",
                            ),
                            ui.input_action_button(
                                "btn_list_all",
                                "All Models",
                                class_="btn-outline-secondary btn-sm ms-1",
                            ),
                            class_="mb-3",
                        ),
                        ui.tags.hr(),
                        # Results table
                        ui.h6("Available Models"),
                        ui.p(
                            "Click a row to select, then download.",
                            class_="small text-muted",
                        ),
                        ui.output_data_frame("ecobase_models_table"),
                        ui.tags.hr(),
                        # Selected model info and download
                        ui.output_ui("ecobase_selected_info"),
                        ui.tags.hr(),
                        # Use imported model button
                        ui.output_ui("use_model_button_ecobase"),
                        class_="mt-2",
                    ),
                ),
                # EwE File tab
                ui.nav_panel(
                    "EwE File",
                    ui.div(
                        ui.p(
                            "Import from EwE 6.x database files (.ewemdb, .eweaccdb, .mdb, .accdb) "
                            "or a SQLite copy of one (.sqlite)",
                            class_="small text-muted",
                        ),
                        # Check driver support
                        ui.output_ui("ewemdb_support_status"),
                        ui.tags.hr(),
                        # File upload
                        ui.input_file(
                            "ewemdb_upload",
                            "Select file",
                            accept=[
                                ".ewemdb",
                                ".eweaccdb",
                                ".mdb",
                                ".accdb",
                                ".ewe",
                                ".sqlite",
                            ],
                            multiple=False,
                        ),
                        ui.input_numeric(
                            "ewemdb_scenario", "Scenario Number", value=1, min=1
                        ),
                        ui.input_action_button(
                            "btn_import_ewemdb",
                            ui.tags.span(
                                ui.tags.i(class_="bi bi-upload me-1"), "Import Model"
                            ),
                            class_="btn-success mt-2",
                        ),
                        ui.tags.hr(),
                        # Metadata preview
                        ui.h6("File Information"),
                        ui.output_ui("ewemdb_metadata_ui"),
                        ui.tags.hr(),
                        # Use imported model button
                        ui.output_ui("use_model_button_ewe"),
                        class_="mt-2",
                    ),
                ),
                # Biodiversity Data tab
                ui.nav_panel(
                    "Biodiversity",
                    ui.div(
                        ui.p(
                            "Build models from global biodiversity databases: ",
                            ui.tags.a(
                                "WoRMS",
                                href="https://www.marinespecies.org/",
                                target="_blank",
                            ),
                            ", ",
                            ui.tags.a(
                                "OBIS", href="https://obis.org/", target="_blank"
                            ),
                            ", ",
                            ui.tags.a(
                                "FishBase",
                                href="https://www.fishbase.org/",
                                target="_blank",
                            ),
                            ", ",
                            ui.tags.a(
                                "SeaLifeBase",
                                href="https://www.sealifebase.org/",
                                target="_blank",
                            ),
                            class_="small text-muted",
                        ),
                        # Example data button
                        ui.input_action_button(
                            "btn_load_example_species",
                            ui.tags.span(
                                ui.tags.i(class_="bi bi-file-earmark-text me-1"),
                                "Load Example",
                            ),
                            class_="btn-outline-secondary btn-sm mb-2",
                        ),
                        # Species list input
                        ui.input_text_area(
                            "biodata_species_list",
                            "Species List (one per line, common names)",
                            placeholder="Atlantic cod\nAtlantic herring\nEuropean sprat\nZooplankton\nPhytoplankton",
                            rows=UI.textarea_rows_default,
                            resize="vertical",
                        ),
                        # Model area
                        ui.input_numeric(
                            "biodata_area",
                            "Model Area (km²)",
                            value=1000,
                            min=1,
                            step=100,
                        ),
                        # Options
                        ui.input_checkbox(
                            "biodata_include_occurrences",
                            "Include OBIS occurrence data",
                            value=True,
                        ),
                        ui.input_checkbox(
                            "biodata_include_traits",
                            "Include FishBase / SeaLifeBase trait data",
                            value=True,
                        ),
                        ui.tags.hr(),
                        # Fetch data button
                        ui.input_action_button(
                            "btn_fetch_biodata",
                            ui.tags.span(
                                ui.tags.i(class_="bi bi-cloud-download me-1"),
                                "Fetch Species Data",
                            ),
                            class_="btn-primary w-100 mb-2",
                        ),
                        # Progress and status
                        ui.output_ui("biodata_fetch_status"),
                        ui.output_ui("btn_cancel_biodata_ui"),
                        ui.tags.hr(),
                        # Results preview
                        ui.h6("Fetched Species Data"),
                        ui.output_ui(
                            "biodata_results_table",
                            style="max-height: 300px; overflow: auto;",
                        ),
                        ui.tags.hr(),
                        # Biomass estimates section
                        ui.output_ui("biodata_biomass_section"),
                        ui.tags.hr(),
                        # Create model button
                        ui.output_ui("biodata_create_button"),
                        # Use imported model button
                        ui.output_ui("use_model_button_biodata"),
                        class_="mt-2",
                    ),
                ),
                id="import_tabs",
            ),
            role="complementary",
            aria_label="Data import settings",
            width=400,
            title="Import Source",
        ),
        # Main content - Preview pane
        ui.h3("Model Preview", class_="mb-3"),
        ui.output_ui("import_preview_status"),
        ui.navset_card_tab(
            ui.nav_panel(
                "Groups",
                ui.output_ui(
                    "imported_groups_table", style="max-height: 500px; overflow: auto;"
                ),
            ),
            ui.nav_panel(
                "Diet Matrix",
                ui.output_ui(
                    "imported_diet_table", style="max-height: 500px; overflow: auto;"
                ),
            ),
            ui.nav_panel(
                "Multi-Stanza",
                ui.output_ui("imported_stanza_status"),
                ui.h6("Stanza Groups", class_="mt-3"),
                ui.output_ui(
                    "imported_stanza_groups_table",
                    style="max-height: 500px; overflow: auto;",
                ),
                ui.h6("Life Stages", class_="mt-3"),
                ui.output_ui(
                    "imported_stanza_indiv_table",
                    style="max-height: 500px; overflow: auto;",
                ),
            ),
            ui.nav_panel(
                "Summary",
                ui.output_ui("imported_summary"),
            ),
        ),
        fillable=True,
    )


def import_server(
    input: Inputs,
    output: Outputs,
    session: Session,
    model_data: reactive.Value,
    ewe_source: reactive.Value = None,
):
    """Data import page server logic.

    ``ewe_source``, when given, receives the record of the EwE database last
    imported into the preview (path, groups, Ecosim scenarios, time-series
    datasets and Ecospace scenarios), for the Ecosim and Ecospace pages. An
    import that is not shown, because it ended after a later request filled
    the preview, leaves the record as it was: it is set with its model or
    not at all.
    """

    # Reactive values
    ecobase_models = reactive.Value(None)
    imported_params = reactive.Value(None)
    selected_model_id = reactive.Value(None)
    # The preview has three sources, two of them on worker threads that end
    # in either order. Each request is numbered as it starts, and one that
    # ends after a later one filled the preview is not shown.
    preview_order = PreviewOrder()
    preview_tickets = {"ecobase": 0, "ewe": 0}

    # === EcoBase Functions ===

    # The downloads and reads below wait for a server or a disk. Each runs on
    # a worker thread (services.io_tasks), so the other sessions are served
    # meanwhile; its ``_land_...`` effect puts the result on the page.
    ecobase_list_task = blocking_task(fetch_ecobase_models)
    ecobase_list_found = {"what": "public"}

    def _start_ecobase_list(found: str, note: str, **filters) -> None:
        """Fetch the model list on a worker thread, filtered or not."""
        if ecobase_list_task.status() == "running":
            _notify_legacy(
                "EcoBase is still answering the last request.", type="warning"
            )
            return
        ecobase_list_found["what"] = found
        _notify_legacy(note, duration=3)
        ecobase_list_task.invoke(**filters)

    @reactive.effect
    @reactive.event(input.btn_list_all)
    def _list_all_models():
        """List all models from EcoBase."""
        _start_ecobase_list("public", "Fetching models from EcoBase...")

    @reactive.effect
    @reactive.event(input.btn_search_ecobase)
    def _search_models():
        """Search EcoBase models."""
        search_term = input.ecobase_search()
        ecosystem = input.ecobase_ecosystem()

        if not search_term and not ecosystem:
            _notify_legacy(
                "Enter a search term or select ecosystem type", type="warning"
            )
            return

        _start_ecobase_list(
            "matching",
            "Searching EcoBase...",
            search_term=search_term or "",
            ecosystem=ecosystem or "",
        )

    @reactive.effect
    def _land_ecobase_list():
        """Show the list a worker thread fetched."""
        outcome = task_outcome(ecobase_list_task)
        if outcome is None:
            return
        with reactive.isolate():
            kind, value = outcome
            if kind == "error":
                _notify_legacy(f"Error: {value}", type="error")
                return
            ecobase_models.set(value)
            selected_model_id.set(None)
            _notify_legacy(
                f"Found {len(value)} {ecobase_list_found['what']} models",
                type="message",
            )

    @render.data_frame
    def ecobase_models_table():
        """Render EcoBase models as data frame."""
        models = ecobase_models.get()
        if models is None or len(models) == 0:
            return render.DataGrid(
                pd.DataFrame(
                    {"Message": ["Click 'All Models' or search to load models"]}
                )
            )

        display_cols = [
            "model_number",
            "model_name",
            "country",
            "ecosystem_type",
            "num_groups",
        ]
        display_cols = [c for c in display_cols if c in models.columns]
        return render.DataGrid(
            models[display_cols].head(100),
            selection_mode="row",
            height=UI.datagrid_height_default_px,
        )

    @reactive.effect
    @reactive.event(input.ecobase_models_table_selected_rows, ignore_none=False)
    def _update_selected_model():
        """Update the selected model when the table selection changes.

        Keyed on the selection input so a freshly loaded model list does not
        re-apply a stale row index, and clearing the selection clears the id.
        """
        models = ecobase_models.get()
        selected_rows = input.ecobase_models_table_selected_rows()

        if models is not None and selected_rows and len(selected_rows) > 0:
            row_idx = selected_rows[0]
            if row_idx < len(models):
                model_id = models.iloc[row_idx]["model_number"]
                selected_model_id.set(int(model_id))
                return
        selected_model_id.set(None)

    @render.ui
    def ecobase_selected_info():
        """Show selected model info and download button."""
        model_id = selected_model_id.get()
        models = ecobase_models.get()

        if model_id is None or models is None:
            return ui.p(
                "Select a model from the table above", class_="text-muted small"
            )

        # Find model info
        model_row = models[models["model_number"] == model_id]
        if len(model_row) == 0:
            return ui.p(
                "Select a model from the table above", class_="text-muted small"
            )

        model_name = model_row.iloc[0].get("model_name", f"Model {model_id}")

        return ui.div(
            ui.div(
                ui.tags.strong("Selected: "),
                f"{model_name} (ID: {model_id})",
                class_="mb-2",
            ),
            ui.input_action_button(
                "btn_download_ecobase",
                ui.tags.span(
                    ui.tags.i(class_="bi bi-cloud-download me-1"),
                    "Download Selected Model",
                ),
                class_="btn-success w-100",
            ),
            class_="p-2 bg-light rounded",
        )

    ecobase_download_task = blocking_task(download_ecobase_model)

    @reactive.effect
    @reactive.event(input.btn_download_ecobase)
    def _download_ecobase():
        """Download and import model from EcoBase."""
        model_id = selected_model_id.get()
        if not model_id:
            _notify_legacy("Select a model first", type="warning")
            return
        if ecobase_download_task.status() == "running":
            _notify_legacy("A model is already being downloaded.", type="warning")
            return

        _notify_legacy(f"Downloading model {model_id}...", duration=5)
        preview_tickets["ecobase"] = preview_order.start()
        ecobase_download_task.invoke(model_id)

    @reactive.effect
    def _land_ecobase_download():
        """Take the model a worker thread downloaded."""
        outcome = task_outcome(ecobase_download_task)
        if outcome is None:
            return
        with reactive.isolate():
            kind, value = outcome
            if kind == "error":
                _notify_legacy(f"Download error: {value}", type="error")
                return
            if not preview_order.may_show(preview_tickets["ecobase"]):
                _notify_legacy(
                    "The download ended after a model asked for later, which "
                    "stays in the preview. Download it again to see it.",
                    type="warning",
                )
                return
            imported_params.set(value)
            _notify_legacy(
                f"Downloaded model: {len(value.model)} groups, "
                f"{count_diet_entries(value)} diet entries",
                type="message",
            )

    # === EwE Database Functions ===

    @render.ui
    def ewemdb_support_status():
        """Check and display ewemdb driver support."""
        support = check_ewemdb_support()

        if support["any_available"]:
            drivers = []
            if support["pyodbc"]:
                drivers.append("pyodbc")
            if support["pypyodbc"]:
                drivers.append("pypyodbc")
            if support["mdb_tools"]:
                drivers.append("mdb-tools")

            return ui.div(
                ui.tags.i(class_="bi bi-check-circle-fill text-success me-2"),
                f"Database drivers available: {', '.join(drivers)}",
                class_="alert alert-success",
            )
        else:
            return ui.div(
                ui.tags.i(class_="bi bi-exclamation-triangle-fill text-warning me-2"),
                "No database drivers found. Install pyodbc or mdb-tools to read .ewemdb "
                "files; SQLite copies (.sqlite) need neither.",
                class_="alert alert-warning",
            )

    ewe_import_task = blocking_task(import_ewe_database)

    @reactive.effect
    @reactive.event(input.btn_import_ewemdb)
    def _import_ewemdb():
        """Import EwE database file."""
        file_info = input.ewemdb_upload()
        if not file_info:
            _notify_legacy("Select a file first", type="warning")
            return
        if ewe_import_task.status() == "running":
            _notify_legacy("A database is already being imported.", type="warning")
            return

        _notify_legacy("Importing EwE database...", duration=5)
        preview_tickets["ewe"] = preview_order.start()
        ewe_import_task.invoke(
            file_info[0]["datapath"],
            file_info[0]["name"],
            input.ewemdb_scenario() or 1,
            ewe_source is not None,
        )

    @reactive.effect
    def _land_ewe_import():
        """Take the model, and the database's record, a worker thread read."""
        outcome = task_outcome(ewe_import_task)
        if outcome is None:
            return
        with reactive.isolate():
            kind, value = outcome
            if kind == "error":
                what = (
                    "Database error"
                    if isinstance(value, EwEDatabaseError)
                    else "Import error"
                )
                _notify_legacy(f"{what}: {value}", type="error")
                return
            params, record = value
            if not preview_order.may_show(preview_tickets["ewe"]):
                # An import that is not shown publishes nothing: the record
                # is set with its model or not at all, and set alone it would
                # describe a model that was never shown. The Ecosim and
                # Ecospace pages keep what an earlier import, or an example,
                # recorded. To have both, the visitor imports again, as the
                # notice says.
                _notify_legacy(
                    "The import ended after a model asked for later, which "
                    "stays in the preview. Import the database again to see it.",
                    type="warning",
                )
                return
            imported_params.set(params)
            if ewe_source is not None:
                ewe_source.set(record)
            _notify_legacy(ewe_import_note(params), type="message")

    @render.ui
    def ewemdb_metadata_ui():
        """Show EwE file metadata."""
        file_info = input.ewemdb_upload()
        if not file_info:
            return ui.p("Upload a file to see metadata.", class_="text-muted")

        try:
            filepath = file_info[0]["datapath"]
            metadata = get_ewemdb_metadata(filepath)

            # Build ecosim/ecospace indicators
            ecosim_badge = ""
            if metadata.get("has_ecosim"):
                n_scen = metadata.get("num_scenarios", 0)
                ecosim_badge = ui.tags.span(
                    f"Ecosim ({n_scen} scenarios)", class_="badge bg-success me-1"
                )

            ecospace_badge = ""
            if metadata.get("has_ecospace"):
                ecospace_badge = ui.tags.span("Ecospace", class_="badge bg-info")

            return ui.div(
                ui.tags.table(
                    ui.tags.tr(
                        ui.tags.td("Name:"), ui.tags.td(metadata.get("name", "N/A"))
                    ),
                    ui.tags.tr(
                        ui.tags.td("Author:"), ui.tags.td(metadata.get("author", "N/A"))
                    ),
                    ui.tags.tr(
                        ui.tags.td("Groups:"),
                        ui.tags.td(str(metadata.get("num_groups", "N/A"))),
                    ),
                    ui.tags.tr(
                        ui.tags.td("Fleets:"),
                        ui.tags.td(str(metadata.get("num_fleets", "N/A"))),
                    ),
                    ui.tags.tr(
                        ui.tags.td("Contains:"),
                        ui.tags.td(
                            ecosim_badge,
                            ecospace_badge if ecospace_badge else "Ecopath only",
                        ),
                    ),
                    class_="table table-sm",
                )
            )
        except Exception as e:
            return ui.p(f"Could not read metadata: {str(e)}", class_="text-warning")

    # === Imported Model Preview ===

    @render.ui
    def import_preview_status():
        """Show import status."""
        params = imported_params.get()
        if params is None:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "No model imported yet. Use EcoBase or upload an EwE database file above.",
                class_="alert alert-info",
            )

        n_groups = len(params.model)
        n_living = len(params.model[params.model["Type"] <= 1])
        n_detritus = len(params.model[params.model["Type"] == 2])
        n_fleets = len(params.model[params.model["Type"] == 3])

        # Check for stanza data
        stanza_info = ""
        if (
            hasattr(params, "stanzas")
            and params.stanzas is not None
            and params.stanzas.n_stanza_groups > 0
        ):
            n_stanza = params.stanzas.n_stanza_groups
            n_stages = (
                len(params.stanzas.stindiv) if params.stanzas.stindiv is not None else 0
            )
            stanza_info = (
                f", {n_stanza} multi-stanza group(s) with {n_stages} life stages"
            )

        return ui.div(
            ui.tags.i(class_="bi bi-check-circle-fill text-success me-2"),
            f"Model loaded: {n_groups} groups ({n_living} living, {n_detritus} detritus, {n_fleets} fleets){stanza_info}",
            class_="alert alert-success",
        )

    @render.ui
    def imported_groups_table():
        """Show imported groups."""
        params = imported_params.get()
        if params is None:
            return empty_state("Import a model to see its groups.")

        # Select key columns
        cols = ["Group", "Type", "Biomass", "PB", "QB", "EE", "ProdCons"]
        cols = [c for c in cols if c in params.model.columns]

        df = params.model[cols].copy()

        # Get remarks if available
        remarks_df = (
            params.remarks
            if hasattr(params, "remarks") and params.remarks is not None
            else None
        )

        # Format for display: handle 9999 values and round to 3 decimals
        formatted_df, no_data_mask, remarks_mask, _ = format_dataframe_for_display(
            df, decimal_places=3, remarks_df=remarks_df
        )

        return with_cell_tips(
            format_dataframe(formatted_df, title="Imported Groups"),
            df,  # the unrounded values, and the model's remarks
            remarks=remarks_by_row(df, remarks_df),
        )

    @render.ui
    def imported_diet_table():
        """Show imported diet matrix."""
        params = imported_params.get()
        if params is None:
            return empty_state("Import a model to see its diet matrix.")

        # Format for display: handle 9999 values and round to 3 decimals
        formatted_df, no_data_mask, remarks_mask, _ = format_dataframe_for_display(
            params.diet.copy(), decimal_places=3
        )

        return with_cell_tips(
            format_dataframe(formatted_df, title="Diet Matrix"), params.diet
        )

    @render.ui
    def imported_stanza_status():
        """Show multi-stanza status in import preview."""
        params = imported_params.get()
        if params is None:
            return ui.p("No model imported.", class_="text-muted")

        has_stanzas = (
            hasattr(params, "stanzas")
            and params.stanzas is not None
            and params.stanzas.n_stanza_groups > 0
        )

        if not has_stanzas:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "This model has no multi-stanza groups defined.",
                class_="alert alert-info",
            )

        n_groups = params.stanzas.n_stanza_groups
        n_stages = (
            len(params.stanzas.stindiv) if params.stanzas.stindiv is not None else 0
        )

        return ui.div(
            ui.tags.i(class_="bi bi-check-circle-fill text-success me-2"),
            f"Found {n_groups} multi-stanza group(s) with {n_stages} total life stages.",
            class_="alert alert-success",
        )

    @render.ui
    def imported_stanza_groups_table():
        """Show imported stanza groups."""
        params = imported_params.get()
        if params is None:
            return empty_state("Import a model to see its stanza groups.")

        has_stanzas = (
            hasattr(params, "stanzas")
            and params.stanzas is not None
            and params.stanzas.stgroups is not None
            and len(params.stanzas.stgroups) > 0
        )

        if not has_stanzas:
            return format_dataframe(
                pd.DataFrame({"Message": ["No multi-stanza groups"]}),
                title="Stanza Groups",
            )

        df = params.stanzas.stgroups.copy()
        formatted_df, no_data_mask, _, _ = format_dataframe_for_display(
            df, decimal_places=3
        )

        return with_cell_tips(format_dataframe(formatted_df, title="Stanza Groups"), df)

    @render.ui
    def imported_stanza_indiv_table():
        """Show imported stanza life stages."""
        params = imported_params.get()
        if params is None:
            return empty_state("Import a model to see its stanza life stages.")

        has_stanzas = (
            hasattr(params, "stanzas")
            and params.stanzas is not None
            and params.stanzas.stindiv is not None
            and len(params.stanzas.stindiv) > 0
        )

        if not has_stanzas:
            return format_dataframe(
                pd.DataFrame({"Message": ["No multi-stanza life stages"]}),
                title="Stanza Life Stages",
            )

        df = params.stanzas.stindiv.copy()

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

        formatted_df, no_data_mask, _, _ = format_dataframe_for_display(
            df, decimal_places=3
        )

        return with_cell_tips(
            format_dataframe(formatted_df, title="Stanza Life Stages"), df
        )

    @render.ui
    def imported_summary():
        """Show model summary statistics."""
        params = imported_params.get()
        if params is None:
            return ui.p("No model loaded.", class_="text-muted")

        model = params.model

        # Calculate summary stats
        biomass_sum = (
            living_biomass_sum(model["Biomass"], model["Type"])
            if {"Biomass", "Type"} <= set(model.columns)
            else 0
        )

        living = model[model["Type"] <= 1]
        if len(living) > 0 and "Biomass" in living.columns and "PB" in living.columns:
            production = (living["Biomass"] * living["PB"]).sum()
        else:
            production = 0

        # Count stanzas
        n_stanza = 0
        if hasattr(params, "stanzas") and params.stanzas is not None:
            n_stanza = params.stanzas.n_stanza_groups

        return ui.div(
            ui.h5("Model Summary"),
            ui.layout_columns(
                ui.value_box(
                    "Living biomass",
                    f"{biomass_sum:.2f} t/km²",
                    showcase=ui.tags.i(class_="bi bi-box"),
                ),
                ui.value_box(
                    "Total Production",
                    f"{production:.2f} t/km²/yr",
                    showcase=ui.tags.i(class_="bi bi-graph-up-arrow"),
                ),
                ui.value_box(
                    "Living Groups",
                    str(len(living)),
                    showcase=ui.tags.i(class_="bi bi-circle-fill"),
                ),
                col_widths=[
                    UI.col_width_narrow,
                    UI.col_width_narrow,
                    UI.col_width_narrow,
                ],
            ),
            ui.layout_columns(
                ui.value_box(
                    "Detritus Groups",
                    str(len(model[model["Type"] == 2])),
                    showcase=ui.tags.i(class_="bi bi-recycle"),
                    theme="bg-secondary",
                ),
                ui.value_box(
                    "Fleets",
                    str(len(model[model["Type"] == 3])),
                    showcase=ui.tags.i(class_="bi bi-tsunami"),
                    theme="bg-secondary",
                ),
                ui.value_box(
                    "Multi-Stanza Groups",
                    str(n_stanza),
                    showcase=ui.tags.i(class_="bi bi-diagram-3"),
                    theme="bg-secondary",
                ),
                col_widths=[
                    UI.col_width_narrow,
                    UI.col_width_narrow,
                    UI.col_width_narrow,
                ],
            ),
        )

    @render.ui
    def use_model_button_ecobase():
        """Show 'Use Model' button in EcoBase tab when model is loaded."""
        params = imported_params.get()
        if params is None:
            return ui.div()  # Return empty div instead of None

        return ui.input_action_button(
            "btn_use_imported",
            ui.tags.span(
                ui.tags.i(class_="bi bi-arrow-right-circle me-1"),
                "Use This Model in Ecopath",
            ),
            class_="btn-primary w-100",
        )

    @render.ui
    def use_model_button_ewe():
        """Show 'Use Model' button in EwE tab when model is loaded."""
        params = imported_params.get()
        if params is None:
            return ui.div()  # Return empty div instead of None

        return ui.input_action_button(
            "btn_use_imported_ewe",
            ui.tags.span(
                ui.tags.i(class_="bi bi-arrow-right-circle me-1"),
                "Use This Model in Ecopath",
            ),
            class_="btn-primary w-100",
        )

    @reactive.effect
    @reactive.event(input.btn_use_imported)
    def _use_imported_ecobase():
        """Transfer EcoBase imported model to main model data."""
        params = imported_params.get()
        if params is None:
            _notify_legacy("No model to use", type="warning")
            return

        model_data.set(params)
        _notify_legacy(
            "Model transferred! Go to 'Ecopath Model' tab to edit and balance.",
            type="message",
        )

    @reactive.effect
    @reactive.event(input.btn_use_imported_ewe)
    def _use_imported_ewe():
        """Transfer EwE imported model to main model data."""
        params = imported_params.get()
        if params is None:
            _notify_legacy("No model to use", type="warning")
            return

        model_data.set(params)
        _notify_legacy(
            "Model transferred! Go to 'Ecopath Model' tab to edit and balance.",
            type="message",
        )

    # === Biodiversity Database Functions ===

    # Reactive values for biodiversity data
    biodata_df = reactive.Value(None)
    biodata_model = reactive.Value(None)
    biodata_task_state = reactive.Value(TaskState(run_id="biodata-idle"))

    @reactive.effect
    @reactive.event(input.btn_load_example_species)
    def _load_example_species():
        """Load example species list."""
        example_species = """Atlantic cod
Atlantic herring
European sprat
Zooplankton
Phytoplankton"""
        ui.update_text_area("biodata_species_list", value=example_species)
        _notify_legacy("Example species loaded", type="message", duration=2)

    biodata_task = blocking_task(batch_get_species_info)
    biodata_launch = {"n_requested": 0}

    @reactive.effect
    @reactive.event(input.btn_fetch_biodata)
    def _fetch_biodata():
        """Fetch species data from biodiversity databases."""
        species_text = input.biodata_species_list()
        if not species_text or not species_text.strip():
            _notify_legacy("Please enter species names", type="warning")
            return

        # Parse species list
        species_list = [s.strip() for s in species_text.split("\n") if s.strip()]

        if len(species_list) == 0:
            _notify_legacy("No valid species names found", type="warning")
            return
        if biodata_task.status() == "running":
            _notify_legacy(
                "A fetch is already running. Cancel it, or wait for it.",
                type="warning",
            )
            return

        note = (
            f"Fetching data for {len(species_list)} species from WoRMS, OBIS, "
            "FishBase and SeaLifeBase"
        )
        biodata_task_state.set(
            new_running_task(f"biodata-fetch-{input.btn_fetch_biodata()}", note)
        )
        biodata_launch["n_requested"] = len(species_list)
        _notify_legacy(f"{note}...", duration=5)
        biodata_task.invoke(
            species_list,
            include_occurrences=input.biodata_include_occurrences(),
            include_traits=input.biodata_include_traits(),
            strict=False,  # Allow partial data
            max_workers=5,
            timeout=45,
        )

    @reactive.effect
    def _land_biodata():
        """Show what a worker thread's lookup found."""
        outcome = task_outcome(biodata_task)
        if outcome is None:
            return
        with reactive.isolate():
            landing = land_species_fetch(
                biodata_task_state.get(), outcome, biodata_launch["n_requested"]
            )
            if landing is None:  # cancelled meanwhile
                return
            if landing.table is not None:
                biodata_df.set(landing.table)
            biodata_task_state.set(landing.state)
            kind, text = landing.notice
            _notify_legacy(text, type=kind, duration=3 if kind == "message" else 5)

    @render.ui
    def biodata_fetch_status():
        """Show fetch status."""
        task_state = biodata_task_state.get()
        df = biodata_df.get()

        success_message = None
        if df is not None:
            n_species = len(df)
            n_with_tl = df["trophic_level"].notna().sum()
            n_with_obis = df["occurrence_count"].notna().sum()
            success_message = (
                f"Retrieved: {n_species} species, {n_with_tl} with trophic level, "
                f"{n_with_obis} with OBIS data"
            )

        alert_class, icon_class, message = _biodata_task_alert(
            task_state,
            success_message=success_message,
        )

        if not message:
            return ui.div()

        return ui.div(
            ui.tags.i(class_=icon_class),
            message,
            class_=alert_class,
        )

    @render.ui
    def btn_cancel_biodata_ui():
        """Render cancel button when biodata fetch is running."""
        task_state = biodata_task_state.get()

        if task_state.status is not TaskStatus.RUNNING or not task_state.can_cancel:
            return None

        return ui.div(
            ui.input_action_button(
                "btn_cancel_biodata",
                ui.span(
                    ui.tags.i(class_="bi bi-stop-circle me-2"),
                    "Cancel Fetch",
                ),
                class_="btn btn-warning w-100 mt-2",
            ),
        )

    @reactive.effect
    @reactive.event(input.btn_cancel_biodata)
    def _cancel_biodata_fetch():
        """Handle biodata fetch cancel button."""
        task_state = biodata_task_state.get()

        if task_state.status is TaskStatus.RUNNING:
            # A lookup under way cannot be interrupted: the page stops
            # waiting for it, and what it finds is dropped.
            biodata_task.cancel()
            biodata_task_state.set(
                finish_task(
                    task_state,
                    success=False,
                    message="Cancelled by user",
                    error="Biodata fetch was cancelled",
                )
            )
            notify_warning("Biodata fetch cancelled by user")

    @render.ui
    def biodata_results_table():
        """Show fetched species data."""
        df = biodata_df.get()
        if df is None:
            return format_dataframe(
                pd.DataFrame(
                    {
                        "Message": [
                            "Click 'Fetch Species Data' to retrieve biodiversity data"
                        ]
                    }
                ),
                title="Biodiversity Data Results",
            )

        # Select key columns for display
        display_cols = [
            "common_name",
            "scientific_name",
            "trophic_level",
            "max_length",
            "occurrence_count",
            # Which database the traits came from. P/B and Q/B are estimated
            # from growth for FishBase species only, so this explains a blank.
            "traits_source",
        ]
        display_cols = [c for c in display_cols if c in df.columns]
        display_df = df[display_cols].copy()

        # Rename for better display
        display_df = display_df.rename(
            columns={
                "common_name": "Common Name",
                "scientific_name": "Scientific Name",
                "trophic_level": "TL",
                "max_length": "Max Length (cm)",
                "occurrence_count": "OBIS Records",
                "traits_source": "Traits From",
            }
        )
        if "Traits From" in display_df.columns:
            display_df["Traits From"] = display_df["Traits From"].map(
                {"fishbase": "FishBase", "sealifebase": "SeaLifeBase"}
            )

        return with_cell_tips(
            format_dataframe(display_df, title="Biodiversity Data Results"), display_df
        )

    @render.ui
    def biodata_biomass_section():
        """Show biomass input section."""
        df = biodata_df.get()
        if df is None:
            return ui.p(
                "Fetch species data first to enter biomass estimates.",
                class_="text-muted small",
            )

        # Create biomass inputs for each species
        inputs = []
        inputs.append(ui.h6("Biomass Estimates (t/km²)", class_="mb-2"))
        inputs.append(
            ui.p(
                "Enter estimated biomass for each species:",
                class_="small text-muted mb-2",
            )
        )

        for input_id, label in biomass_fields(df):
            inputs.append(
                ui.input_numeric(
                    input_id,
                    label,
                    value=1.0,
                    min=PARAM_RANGES.biomass_input_min,
                    step=PARAM_RANGES.biomass_input_step,
                    width="100%",
                )
            )

        return ui.div(*inputs)

    @render.ui
    def biodata_create_button():
        """Show create model button when data is fetched."""
        df = biodata_df.get()
        if df is None:
            return ui.div()

        return ui.input_action_button(
            "btn_create_biodata_model",
            ui.tags.span(ui.tags.i(class_="bi bi-gear me-1"), "Create Ecopath Model"),
            class_="btn-success w-100",
        )

    @reactive.effect
    @reactive.event(input.btn_create_biodata_model)
    def _create_biodata_model():
        """Create Ecopath model from biodiversity data."""
        df = biodata_df.get()
        if df is None:
            _notify_legacy("No species data available", type="warning")
            return

        try:
            # Biomass as entered, keyed by the group names biodata_to_rpath
            # uses; a species with nothing usable is reported below.
            biomass_estimates, missing = collect_biomass(
                df, lambda input_id: input[input_id]()
            )

            # A cleared numeric input yields None
            area_km2 = input.biodata_area()
            if not area_km2 or area_km2 <= 0:
                _notify_legacy(
                    "Enter a positive study area (km²) first",
                    type="warning",
                    duration=4,
                )
                return

            _notify_legacy("Creating Ecopath model...", duration=3)

            # Create model using biodata_to_rpath
            params = biodata_to_rpath(
                df,
                biomass_estimates=biomass_estimates,
                area_km2=area_km2,
            )

            biodata_model.set(params)
            # Also in the preview. Made on the spot, it is the newest
            # request: a download still under way does not replace it.
            preview_order.may_show(preview_order.start())
            imported_params.set(params)

            _notify_legacy(
                f"Model created successfully with {len(params.model)} groups!",
                type="message",
                duration=3,
            )
            note = missing_biomass_note(missing)
            if note:
                _notify_legacy(note, type="warning", duration=10)

        except Exception as e:
            _notify_legacy(f"Error creating model: {str(e)}", type="error", duration=5)

    @render.ui
    def use_model_button_biodata():
        """Show 'Use Model' button in Biodiversity tab when model is created."""
        params = biodata_model.get()
        if params is None:
            return ui.div()

        return ui.input_action_button(
            "btn_use_biodata_model",
            ui.tags.span(
                ui.tags.i(class_="bi bi-arrow-right-circle me-1"),
                "Use This Model in Ecopath",
            ),
            class_="btn-primary w-100",
        )

    @reactive.effect
    @reactive.event(input.btn_use_biodata_model)
    def _use_biodata_model():
        """Transfer biodata model to main model data."""
        params = biodata_model.get()
        if params is None:
            _notify_legacy("No model to use", type="warning")
            return

        model_data.set(params)
        _notify_legacy(
            "Model transferred! Go to 'Ecopath Model' tab to edit and balance.",
            type="message",
        )
