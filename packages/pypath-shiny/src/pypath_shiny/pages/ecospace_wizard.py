"""Ecospace Data Wizard — 7-step guided ecospace model creation.

Steps:
1. Select Area — draw polygon on map
2. Configure Grid — choose grid type and resolution
3. Download Data — fetch EMODnet habitats and bathymetry
4. Review Habitats — inspect and merge EUNIS categories
5. Assign Preferences — semi-auto habitat preferences per species group
6. Set Dispersal — per-group dispersal parameters
7. Review & Launch — summary and build EcospaceParams
"""

import logging
import math

import numpy as np
from shiny import Inputs, Outputs, Session, reactive, render, ui
from shiny.types import SilentException
from shiny_deckgl import CARTO_DARK, MapWidget

from pypath_shiny.services.cell_tables import as_cell_table
from pypath_shiny.services.deckgl_maps import (
    MAP_FIT_PADDING,
    drawn_polygon_geometry,
    polygon_area_km2,
    study_area_layers,
)
from pypath_shiny.services.habitat_suggestions import auto_preset_note
from pypath_shiny.services.io_tasks import blocking_task, task_outcome
from pypath_shiny.services.notifications import (
    notify_error,
    notify_info,
    notify_success,
    notify_warning,
)
from pypath_shiny.services.tasks import (
    TaskState,
    TaskStatus,
    finish_task,
    new_running_task,
    update_task_progress,
)
from pypath_shiny.services.ui_state import (
    deserialize_wizard_draft,
    serialize_wizard_draft,
)
from pypath_shiny.services.validation import (
    ValidationIssue,
    ValidationSeverity,
    sort_issues,
    summarize_issues,
)
from pypath_shiny.services.wizard_jobs import (
    StageBoard,
    area_data_is_current,
    download_area_data,
    grid_request,
    lookup_can_be_retried,
    made_for_area,
    suggest_group_preferences,
    suggestion_for,
    suggestion_key,
    suggestion_state,
)

logger = logging.getLogger(__name__)

# Step 1's map: the study area is drawn on it with shiny-deckgl's drawing
# tools. It starts over the Baltic, and follows the app's dark mode.
AREA_MAP = MapWidget(
    "wizard_area_map",
    view_state={"longitude": 15.0, "latitude": 55.0, "zoom": 4},
    dark_style=CARTO_DARK,
)

_STEPS = [
    "Select Area",
    "Configure Grid",
    "Download Data",
    "Review Habitats",
    "Assign Preferences",
    "Set Dispersal",
    "Review & Launch",
]


def serialize_wizard_draft_payload(
    *,
    step: int,
    polygon: dict | None,
    grid_type: str | None,
    cell_size_km: float | None,
    dispersal_default: float | None,
    gravity_strength: float | None,
) -> str:
    """Build and serialize a wizard draft payload."""
    return serialize_wizard_draft(
        {
            "step": step,
            "polygon": polygon,
            "grid_type": grid_type,
            "cell_size_km": cell_size_km,
            "dispersal_default": dispersal_default,
            "gravity_strength": gravity_strength,
        }
    )


def deserialize_wizard_draft_payload(data: str) -> dict:
    """Deserialize a wizard draft payload and normalize expected fields."""
    draft = deserialize_wizard_draft(data)
    return {
        "draft_version": draft.get("draft_version"),
        "step": draft.get("step", 1),
        "polygon": draft.get("polygon"),
        "grid_type": draft.get("grid_type"),
        "cell_size_km": draft.get("cell_size_km"),
        "dispersal_default": draft.get("dispersal_default"),
        "gravity_strength": draft.get("gravity_strength"),
    }


def collect_wizard_validation_issues(
    *,
    grid,
    habitat_types,
    preference_matrix,
    group_names: list[str],
    salinity_layer,
) -> list[ValidationIssue]:
    """Collect pre-launch validation issues for the wizard summary."""
    issues: list[ValidationIssue] = []

    if grid is None:
        issues.append(
            ValidationIssue(
                field="grid",
                message="Grid is not configured.",
                severity=ValidationSeverity.ERROR,
                section="Setup",
            )
        )

    if habitat_types is None:
        issues.append(
            ValidationIssue(
                field="habitats",
                message="Habitat data is missing. Complete the data download step.",
                severity=ValidationSeverity.ERROR,
                section="Data",
            )
        )
    elif grid is not None and len(habitat_types) != getattr(grid, "n_patches", -1):
        issues.append(
            ValidationIssue(
                field="habitats",
                message="Habitat-to-grid mapping does not match patch count.",
                severity=ValidationSeverity.ERROR,
                section="Data",
            )
        )

    if preference_matrix is None:
        issues.append(
            ValidationIssue(
                field="preferences",
                message="Habitat preference matrix is missing.",
                severity=ValidationSeverity.WARNING,
                section="Configuration",
            )
        )
    else:
        n_groups = len(group_names)
        if preference_matrix.shape[0] != n_groups:
            issues.append(
                ValidationIssue(
                    field="preferences",
                    message="Preference matrix rows do not match number of groups.",
                    severity=ValidationSeverity.ERROR,
                    section="Configuration",
                )
            )

    if salinity_layer is None:
        issues.append(
            ValidationIssue(
                field="salinity",
                message="No salinity layer loaded (optional).",
                severity=ValidationSeverity.INFO,
                section="Environment",
            )
        )

    return sort_issues(issues)


def summarize_wizard_validation_issues(issues: list[ValidationIssue]) -> str:
    """Summarize wizard validation issues for dashboard rendering."""
    return summarize_issues(issues)


def wizard_download_task_alert(task_state: TaskState) -> tuple[str, str, str]:
    """Map wizard download task state to alert style, icon, and message."""
    if task_state.status is TaskStatus.RUNNING:
        return (
            "text-info mt-2",
            "bi bi-arrow-repeat me-2",
            f"{task_state.message} ({task_state.progress:.0f}%)",
        )
    if task_state.status is TaskStatus.ERROR:
        msg = task_state.error or task_state.message or "Download failed."
        return ("text-danger mt-2", "bi bi-exclamation-triangle me-2", msg)
    if task_state.status is TaskStatus.SUCCESS:
        return ("text-success mt-2", "bi bi-check-circle me-2", task_state.message)
    return ("", "", "")


def _step_progress_ui():
    """Render the step progress bar."""
    items = []
    for i, label in enumerate(_STEPS, 1):
        items.append(
            ui.span(
                f"{i}. {label}",
                class_="badge bg-secondary me-1",
                id=f"wizard_step_badge_{i}",
            )
        )
    return ui.div(*items, class_="mb-3")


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


def ecospace_wizard_ui():
    """Wizard page UI."""
    return ui.div(
        ui.h3("Ecospace Data Wizard"),
        _step_progress_ui(),
        # Step 1's map stays in the page for the whole session and is shown on
        # step 1 only: a map built with the step would not exist yet when the
        # server sends it its drawing tools, and would forget what was drawn
        # whenever the wizard left the step. The hidden checkbox tells the
        # browser which step the server is on.
        ui.div(ui.input_checkbox("wizard_on_step1", None, value=True), class_="d-none"),
        ui.panel_conditional("input.wizard_on_step1", _step1_select_area_ui()),
        ui.output_ui("wizard_step_content"),
        ui.div(
            ui.input_action_button("wizard_back", "Back", class_="btn-secondary me-2"),
            ui.input_action_button("wizard_next", "Next", class_="btn-primary"),
            class_="mt-3",
        ),
        ui.hr(),
        ui.card(
            ui.card_header("Draft State"),
            ui.input_text_area(
                "wizard_draft_json",
                "Draft JSON",
                rows=5,
                placeholder="Paste draft JSON here or click Save Draft",
            ),
            ui.div(
                ui.input_action_button(
                    "wizard_save_draft",
                    "Save Draft",
                    class_="btn-outline-primary me-2",
                ),
                ui.input_action_button(
                    "wizard_load_draft",
                    "Load Draft",
                    class_="btn-outline-secondary me-2",
                ),
                ui.input_action_button(
                    "wizard_reset_draft",
                    "Reset Draft",
                    class_="btn-outline-danger",
                ),
                class_="mt-2",
            ),
        ),
    )


def regular_grid_shape(bounds, cell_size_km: float) -> tuple[int, int]:
    """Columns and rows of a regular grid of ``cell_size_km`` cells over a box
    of longitude and latitude ``(west, south, east, north)``; at least two
    each way.

    A degree of latitude is 111 km, a degree of longitude 111 km x the
    cosine of the box's middle latitude (64 km at 55 N): the scale of
    pypath's regular grid, so the cells are as wide on the map as in the
    run.
    """
    west, south, east, north = bounds
    km_east_west = 111.0 * math.cos(math.radians(0.5 * (south + north)))
    nx = max(2, int((east - west) * km_east_west / cell_size_km))
    ny = max(2, int((north - south) * 111.0 / cell_size_km))
    return nx, ny


def _shared_model(shared_data):
    """The model in ``shared_data.params`` (a reactive.Value), or None."""
    if shared_data is None or not hasattr(shared_data, "params"):
        return None
    val = shared_data.params
    return val() if callable(val) else val


def shared_group_names(shared_data, default_n=5):
    """Group names from ``shared_data.params`` (a reactive.Value) with a fallback.

    The stored object may be an RpathParams (``.model`` DataFrame) or a balanced
    Rpath (``.Group`` array). Must be called inside a reactive context.
    """
    p = _shared_model(shared_data)
    if p is not None:
        df = getattr(p, "model", None)
        if df is not None and hasattr(df, "columns") and "Group" in df.columns:
            return [str(g) for g in df["Group"]]
        if hasattr(p, "Group"):
            return [str(g) for g in p.Group]
    return [f"Group {i + 1}" for i in range(default_n)]


def shared_living_groups(shared_data, default_n=5):
    """For each of ``shared_group_names``: whether it is a living group.

    Detritus (type 2) and a fleet (type 3) are not, and nothing is looked up
    online for them. A name whose type is not known counts as living, so it
    is looked up as every name was before. Must be called inside a reactive
    context.
    """
    names = shared_group_names(shared_data, default_n)
    p = _shared_model(shared_data)
    types = None
    if p is not None:
        df = getattr(p, "model", None)
        if df is not None and hasattr(df, "columns") and "Group" in df.columns:
            types = df["Type"] if "Type" in df.columns else None
        elif hasattr(p, "Group"):
            types = getattr(p, "type", None)
    if types is None or len(types) != len(names):
        return [True] * len(names)
    numbers = np.asarray(types, dtype=float)
    return [not bool(number >= 2) for number in numbers]


def wizard_environmental_drivers(depth=None, salinity=None):
    """EnvironmentalDrivers for the wizard's depth and salinity, or None.

    ``depth`` is the depth per patch (m); ``salinity`` an EnvironmentalLayer.
    EnvironmentalDrivers takes its layers as a dict keyed by layer name.
    """
    from pypath.spatial.environmental import EnvironmentalDrivers, EnvironmentalLayer

    layers = {}
    if depth is not None:
        layers["depth"] = EnvironmentalLayer(name="depth", units="m", values=depth)
    if salinity is not None:
        layers[salinity.name] = salinity
    return EnvironmentalDrivers(layers=layers) if layers else None


def ecospace_wizard_server(
    input: Inputs, output: Outputs, session: Session, shared_data=None
):
    """Wizard page server logic."""
    wizard_step = reactive.value(1)

    # Reactive state for wizard data
    drawn_polygon = reactive.value(None)
    # Counts the times a draft set (or a reset cleared) the study area.
    area_from_draft = reactive.value(0)
    ecospace_grid = reactive.value(None)
    habitat_gdf = reactive.value(None)
    depth_per_patch = reactive.value(None)
    salinity_layer = reactive.value(None)
    habitat_types_arr = reactive.value(None)
    download_status = reactive.value("")
    download_task_state = reactive.value(TaskState(run_id="wizard-download-idle"))
    preference_matrix = reactive.value(None)
    # What a loaded draft chose for the inputs the page has not reported
    # since. An input exists once its step has been shown, and an update
    # sent to one that is not on the page is lost: a draft's choices wait
    # here until their step is drawn with them.
    from_draft = reactive.value({})

    def _chosen(name: str):
        """One of the draft's four inputs, whether or not its step is shown:
        a loaded draft's choice, else the page's, else what the step shows
        the first time."""
        waiting = from_draft.get()
        if name in waiting:
            return waiting[name]
        try:
            return input[name]()
        except SilentException:  # the step has never been shown
            return DRAFT_INPUT_DEFAULTS[name]

    def _the_page_has_it(name: str) -> None:
        @reactive.effect
        @reactive.event(input[name])
        def _forget():
            waiting = from_draft.get()
            if name in waiting:
                from_draft.set({k: v for k, v in waiting.items() if k != name})

    for _name in DRAFT_INPUT_DEFAULTS:
        _the_page_has_it(_name)

    @reactive.effect
    @reactive.event(input.wizard_save_draft)
    def _save_draft():
        try:
            payload = serialize_wizard_draft_payload(
                step=wizard_step.get(),
                polygon=drawn_polygon.get(),
                grid_type=_chosen("wizard_grid_type"),
                cell_size_km=_chosen("wizard_cell_size"),
                dispersal_default=_chosen("wizard_dispersal_default"),
                gravity_strength=_chosen("wizard_gravity"),
            )
            ui.update_text_area("wizard_draft_json", value=payload)
            _notify_legacy("Wizard draft saved.", type="message")
        except Exception as exc:
            logger.exception("Failed to save wizard draft")
            _notify_legacy(f"Could not save draft: {exc!s}", type="error")

    @reactive.effect
    @reactive.event(input.wizard_load_draft)
    def _load_draft():
        raw = input.wizard_draft_json()
        if not raw:
            _notify_legacy("Paste a draft JSON payload first.", type="warning")
            return
        try:
            draft = deserialize_wizard_draft_payload(raw)
            step = int(draft.get("step", 1) or 1)
            step = max(1, min(len(_STEPS), step))
            wizard_step.set(step)
            drawn_polygon.set(draft.get("polygon"))
            area_from_draft.set(area_from_draft.get() + 1)

            # The choices wait for their steps (see from_draft); a step that
            # is on the page now is updated where it stands.
            chosen = draft_choices(draft)
            from_draft.set({**from_draft.get(), **chosen})
            if "wizard_grid_type" in chosen:
                ui.update_radio_buttons(
                    "wizard_grid_type", selected=chosen["wizard_grid_type"]
                )
            if "wizard_cell_size" in chosen:
                ui.update_numeric("wizard_cell_size", value=chosen["wizard_cell_size"])
            for name in ("wizard_dispersal_default", "wizard_gravity"):
                if name in chosen:
                    ui.update_slider(name, value=chosen[name])

            _notify_legacy("Wizard draft loaded.", type="message")
        except Exception as exc:
            logger.exception("Failed to load wizard draft")
            _notify_legacy(f"Could not load draft: {exc!s}", type="error")

    @reactive.effect
    @reactive.event(input.wizard_reset_draft)
    def _reset_draft():
        wizard_step.set(1)
        drawn_polygon.set(None)
        # The steps are drawn with what was last chosen, so a reset leaves
        # what they show the first time waiting for each of them.
        from_draft.set(dict(DRAFT_INPUT_DEFAULTS))
        area_from_draft.set(area_from_draft.get() + 1)
        ui.update_text_area("wizard_draft_json", value="")
        _notify_legacy("Wizard draft reset.", type="message")

    @reactive.effect
    @reactive.event(input[AREA_MAP.drawn_features_input_id], ignore_none=False)
    async def _capture_polygon():
        """Keep the last polygon drawn (or none, after the bin) as the area."""
        drawn = input[AREA_MAP.drawn_features_input_id]()
        geometry = drawn_polygon_geometry(drawn)
        if geometry is None:
            if not (drawn or {}).get("features") and shown_area["drawn"]:
                drawn_polygon.set(None)  # the bin removed the drawn area
                shown_area["drawn"] = False
            return
        drawn_polygon.set(geometry)
        shown_area["drawn"] = True
        logger.info("Polygon captured with coordinates")
        # One study area: drop the polygons drawn before this one, and the
        # outline of an area that came from a draft.
        polygons = [
            f
            for f in drawn["features"]
            if (f.get("geometry") or {}).get("type") == "Polygon"
        ]
        stale = [f["id"] for f in polygons[:-1] if f.get("id")]
        if stale:
            await AREA_MAP.delete_drawn_features(session, stale)
        await AREA_MAP.update(session, [])

    # Whether the current study area is a polygon drawn on the map (it can
    # also come from a loaded draft, which the map shows as an outline).
    shown_area = {"drawn": False}

    @reactive.effect
    async def _give_the_map_its_drawing_tools():
        await AREA_MAP.enable_draw(session, modes=["draw_polygon"])

    @reactive.effect
    def _show_step_one_map():
        ui.update_checkbox("wizard_on_step1", value=wizard_step.get() == 1)

    @reactive.effect
    @reactive.event(input.wizard_clear_area)
    async def _clear_area():
        """Remove the study area, drawn or from a draft (the map's bin only
        removes a polygon drawn on it)."""
        drawn_polygon.set(None)
        shown_area["drawn"] = False
        await AREA_MAP.delete_drawn_features(session)
        await AREA_MAP.update(session, [])

    @reactive.effect
    @reactive.event(area_from_draft)
    async def _show_the_drafts_area():
        """Replace whatever the map shows with a loaded (or reset) draft's area."""
        geometry = drawn_polygon.get()
        shown_area["drawn"] = False
        await AREA_MAP.delete_drawn_features(session)
        await AREA_MAP.update(session, study_area_layers(geometry))
        if geometry is not None:
            ring = geometry["coordinates"][0]
            lons = [point[0] for point in ring]
            lats = [point[1] for point in ring]
            await AREA_MAP.fit_bounds(
                session,
                [[min(lons), min(lats)], [max(lons), max(lats)]],
                padding=MAP_FIT_PADDING,
                max_zoom=12,
            )

    @render.ui
    def wizard_area_info():
        geometry = drawn_polygon.get()
        if geometry is None:
            return ui.p("No study area drawn yet.", class_="text-muted mt-2")
        corners = len(geometry["coordinates"][0]) - 1
        return ui.p(
            ui.tags.strong("Study area: "),
            f"about {polygon_area_km2(geometry):,.0f} km² ({corners} corners)",
            class_="mt-2",
        )

    @reactive.effect
    @reactive.event(input.wizard_next)
    def _next():
        current = wizard_step.get()
        if current < len(_STEPS):
            wizard_step.set(current + 1)

    @reactive.effect
    @reactive.event(input.wizard_back)
    def _back():
        current = wizard_step.get()
        if current > 1:
            wizard_step.set(current - 1)

    # One grid for one study area and one choice of cells. What is downloaded
    # (habitats, depth) and loaded (salinity) is laid on the grid's patches,
    # so it lives and goes with the grid it was made for.
    grid_made_for = {"request": None}

    def _forget_area_data(note: str = "") -> None:
        """Drop what was put on a grid that is no longer the page's."""
        had_data = (
            habitat_types_arr.get() is not None or depth_per_patch.get() is not None
        )
        habitat_gdf.set(None)
        habitat_types_arr.set(None)
        depth_per_patch.set(None)
        salinity_layer.set(None)
        # a download under way lands by itself (and is refused: another grid)
        if had_data and download_task_state.get().status is not TaskStatus.RUNNING:
            download_status.set(note)
            download_task_state.set(TaskState(run_id="wizard-download-idle"))

    def _build_grid(poly, grid_type: str, cell_size_km: float):
        """A grid of the chosen cells over the study area."""
        from pypath.spatial.ecospace_params import EcospaceGrid
        from shapely.geometry import shape

        polygon = shape(poly)
        bounds = polygon.bounds  # (minx, miny, maxx, maxy)

        nx, ny = regular_grid_shape(bounds, cell_size_km)

        grid = None
        if grid_type == "hexagonal":
            # Tessellate the drawn polygon with hexagons of the chosen size
            try:
                import geopandas as gpd

                from pypath_shiny.pages.ecospace import (
                    create_hexagonal_grid_in_boundary,
                )

                boundary_gdf = gpd.GeoDataFrame(
                    [{"geometry": polygon}], crs="EPSG:4326"
                )
                grid = create_hexagonal_grid_in_boundary(
                    boundary_gdf, hexagon_size_km=cell_size_km
                )
            except Exception as e:
                logger.warning(
                    "Hexagonal grid failed (%s); falling back to a regular grid",
                    e,
                )
                grid = None

        if grid is None:
            grid = EcospaceGrid.from_regular_grid(
                bounds=(bounds[0], bounds[1], bounds[2], bounds[3]),
                nx=nx,
                ny=ny,
            )
            grid_type = "regular"
        logger.info("Created %s grid: %d patches", grid_type, grid.n_patches)
        return grid

    def _ensure_grid():
        """The grid for the area and cells now on the page; made if need be.

        None without a study area. The grid already there is kept when it
        was made for the same area and cells, so stepping back and forth
        replaces nothing.
        """
        poly = drawn_polygon.get()
        if poly is None:
            return None
        grid_type = _chosen("wizard_grid_type")
        cell_size_km = _chosen("wizard_cell_size")
        request = grid_request(poly, grid_type, cell_size_km)
        grid = ecospace_grid.get()
        if grid is not None and grid_made_for["request"] == request:
            return grid
        grid = _build_grid(poly, grid_type, cell_size_km)
        replaced = ecospace_grid.get() is not None
        ecospace_grid.set(grid)
        grid_made_for["request"] = request
        if replaced:
            _forget_area_data(
                "The grid was made again for other cells or another area: "
                "download the data for it."
            )
        return grid

    @reactive.effect
    @reactive.event(input.wizard_next)
    def _create_grid_on_step3():
        """Make the grid when advancing from Step 2 to Step 3."""
        if wizard_step.get() != 3:
            return
        try:
            _ensure_grid()
        except Exception as e:
            logger.error("Grid creation failed: %s", e)

    @reactive.effect
    def _forget_the_grid_of_another_area():
        """A study area redrawn, removed or loaded from a draft: its
        predecessor's grid, and what was put on it, are not this area's."""
        poly = drawn_polygon.get()
        with reactive.isolate():
            request = grid_made_for["request"]
            if request is None or made_for_area(request, poly):
                return
            ecospace_grid.set(None)
            grid_made_for["request"] = None
            _forget_area_data(
                "The study area changed: download the data for the new one."
            )

    # The two EMODnet downloads of step 3 wait for another server. They run
    # on a worker thread (services.io_tasks), so the other sessions are
    # served meanwhile; ``_land_download`` puts the result on the page.
    download_task = blocking_task(download_area_data)
    download_board = {"board": None}

    @reactive.effect
    @reactive.event(input.wizard_download)
    def _download_data():
        """Download EMODnet habitats and bathymetry."""
        poly = drawn_polygon.get()
        try:
            # the grid for what is on the page now, not one made for other cells
            grid = _ensure_grid()
        except Exception as e:
            logger.error("Grid creation failed: %s", e)
            grid = None
        if grid is None or poly is None:
            msg = "Please draw a polygon and configure the grid first."
            download_status.set(msg)
            download_task_state.set(
                TaskState(
                    run_id="wizard-download-idle",
                    status=TaskStatus.ERROR,
                    message="Wizard setup incomplete",
                    error=msg,
                )
            )
            return
        if download_task.status() == "running":
            notify_warning("The data are already being downloaded.")
            return

        run_id = f"wizard-download-{input.wizard_download()}"
        download_task_state.set(new_running_task(run_id, "Preparing EMODnet requests"))
        download_status.set("")
        board = StageBoard()
        download_board["board"] = board
        download_task.invoke(poly, grid, board)

    @reactive.effect
    def _show_download_stage():
        """While a download runs, show which of its two parts it is at."""
        if download_task.status() != "running":
            return
        reactive.invalidate_later(0.5)
        with reactive.isolate():
            state = download_task_state.get()
            board = download_board["board"]
            if state.status is not TaskStatus.RUNNING or board is None:
                return
            message, progress = board.read()
            if message and (message, progress) != (state.message, state.progress):
                download_task_state.set(
                    update_task_progress(state, message=message, progress=progress)
                )

    @reactive.effect
    def _land_download():
        """Put a finished download on the page."""
        outcome = task_outcome(download_task)
        if outcome is None:
            return
        with reactive.isolate():
            state = download_task_state.get()
            if state.status is not TaskStatus.RUNNING:
                return  # cancelled meanwhile
            kind, value = outcome
            if kind == "success" and not area_data_is_current(
                value, drawn_polygon.get(), ecospace_grid.get()
            ):
                kind = "error"
                value = (
                    "the study area or the grid changed while the data were "
                    "downloading; download them again"
                )
            if kind == "error":
                err = f"Download failed: {value}"
                download_status.set(err)
                download_task_state.set(
                    finish_task(
                        state, success=False, message="Download failed", error=err
                    )
                )
                logger.error("Download failed: %s", value)
                return

            habitat_gdf.set(value.habitats)
            habitat_types_arr.set(value.habitat_types)
            depth_per_patch.set(value.depth)
            done = (
                f"Done! {len(value.habitats)} habitat features, "
                f"depth range: {value.depth.min():.0f}m to {value.depth.max():.0f}m"
            )
            download_status.set(done)
            download_task_state.set(finish_task(state, success=True, message=done))
            logger.info(
                "Download complete: %d habitats, depth range %.0f-%.0f",
                len(value.habitats),
                value.depth.min(),
                value.depth.max(),
            )

    @reactive.effect
    @reactive.event(input.wizard_salinity_file)
    def _load_salinity():
        """Handle salinity file upload."""
        file_info = input.wizard_salinity_file()
        if not file_info:
            return
        grid = ecospace_grid.get()
        if grid is None:
            return
        try:
            from pypath.io.marine_data import SalinityLoader

            filepath = file_info[0]["datapath"]
            if filepath.endswith(".csv"):
                layer = SalinityLoader.load_from_csv(filepath, grid)
            else:
                layer = SalinityLoader.load_from_netcdf(filepath, grid)
            salinity_layer.set(layer)
            logger.info("Loaded salinity data")
        except Exception as e:
            logger.error("Salinity load failed: %s", e)

    @render.ui
    def wizard_download_status():
        """Display download progress/status."""
        status = download_status.get()
        task_state = download_task_state.get()

        alert_class, icon_class, task_message = wizard_download_task_alert(task_state)
        if task_message:
            return ui.p(ui.tags.i(class_=icon_class), task_message, class_=alert_class)

        if not status:
            return ui.p()
        if status.startswith("Done"):
            return ui.p(status, class_="text-success mt-2")
        elif status.startswith("Download failed") or status.startswith("Please"):
            return ui.p(status, class_="text-danger mt-2")
        return ui.p(status, class_="text-info mt-2")

    @render.ui
    def btn_cancel_download_ui():
        """Render cancel button only when download is running."""
        task_state = download_task_state.get()
        if task_state.status == TaskStatus.RUNNING and task_state.can_cancel:
            return ui.input_action_button(
                "wizard_cancel_download",
                "Cancel Download",
                class_="btn-sm btn-warning ms-2",
            )
        return None

    @reactive.effect
    @reactive.event(input.wizard_cancel_download)
    def _cancel_download():
        """Cancel the download operation."""
        task_state = download_task_state.get()
        if task_state.status == TaskStatus.RUNNING:
            # A download under way cannot be interrupted: the page stops
            # waiting for it, and what it brings is dropped.
            download_task.cancel()
            download_task_state.set(
                finish_task(
                    task_state,
                    success=False,
                    message="Download cancelled",
                    error="User cancelled download",
                )
            )
            notify_warning("Download cancelled")

    @render.ui
    def wizard_habitat_map():
        """Display habitat type summary."""
        hab = habitat_types_arr.get()
        if hab is None:
            return ui.p(
                "No habitat data yet. Complete Step 3 first.",
                class_="text-muted",
            )

        unique_types = sorted(set(hab))
        items = []
        for htype in unique_types:
            count = int(np.sum(hab == htype))
            pct = 100.0 * count / len(hab)
            items.append(
                ui.div(
                    ui.tags.span(htype, class_="badge bg-info me-2"),
                    f"{count} patches ({pct:.1f}%)",
                    class_="mb-1",
                )
            )
        return ui.div(
            ui.h5(f"{len(unique_types)} habitat types found across {len(hab)} patches"),
            *items,
        )

    @render.ui
    @as_cell_table(empty="No habitat data downloaded yet.")
    def wizard_habitat_table():
        """Habitat types summary table."""
        hab = habitat_types_arr.get()
        if hab is None:
            import pandas as pd

            return None

        import pandas as pd

        unique_types = sorted(set(hab))
        rows = []
        depth = depth_per_patch.get()
        for htype in unique_types:
            mask = hab == htype
            count = int(np.sum(mask))
            pct = 100.0 * count / len(hab)
            row = {
                "EUNIS Type": htype,
                "Patches": count,
                "Coverage (%)": f"{pct:.1f}",
            }
            if depth is not None:
                d = depth[mask]
                row["Depth Range (m)"] = f"{d.min():.0f} to {d.max():.0f}"
            rows.append(row)
        return pd.DataFrame(rows)

    # "Auto-suggest" looks every group up online, a few seconds each. The
    # lookups run on a worker thread; until they end the table holds the
    # defaults, and the model is not created from those.
    suggest_task = blocking_task(suggest_group_preferences)
    suggested = reactive.value(None)  # (key, matrix) of the last finished lookups
    # (key, reason, whether another try may help) of lookups that broke
    suggest_failed = reactive.value(None)
    suggest_launch = {"key": None}

    def _preset() -> str:
        """The chosen preset; "none" while step 5 has never been shown."""
        try:
            return input.wizard_preset()
        except SilentException:  # the select is not on the page yet
            return "none"

    @reactive.calc
    def _suggestion_wanted():
        """What automatic preferences the page wants now: their key, or None."""
        hab = habitat_types_arr.get()
        if hab is None or _preset() != "auto":
            return None
        return suggestion_key(
            shared_group_names(shared_data),
            sorted(set(hab)),
            shared_living_groups(shared_data),
        )

    @reactive.calc
    def _suggestion_state() -> str:
        """Where the automatic preferences the page wants stand."""
        return suggestion_state(
            _suggestion_wanted(), suggested.get(), suggest_failed.get()
        )

    @reactive.calc
    def _suggestion_pending() -> bool:
        """Whether automatic preferences are wanted and have not come yet."""
        return _suggestion_state() == "pending"

    @reactive.effect
    def _start_suggestion():
        """Look the groups up when "Auto-suggest" is chosen for them."""
        key = _suggestion_wanted()
        if key is None:
            return
        with reactive.isolate():
            if suggestion_for(suggested.get(), key) is not None:
                return
            if suggest_task.status() == "running":
                if suggest_launch["key"] == key:
                    return
                # for other groups or habitats: not waited for any longer
                suggest_task.cancel()
            suggest_launch["key"] = key
            suggest_failed.set(None)  # a new try
            suggest_task.invoke(*key)

    @reactive.effect
    def _land_suggestion():
        """Take the preferences the lookups gave."""
        outcome = task_outcome(suggest_task)
        if outcome is None:
            return
        with reactive.isolate():
            kind, value = outcome
            key = suggest_launch["key"]
            if kind == "error":
                # not kept as an answer: the lookups can be tried again
                logger.error("Automatic preferences failed: %s", value)
                notify_error(f"The automatic preferences failed: {value}")
                suggest_failed.set((key, str(value), lookup_can_be_retried(value)))
                return
            suggested.set((key, value))

    @reactive.calc
    def _preference_prefs():
        """Preference matrix for the current habitat types and preset.

        A reactive calc rather than a render side effect, so the matrix used by
        'Create Ecospace Model' does not depend on whether the editor rendered.
        """
        hab = habitat_types_arr.get()
        if hab is None:
            return None, None, None

        from pypath.io.marine_data import HabitatPreferenceBuilder

        habitat_types = sorted(set(hab))
        group_names = shared_group_names(shared_data)

        builder = HabitatPreferenceBuilder()
        preset = input.wizard_preset()
        # Default moderate preferences
        prefs = np.ones((len(group_names), len(habitat_types))) * 0.5

        if preset == "auto":
            # the looked-up preferences once they are here (_start_suggestion)
            found = suggestion_for(
                suggested.get(),
                suggestion_key(
                    group_names, habitat_types, shared_living_groups(shared_data)
                ),
            )
            if found is not None:
                prefs = found
        elif preset != "none":
            prefs = builder.apply_preset(len(group_names), habitat_types, preset)
        return prefs, group_names, habitat_types

    @reactive.effect
    def _store_preference_matrix():
        """Keep `preference_matrix` in step with the inputs, not with rendering."""
        prefs, _, _ = _preference_prefs()
        preference_matrix.set(prefs)

    @render.ui
    def wizard_preference_editor():
        """Editable preference matrix."""
        prefs, group_names, habitat_types = _preference_prefs()
        if prefs is None:
            return ui.p("Complete Steps 3-4 first.", class_="text-muted")

        # Build an HTML table showing the preference matrix
        import pandas as pd

        df = pd.DataFrame(prefs, index=group_names, columns=habitat_types)
        df = df.round(2)
        html = df.to_html(classes="table table-sm table-striped", border=0)

        return ui.div(
            ui.p(
                f"Preference values for {len(group_names)} groups "
                f"\u00d7 {len(habitat_types)} habitats:"
            ),
            ui.HTML(html),
            ui.p(
                "Values range from 0 (avoid) to 1 (prefer).",
                class_="text-muted small",
            ),
            (
                ui.p(
                    auto_preset_note(
                        _suggestion_state(),
                        prefs,
                        habitat_types,
                        failure=(suggest_failed.get() or (None, "", True))[1],
                        retry=(suggest_failed.get() or (None, "", True))[2],
                        living=shared_living_groups(shared_data),
                    ),
                    class_="text-muted small",
                )
                if input.wizard_preset() == "auto"
                else None
            ),
        )

    @render.ui
    def wizard_dispersal_table():
        """Per-group dispersal settings table."""
        grid = ecospace_grid.get()
        if grid is None:
            return ui.p("Complete earlier steps first.", class_="text-muted")

        import pandas as pd

        # Get group names
        group_names = shared_group_names(shared_data)

        default_rate = _chosen("wizard_dispersal_default")
        gravity = _chosen("wizard_gravity")

        n_groups = len(group_names)
        df = pd.DataFrame(
            {
                "Group": group_names,
                "Dispersal Rate (per year)": [default_rate] * n_groups,
                "Gravity Strength": [gravity] * n_groups,
            }
        )
        html = df.to_html(classes="table table-sm table-striped", border=0, index=False)
        return ui.div(
            ui.p(f"Dispersal settings for {n_groups} groups:"),
            ui.HTML(html),
        )

    @render.ui
    def wizard_summary():
        """Summary dashboard before model creation."""
        grid = ecospace_grid.get()
        hab = habitat_types_arr.get()
        depth = depth_per_patch.get()
        sal = salinity_layer.get()
        prefs = preference_matrix.get()

        group_names = shared_group_names(shared_data)
        validation_issues = collect_wizard_validation_issues(
            grid=grid,
            habitat_types=hab,
            preference_matrix=prefs,
            group_names=group_names,
            salinity_layer=sal,
        )

        items = []

        if validation_issues:
            summary = summarize_wizard_validation_issues(validation_issues)
            has_error = any(
                i.severity is ValidationSeverity.ERROR for i in validation_issues
            )
            alert_class = "alert-danger" if has_error else "alert-warning"
            issue_items = [
                ui.tags.li(f"[{issue.section}] {issue.message}")
                for issue in validation_issues
            ]
            items.append(
                ui.div(
                    ui.h5("Validation Summary"),
                    ui.p(summary),
                    ui.tags.ul(*issue_items),
                    class_=f"alert {alert_class}",
                )
            )

        # Grid summary
        if grid is not None:
            items.append(
                ui.div(
                    ui.h5("Grid"),
                    ui.p(f"Patches: {grid.n_patches}"),
                    ui.p(f"Type: {_chosen('wizard_grid_type')}"),
                    ui.p(f"Cell size: {_chosen('wizard_cell_size')} km"),
                )
            )
        else:
            items.append(ui.p("Grid not configured.", class_="text-warning"))

        # Habitats summary
        if hab is not None:
            unique = sorted(set(hab))
            items.append(
                ui.div(
                    ui.h5("Habitats"),
                    ui.p(f"Types: {len(unique)} ({', '.join(unique)})"),
                )
            )

        # Environment summary
        env_items = []
        if depth is not None:
            env_items.append(f"Depth: {depth.min():.0f}m to {depth.max():.0f}m")
        if sal is not None:
            env_items.append(f"Salinity: loaded ({sal.name})")
        if env_items:
            items.append(
                ui.div(
                    ui.h5("Environment"),
                    *[ui.p(e) for e in env_items],
                )
            )

        # Preferences summary
        if prefs is not None:
            items.append(
                ui.div(
                    ui.h5("Preferences"),
                    ui.p(
                        f"Matrix: {prefs.shape[0]} groups "
                        f"\u00d7 {prefs.shape[1]} habitats"
                    ),
                )
            )

        # Dispersal summary
        items.append(
            ui.div(
                ui.h5("Dispersal"),
                ui.p(f"Default rate: {_chosen('wizard_dispersal_default')} per year"),
                ui.p(f"Gravity: {_chosen('wizard_gravity')}"),
            )
        )

        return ui.div(*items)

    @reactive.effect
    @reactive.event(input.wizard_create)
    def _create_ecospace_model():
        """Build EcospaceParams from wizard state."""
        grid = ecospace_grid.get()
        hab = habitat_types_arr.get()
        depth = depth_per_patch.get()
        prefs = preference_matrix.get()

        if grid is None or hab is None:
            logger.warning("Cannot create model: missing grid or habitat data")
            return
        if _suggestion_pending():
            _notify_legacy(
                "The automatic habitat preferences are still being looked up. "
                "Wait for them on step 5, or choose another preset there.",
                type="warning",
                duration=8,
            )
            return

        try:
            from pypath.io.marine_data import HabitatPreferenceBuilder
            from pypath.spatial.ecospace_params import EcospaceParams

            # Get group names
            group_names = shared_group_names(shared_data)

            n_groups = len(group_names)
            habitat_types = sorted(set(hab))

            # Build per-patch preference matrix if we have type-level prefs
            if prefs is not None:
                builder = HabitatPreferenceBuilder()
                hab_pref = builder.build_preference_matrix(
                    prefs, habitat_types, hab, grid
                )
            else:
                hab_pref = np.ones((n_groups, grid.n_patches))

            # Build dispersal arrays
            default_rate = _chosen("wizard_dispersal_default")
            gravity = _chosen("wizard_gravity")
            dispersal_rate = np.full(n_groups, default_rate)
            advection_enabled = np.ones(n_groups, dtype=bool)
            gravity_strength = np.full(n_groups, gravity)

            env = wizard_environmental_drivers(depth, salinity_layer.get())

            # Build EcospaceParams
            params = EcospaceParams(
                grid=grid,
                habitat_preference=hab_pref,
                habitat_capacity=hab_pref.copy(),
                dispersal_rate=dispersal_rate,
                advection_enabled=advection_enabled,
                gravity_strength=gravity_strength,
                environmental_drivers=env,
            )

            # Hand the configuration to the Ecospace page via the shared
            # reactive value it watches.
            if shared_data is not None and hasattr(shared_data, "ecospace_params"):
                shared_data.ecospace_params.set(params)

            logger.info(
                "Created EcospaceParams: %d patches, %d groups, %d habitat types",
                grid.n_patches,
                n_groups,
                len(habitat_types),
            )
            _notify_legacy(
                f"Ecospace configuration ready: {grid.n_patches} patches, "
                f"{n_groups} groups. Open the Ecospace page to run it.",
                type="message",
                duration=8,
            )
        except Exception as e:
            logger.exception("Failed to create EcospaceParams")
            _notify_legacy(
                f"Could not build the Ecospace configuration: {e!s}",
                type="error",
                duration=8,
            )

    def _kept(name: str, default):
        """What was last chosen for an input of a step that is drawn again.

        The wizard draws one step at a time, so a step's inputs are made
        anew whenever one returns to it; made with their defaults, they
        would undo what was chosen. A loaded draft's choice comes first,
        until the page has reported it. Read without a dependency: the
        step is not drawn again when the input changes.
        """
        try:
            with reactive.isolate():
                waiting = from_draft.get()
                value = waiting[name] if name in waiting else input[name]()
        except SilentException:  # the step has never been shown
            return default
        return default if value is None else value

    @render.ui
    def wizard_step_content():
        step = wizard_step.get()
        if step == 1:
            return None  # the study-area map is in the page layout
        elif step == 2:
            return _step2_configure_grid_ui(
                grid_type=_kept("wizard_grid_type", DEFAULT_GRID_TYPE),
                cell_size=_kept("wizard_cell_size", DEFAULT_CELL_SIZE_KM),
            )
        elif step == 3:
            return _step3_download_data_ui()
        elif step == 4:
            return _step4_review_habitats_ui()
        elif step == 5:
            return _step5_assign_preferences_ui(
                preset=_kept("wizard_preset", DEFAULT_PRESET)
            )
        elif step == 6:
            return _step6_set_dispersal_ui(
                dispersal_default=_kept(
                    "wizard_dispersal_default", DEFAULT_DISPERSAL_RATE
                ),
                gravity=_kept("wizard_gravity", DEFAULT_GRAVITY),
            )
        elif step == 7:
            return _step7_review_launch_ui()
        return ui.p("Unknown step")


def _step1_select_area_ui():
    return ui.card(
        ui.card_header("Step 1: Select Study Area"),
        ui.p(
            "Draw a polygon on the map to define your study area: pick the "
            "polygon tool at the top left, click each corner, and double-click "
            "the last one. Drawing again replaces the area."
        ),
        AREA_MAP.ui(height="500px"),
        ui.output_ui("wizard_area_info"),
        ui.input_action_button(
            "wizard_clear_area",
            "Clear study area",
            class_="btn-outline-secondary btn-sm",
        ),
        full_screen=True,
    )


# What a step's inputs show the first time; afterwards, what was last chosen
# (the server's ``_kept``).
DEFAULT_GRID_TYPE = "regular"
DEFAULT_CELL_SIZE_KM = 5
DEFAULT_PRESET = "none"
DEFAULT_DISPERSAL_RATE = 10.0
DEFAULT_GRAVITY = 0.3

#: The four choices a draft carries, by the id of the input that holds each,
#: with what that input shows the first time.
DRAFT_INPUT_DEFAULTS = {
    "wizard_grid_type": DEFAULT_GRID_TYPE,
    "wizard_cell_size": DEFAULT_CELL_SIZE_KM,
    "wizard_dispersal_default": DEFAULT_DISPERSAL_RATE,
    "wizard_gravity": DEFAULT_GRAVITY,
}


def draft_choices(draft: dict) -> dict:
    """A loaded draft's choices, by the id of the input that holds each.

    Only those the draft has: a grid type the wizard does not know and a
    number the draft left empty stay as the page has them.
    """
    chosen = {}
    if draft.get("grid_type") in {"regular", "hexagonal"}:
        chosen["wizard_grid_type"] = draft["grid_type"]
    for key, name in (
        ("cell_size_km", "wizard_cell_size"),
        ("dispersal_default", "wizard_dispersal_default"),
        ("gravity_strength", "wizard_gravity"),
    ):
        if draft.get(key) is not None:
            number = float(draft[key])
            # a whole number as one: the cell-size field would show "12.0"
            chosen[name] = int(number) if number.is_integer() else number
    return chosen


def _step2_configure_grid_ui(
    grid_type: str = DEFAULT_GRID_TYPE, cell_size: float = DEFAULT_CELL_SIZE_KM
):
    return ui.card(
        ui.card_header("Step 2: Configure Grid"),
        ui.input_radio_buttons(
            "wizard_grid_type",
            "Grid Type",
            choices={"regular": "Regular Rectangular", "hexagonal": "Hexagonal"},
            selected=grid_type,
        ),
        ui.input_numeric(
            "wizard_cell_size", "Cell Size (km)", value=cell_size, min=0.5, max=100
        ),
    )


def _step3_download_data_ui():
    return ui.card(
        ui.card_header("Step 3: Download Data"),
        ui.p("Download EMODnet seabed habitats and bathymetry for your study area."),
        ui.div(
            ui.input_action_button(
                "wizard_download", "Download Data", class_="btn-primary"
            ),
            ui.output_ui("btn_cancel_download_ui"),
        ),
        ui.output_ui("wizard_download_status"),
        ui.hr(),
        ui.p("Salinity (optional):"),
        ui.input_file(
            "wizard_salinity_file",
            "Upload salinity file (CSV or NetCDF)",
            accept=[".csv", ".nc", ".nc4"],
        ),
    )


def _step4_review_habitats_ui():
    return ui.card(
        ui.card_header("Step 4: Review Habitats"),
        ui.p("Review EUNIS habitat types assigned to each grid patch."),
        ui.output_ui("wizard_habitat_map"),
        ui.output_ui("wizard_habitat_table"),
    )


def _step5_assign_preferences_ui(preset: str = DEFAULT_PRESET):
    return ui.card(
        ui.card_header("Step 5: Assign Habitat Preferences"),
        ui.input_select(
            "wizard_preset",
            "Quick Preset",
            choices={
                "none": "-- Manual --",
                "pelagic": "Pelagic",
                "demersal": "Demersal",
                "benthic": "Benthic",
                "auto": "Auto-suggest (biodata)",
            },
            selected=preset,
        ),
        ui.output_ui("wizard_preference_editor"),
    )


def _step6_set_dispersal_ui(
    dispersal_default: float = DEFAULT_DISPERSAL_RATE,
    gravity: float = DEFAULT_GRAVITY,
):
    return ui.card(
        ui.card_header("Step 6: Set Dispersal Parameters"),
        ui.input_slider(
            "wizard_dispersal_default",
            "Default Dispersal Rate (per year)",
            min=0.0,
            max=100.0,
            value=dispersal_default,
            step=0.5,
        ),
        ui.input_slider(
            "wizard_gravity",
            "Gravity Strength",
            min=0.0,
            max=1.0,
            value=gravity,
            step=0.05,
        ),
        ui.output_ui("wizard_dispersal_table"),
    )


def _step7_review_launch_ui():
    return ui.card(
        ui.card_header("Step 7: Review & Launch"),
        ui.output_ui("wizard_summary"),
        ui.input_action_button(
            "wizard_create",
            "Create Ecospace Model",
            class_="btn-success btn-lg",
        ),
    )
