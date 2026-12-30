"""
PyPath - Shiny for Python Dashboard Application

A web-based frontend for the PyPath ecosystem modeling package,
implementing Ecopath mass-balance and Ecosim dynamic simulation.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

try:
    import shinyswatch
except Exception:
    # Provide a minimal shim so app can run without shinyswatch installed.
    class _NoShinyswatch:
        class theme:
            flatly = None

        @staticmethod
        def theme_picker_server():
            return None

        @staticmethod
        def theme_picker_ui():
            # Lazy import so tests without Shiny can continue to import app
            try:
                from shiny import ui as _ui

                return _ui.tags.div("Theme picker unavailable")
            except Exception:
                return "Theme picker unavailable"

    shinyswatch = _NoShinyswatch()

from shiny import App, Inputs, Outputs, Session, reactive, ui
from shiny_deckgl import head_includes

from pypath_shiny.logger import configure_logging

# A server imports this module and never calls main(), so what the pages,
# the services and the library log gets its handler here, before the pages
# are imported. main() adds the log file.
configure_logging(to_file=False)
logger = logging.getLogger("pypath_app")

# App directory for static assets
APP_DIR = Path(__file__).parent

# Configuration imports
from pypath import get_health_status  # noqa: E402

from pypath_shiny import __version__  # noqa: E402
from pypath_shiny.components import nav_label, theme_toggle_button  # noqa: E402
from pypath_shiny.config import CHANGELOG_URL, UI  # noqa: E402

# Import page modules - organized by category
from pypath_shiny.pages import (  # noqa: E402
    about,
    analysis,
    data_import,
    diet_rewiring_demo,
    ecopath,
    ecosim,
    ecospace,
    ecospace_wizard,
    feedback,
    forcing_demo,
    home,
    ibm,
    multistanza,
    network_sespy,
    optimization_demo,
    prebalance,
    results,
    tutorial,
)


def _icon_label(icon_class: str, text: str) -> ui.TagList:
    """Create a nav label with a Bootstrap Icon and text."""
    return nav_label(icon_class, text)


# App UI with left sidebar pill list navigation
app_ui = ui.page_fluid(
    # deck.gl + MapLibre for the Ecospace maps; must sit in the static page
    # so the scripts are in <head> before any map is bound.
    head_includes(),
    # Typography, icons, and custom styles
    ui.head_content(
        ui.tags.meta(
            name="viewport",
            content="width=device-width, initial-scale=1, viewport-fit=cover",
        ),
        # The tab icon. Relative, so it resolves under the app's own path
        # (/pypath/); without it browsers ask the server root for
        # /favicon.ico and get a 404.
        ui.tags.link(rel="icon", type="image/svg+xml", href="icon_no_text.svg"),
        ui.tags.link(
            rel="stylesheet",
            href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Lora:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Outfit:wght@300;400;500;600;700&display=swap",
        ),
        ui.tags.link(
            rel="stylesheet",
            href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css",
        ),
        ui.tags.script(
            """
            (function() {
              const storageKey = 'pypath-theme';
              const applyTheme = function(darkMode) {
                const root = document.documentElement;
                const label = document.getElementById('theme_toggle_label');
                const button = document.getElementById('theme_toggle_button');
                root.setAttribute('data-bs-theme', darkMode ? 'dark' : 'light');
                const nextLabel = darkMode ? 'Light mode' : 'Dark mode';
                const nextIcon = darkMode ? 'bi-sun-fill' : 'bi-moon-fill';
                if (label) {
                  label.textContent = nextLabel;
                }
                if (button) {
                  button.setAttribute('aria-pressed', String(darkMode));
                  const icon = button.querySelector('.bi');
                  if (icon) {
                    icon.className = 'bi ' + nextIcon + ' me-1';
                  }
                }
                localStorage.setItem(storageKey, darkMode ? 'dark' : 'light');
                // Tell the server, so charts are drawn for the theme
                // (services/page_theme.py). Before the session starts there
                // is nothing to tell; the handler below does it then.
                if (window.Shiny && Shiny.setInputValue && Shiny.shinyapp
                    && Shiny.shinyapp.isConnected && Shiny.shinyapp.isConnected()) {
                  Shiny.setInputValue('pypath_theme', darkMode ? 'dark' : 'light');
                }
              };
              const savedTheme = localStorage.getItem(storageKey);
              const preferredDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
              const startDark = savedTheme ? savedTheme === 'dark' : preferredDark;
              applyTheme(startDark);
              // This runs in <head>, before the header's button exists:
              // set its label and icon again once the page is parsed.
              document.addEventListener('DOMContentLoaded', function() {
                applyTheme(startDark);
              });
              document.addEventListener('click', function(event) {
                const button = event.target.closest('[data-theme-toggle="true"]');
                if (!button) return;
                const isDark = document.documentElement.getAttribute('data-bs-theme') !== 'dark';
                applyTheme(isDark);
              });
            })();
            """
        ),
        # Collapsible side menu: a class on <html>, remembered per browser.
        ui.tags.script(
            """
            (function() {
              const key = 'pypath-nav-collapsed';
              const apply = function(collapsed) {
                document.documentElement.classList.toggle('nav-collapsed', collapsed);
                const b = document.getElementById('nav_collapse_toggle');
                if (b) b.setAttribute('aria-pressed', String(collapsed));
                try { localStorage.setItem(key, collapsed ? '1' : '0'); } catch (e) {}
                // Maps and plots size to their box: tell them it changed.
                window.dispatchEvent(new Event('resize'));
              };
              let saved = false;
              try { saved = localStorage.getItem(key) === '1'; } catch (e) {}
              document.documentElement.classList.toggle('nav-collapsed', saved);
              document.addEventListener('DOMContentLoaded', function() {
                const b = document.getElementById('nav_collapse_toggle');
                if (b) b.setAttribute('aria-pressed', String(saved));
              });
              window.pypathToggleNav = function() {
                apply(!document.documentElement.classList.contains('nav-collapsed'));
              };
            })();
            """
        ),
        # Flatly Bootswatch theme applied via a plain stylesheet link.
        # Passing a shinyswatch ShinyswatchTheme object to page_fluid(theme=...)
        # crashes under Shiny Server SockJSAdapter ("Invalid type for attribute"),
        # so we load the theme CSS directly for cross-version robustness.
        ui.tags.link(
            rel="stylesheet",
            href="https://cdn.jsdelivr.net/npm/bootswatch@5.3.3/dist/flatly/bootstrap.min.css",
        ),
        ui.tags.link(rel="stylesheet", href="custom.css"),
        # A tooltip on every table cell (services/cell_tables.py).
        ui.tags.script(src="cell-tips.js", defer=""),
        # Browser info for feedback reports. Send it on 'shiny:sessioninitialized':
        # at window 'load' Shiny.setInputValue may not exist yet (it threw
        # "Shiny.setInputValue is not a function" on a cold page load), and on
        # shiny:connected the server rejects it before the session starts
        # (ProtocolError, which ends the session).
        ui.tags.script(
            "jQuery(document).on('shiny:sessioninitialized', function(){"
            "Shiny.setInputValue('fb_browser_info', navigator.userAgent, {priority: 'event'});"
            "Shiny.setInputValue('pypath_theme',"
            " document.documentElement.getAttribute('data-bs-theme') === 'dark'"
            " ? 'dark' : 'light');"
            "});"
        ),
        ui.tags.style(f"""
            /* Make Group column wider in DataGrids */
            .shiny-data-grid td:first-child,
            .shiny-data-grid th:first-child {{
                min-width: {UI.table_col_min_width_px} !important;
                max-width: {UI.table_col_max_width_px} !important;
            }}
            /* Style for numeric columns */
            .shiny-data-grid td:not(:first-child) {{
                text-align: right;
                font-family: monospace;
            }}
        """),
    ),
    # Top bar: branding + quick links
    ui.div(
        ui.div(
            ui.tags.button(
                ui.tags.i(class_="bi bi-layout-sidebar"),
                type="button",
                id="nav_collapse_toggle",
                class_="btn btn-sm nav-collapse-btn",
                title="Hide or show the menu",
                aria_label="Hide or show the side menu",
                aria_pressed="false",
                onclick="window.pypathToggleNav && window.pypathToggleNav();",
            ),
            ui.tags.img(
                src="icon.svg",
                height=UI.icon_height_px,
                style="margin-right: 10px; vertical-align: middle;",
            ),
            ui.tags.span("PyPath", class_="brand-name"),
            class_="pypath-brand",
        ),
        ui.div(
            ui.tags.span(f"v{__version__}", class_="topbar-version"),
            theme_toggle_button(),
            ui.input_action_button(
                "btn_topbar_about",
                ui.TagList(ui.tags.i(class_="bi bi-info-circle me-1"), "About"),
                class_="btn btn-outline-primary btn-sm topbar-btn",
                aria_label="Open PyPath information panel",
            ),
            ui.tags.a(
                ui.TagList(
                    ui.tags.i(class_="bi bi-journal-text me-1"),
                    "Changelog",
                ),
                href=CHANGELOG_URL,
                target="_blank",
                rel="noopener noreferrer",
                class_="btn btn-outline-secondary btn-sm topbar-btn",
            ),
            class_="topbar-actions",
        ),
        class_="pypath-topbar mb-1",
    ),
    # Main navigation — left sidebar pill list
    ui.navset_pill_list(
        # Core workflow pages
        ui.nav_panel(
            _icon_label("bi-house-fill", "Home"), home.home_ui(), value="Home"
        ),
        ui.nav_panel(
            _icon_label("bi-mortarboard-fill", "Tutorial"),
            tutorial.tutorial_ui(),
            value="Tutorial",
        ),
        ui.nav_panel(
            _icon_label("bi-download", "Data Import"),
            data_import.import_ui(),
            value="Data Import",
        ),
        ui.nav_panel(
            _icon_label("bi-gear", "Ecopath Model"),
            ecopath.ecopath_ui(),
            value="Ecopath Model",
        ),
        ui.nav_panel(
            _icon_label("bi-clipboard-check", "Pre-Balance"),
            prebalance.prebalance_ui(),
            value="Pre-Balance",
        ),
        ui.nav_panel(
            _icon_label("bi-graph-up", "Ecosim"), ecosim.ecosim_ui(), value="Ecosim"
        ),
        # Advanced features (collapsible group)
        ui.nav_menu(
            _icon_label("bi-stars", "Advanced"),
            ui.nav_panel(
                _icon_label("bi-globe-americas", "Ecospace"),
                ecospace.ecospace_ui(),
                value="Ecospace",
            ),
            ui.nav_panel(
                _icon_label("bi-magic", "Ecospace Wizard"),
                ecospace_wizard.ecospace_wizard_ui(),
                value="Ecospace Wizard",
            ),
            ui.nav_panel(
                _icon_label("bi-layers", "Multi-Stanza"),
                multistanza.multistanza_ui(),
                value="Multi-Stanza",
            ),
            ui.nav_panel(
                _icon_label("bi-lightning", "Forcing"),
                forcing_demo.forcing_demo_ui(),
                value="Forcing",
            ),
            ui.nav_panel(
                _icon_label("bi-arrow-repeat", "Prey Switching"),
                diet_rewiring_demo.diet_rewiring_demo_ui(),
                value="Diet Rewiring",
            ),
            ui.nav_panel(
                _icon_label("bi-bullseye", "Optimization"),
                optimization_demo.optimization_demo_ui(),
                value="Optimization",
            ),
            ui.nav_panel(
                _icon_label("bi-cpu", "Individual-Based Model"),
                ibm.ibm_ui(),
                value="Individual-Based Model",
            ),
        ),
        # Output pages
        ui.nav_panel(
            _icon_label("bi-bar-chart-line", "Analysis"),
            analysis.analysis_ui(),
            value="Analysis",
        ),
        ui.nav_panel(
            _icon_label("bi-diagram-3", "Network (SESPy)"),
            network_sespy.network_sespy_ui(),
            value="Network (SESPy)",
        ),
        ui.nav_panel(
            _icon_label("bi-file-earmark-text", "Results"),
            results.results_ui(),
            value="Results",
        ),
        ui.nav_panel(
            _icon_label("bi-info-circle", "About"), about.about_ui(), value="About"
        ),
        ui.nav_panel(
            _icon_label("bi-chat-dots", "Feedback"),
            feedback.feedback_ui(),
            value="Feedback",
        ),
        ui.nav_control(
            ui.tags.a(
                ui.TagList(
                    ui.tags.i(
                        class_="bi bi-book",
                        style="margin-right: 8px;",
                    ),
                    "API Documentation",
                ),
                href="https://razinkele.github.io/PyPath/",
                target="_blank",
                class_="btn btn-link text-start w-100 p-2",
                style="text-decoration: none;",
                aria_label="Open API documentation in a new tab",
            ),
        ),
        ui.nav_control(
            ui.input_action_button(
                "btn_feedback",
                _icon_label("bi-chat-left-dots-fill", "Send Feedback"),
                aria_label="Send feedback about the PyPath app",
                class_="btn btn-link text-start w-100 p-2",
                onclick="Shiny.setInputValue('feedback_open', Math.random()); return false;",
            ),
        ),
        ui.nav_control(
            ui.input_action_button(
                "btn_settings",
                _icon_label("bi-gear-fill", "Settings"),
                class_="btn btn-link text-start w-100 p-2",
            ),
        ),
        id="main_nav",
        widths=UI.nav_sidebar_widths,
        well=True,
    ),
    # Footer
    ui.div(
        ui.tags.hr(),
        ui.tags.p(
            f"PyPath \u00a9 {datetime.now().year} | ",
            ui.tags.a(
                "Documentation",
                href="https://github.com/razinkele/PyPath",
            ),
            " | ",
            ui.tags.a(
                "Report Issue",
                href="https://github.com/razinkele/PyPath/issues",
            ),
            class_="text-center",
        ),
        class_="pypath-footer",
    ),
)


def server(input: Inputs, output: Outputs, session: Session):
    """Main server function.

    Data Flow Architecture:
    ======================

    This application uses a centralized reactive state management pattern:

    1. Primary Reactive State:
       - model_data: Contains RpathParams objects (Ecopath model parameters)
       - sim_results: Contains Ecosim simulation results

    2. State Updates:
       - Data Import page -> sets model_data (from CSV/database)
       - Ecopath page -> modifies model_data (balancing, adjustments)
       - Ecosim page -> reads model_data, sets sim_results
       - Analysis/Results pages -> read model_data and sim_results

    3. SharedData Pattern:
       - Provides structured access for advanced features
       - References (not duplicates) primary reactive values
       - Automatically syncs model_data to params for advanced features

    4. Page Communication:
       - All pages receive references to reactive values
       - Changes propagate automatically via Shiny's reactive system
       - Pages use reactive.effect to respond to state changes
    """

    # Enable theme picker (only when available)
    if hasattr(shinyswatch, "theme_picker_server") and callable(
        shinyswatch.theme_picker_server
    ):
        try:
            shinyswatch.theme_picker_server()
        except Exception:
            # Degrade gracefully if the theme picker cannot be initialized
            logger.debug(
                "shinyswatch.theme_picker_server failed to initialize", exc_info=True
            )

    # Show settings modal when settings button clicked
    @reactive.effect
    @reactive.event(input.btn_settings)
    def show_settings_modal():
        m = ui.modal(
            ui.h5("Theme Selection", class_="mb-3"),
            shinyswatch.theme_picker_ui(),
            title="Settings",
            easy_close=True,
            footer=ui.modal_button("Close"),
            size="m",
        )
        ui.modal_show(m)

    @reactive.effect
    @reactive.event(input.btn_topbar_about)
    def goto_about_from_topbar():
        ui.update_navset("main_nav", selected="About")

    # Primary reactive state (shared across all pages)
    model_data = reactive.Value(None)  # RpathParams: Ecopath model parameters
    sim_results = reactive.Value(None)  # Dict: Ecosim simulation results
    sim_scenario = reactive.Value(None)  # RsimScenario: shared Ecosim scenario
    # dict: the record (path, groups, Ecosim scenarios) of the EwE database
    # whose import was last shown in the preview, or of an example opened since
    ewe_source = reactive.Value(None)
    # True only while the Ecopath page's re-balance is publishing its model, so
    # the Ecosim page can tell a re-balance from any other model change
    rebalance_mark = reactive.Value(False)
    # RpathParams another page opened for the Ecopath page to adopt and
    # balance in one step (the Ecosim page's example picker)
    balance_request = reactive.Value(None)
    # BalancedFrom: the balanced model and the stanza tables of the parameters
    # it was solved from. The balanced model holds none, and a scenario built
    # from it alone loses the multi-stanza age structure
    balanced_from = reactive.Value(None)

    # Create shared data object for pages that need structured access
    class SharedData:
        """Container providing structured access to shared reactive state.

        This class consolidates access to reactive values for pages that need
        structured access. It directly exposes reactive values as attributes,
        following Shiny's reactive pattern where values are accessed via () calls.

        Attributes:
            model_data: Reactive value for model data (shared with core pages)
            sim_results: Reactive value for simulation results (shared with core pages)
            params: Reactive value for model parameters (for advanced features)
        """

        def __init__(
            self, model_data_ref: reactive.Value, sim_results_ref: reactive.Value
        ):
            # Reference the primary reactive values (no duplication)
            self.model_data = model_data_ref
            self.sim_results = sim_results_ref
            # Additional reactive value for pages expecting params structure
            self.params = reactive.Value(None)
            # EcospaceParams built by the Ecospace Wizard, read by the
            # Ecospace page.
            self.ecospace_params = reactive.Value(None)

    shared_data = SharedData(model_data, sim_results)

    # Sync model_data to shared_data.params for pages expecting params
    @reactive.effect
    def sync_model_data():
        """Synchronize model_data to shared_data.params for advanced features."""
        data = model_data()
        if data is not None:
            shared_data.params.set(data)

    # Initialize page servers with error handling
    server_modules = [
        (
            "Home",
            lambda: home.home_server(
                input,
                output,
                session,
                model_data,
                ewe_source=ewe_source,
                sim_results=sim_results,
            ),
        ),
        (
            "Data Import",
            lambda: data_import.import_server(
                input, output, session, model_data, ewe_source=ewe_source
            ),
        ),
        (
            "Ecopath",
            lambda: ecopath.ecopath_server(
                input,
                output,
                session,
                model_data,
                rebalance_mark=rebalance_mark,
                balance_request=balance_request,
                balanced_from=balanced_from,
            ),
        ),
        (
            "Pre-Balance Diagnostics",
            lambda: prebalance.prebalance_server(input, output, session, model_data),
        ),
        (
            "Ecosim",
            lambda: ecosim.ecosim_server(
                input,
                output,
                session,
                model_data,
                sim_results,
                sim_scenario,
                ewe_source=ewe_source,
                rebalance_mark=rebalance_mark,
                balance_request=balance_request,
                balanced_from=balanced_from,
            ),
        ),
        (
            "Ecospace",
            lambda: ecospace.ecospace_server(
                input,
                output,
                session,
                model_data,
                sim_results,
                sim_scenario,
                shared_data.ecospace_params,
                ewe_source=ewe_source,
            ),
        ),
        (
            "Ecospace Wizard",
            lambda: ecospace_wizard.ecospace_wizard_server(
                input, output, session, shared_data
            ),
        ),
        (
            "Multi-Stanza",
            lambda: multistanza.multistanza_server(input, output, session, shared_data),
        ),
        (
            "Forcing Demo",
            lambda: forcing_demo.forcing_demo_server(input, output, session),
        ),
        (
            "Diet Rewiring Demo",
            lambda: diet_rewiring_demo.diet_rewiring_demo_server(
                input, output, session
            ),
        ),
        (
            "Optimization Demo",
            lambda: optimization_demo.optimization_demo_server(input, output, session),
        ),
        (
            "IBM",
            lambda: ibm.ibm_server(
                input, output, session, model_data, sim_results, sim_scenario
            ),
        ),
        (
            "Analysis",
            lambda: analysis.analysis_server(
                input, output, session, model_data, sim_results
            ),
        ),
        (
            "Network (SESPy)",
            lambda: network_sespy.network_sespy_server(
                input, output, session, model_data
            ),
        ),
        (
            "Results",
            lambda: results.results_server(
                input, output, session, model_data, sim_results
            ),
        ),
        ("About", lambda: about.about_server(input, output, session)),
        (
            "Feedback",
            lambda: feedback.feedback_server(
                input, output, session, current_page=lambda: input.main_nav()
            ),
        ),
        ("Tutorial", lambda: tutorial.tutorial_server(input, output, session)),
    ]

    # Initialize all server modules with error handling
    for page_name, server_init in server_modules:
        try:
            server_init()
        except Exception as e:
            logger.error(
                "Failed to initialize %s server: %s", page_name, e, exc_info=True
            )


def main():
    """Launch the PyPath Shiny application."""
    import os

    import uvicorn

    configure_logging()  # as on import, and with the log file

    # Disable reload in production; enable only in development
    # reload=True causes all active clients to disconnect on code changes
    reload = os.getenv("PYPATH_DEV", "").lower() in ("1", "true", "yes")

    uvicorn.run(
        "pypath_shiny.app:app",
        host="0.0.0.0",
        port=8000,
        reload=reload,
        # Increase timeouts for long-running operations
        timeout_keep_alive=65,  # WebSocket keep-alive (must be > client timeout)
    )


# Create the base Shiny ASGI app
shiny_app = App(app_ui, server, static_assets=APP_DIR / "static")

HEALTH_PATHS = {
    "/api/health",
    "/api/health/",
    "/pypath/api/health",
    "/pypath/api/health/",
}


def _normalized_path(value: str) -> str:
    """Normalize URL path shapes for proxy-safe matching."""
    path = (value or "").split("?", 1)[0].strip()
    if not path:
        return ""
    if not path.startswith("/"):
        path = f"/{path}"
    while "//" in path:
        path = path.replace("//", "/")
    return path


def _request_path_candidates(scope: dict) -> set[str]:
    """Collect path candidates from ASGI scope and common proxy headers."""
    candidates: set[str] = set()

    path = _normalized_path(scope.get("path", ""))
    if path:
        candidates.add(path)

    raw_path = scope.get("raw_path")
    if isinstance(raw_path, (bytes, bytearray)):
        decoded_raw = _normalized_path(raw_path.decode("latin1", errors="ignore"))
        if decoded_raw:
            candidates.add(decoded_raw)

    root_path = _normalized_path(scope.get("root_path", ""))
    if root_path and path:
        joined = _normalized_path(f"{root_path.rstrip('/')}/{path.lstrip('/')}")
        if joined:
            candidates.add(joined)

    header_paths = {
        "x-original-uri",
        "x-forwarded-uri",
        "x-rewrite-url",
        "x-request-uri",
        "x-path-info",
        "x-script-name",
        "x-forwarded-prefix",
    }
    for header_name, header_value in scope.get("headers", []):
        key = header_name.decode("latin1", errors="ignore").lower()
        if key in header_paths:
            candidate = _normalized_path(header_value.decode("latin1", errors="ignore"))
            if candidate:
                candidates.add(candidate)

    return candidates


def _is_health_request(path_candidates: set[str]) -> bool:
    """Return True when any candidate path resolves to the health endpoint."""
    for candidate in path_candidates:
        if candidate in HEALTH_PATHS:
            return True
        stripped = candidate.rstrip("/")
        if stripped.endswith("/api/health"):
            return True
    return False


async def app(scope, receive, send):
    """ASGI app wrapper with a lightweight health-check endpoint."""
    if scope.get("type") == "http":
        method = (scope.get("method") or "GET").upper()
        path_candidates = _request_path_candidates(scope)
        if method in {"GET", "HEAD"} and _is_health_request(path_candidates):
            payload_obj = get_health_status()
            payload = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")
            body = b"" if method == "HEAD" else payload
            headers = [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"cache-control", b"no-store"),
                (b"content-length", str(len(body)).encode("ascii")),
            ]
            await send(
                {"type": "http.response.start", "status": 200, "headers": headers}
            )
            await send({"type": "http.response.body", "body": body, "more_body": False})
            return

    await shiny_app(scope, receive, send)
