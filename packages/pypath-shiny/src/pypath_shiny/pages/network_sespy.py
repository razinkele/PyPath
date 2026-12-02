"""Network analysis (SESPy) page: press interventions and loop strengths.

SESPy is not a dependency of PyPath. The page works on the balanced Ecopath
model and says how to install SESPy when it is missing. Numbers are impact
indices and signs, never a prediction of % change.
"""

import hashlib
import logging
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pypath.analysis.sespy_link import (
    SESPY_INSTALL,
    loop_strengths,
    press_intervention,
    sespy_available,
)
from shiny import Inputs, Outputs, Session, reactive, render, ui
from shiny.types import SilentException

try:
    from shinywidgets import output_widget, render_widget
except ImportError:  # pragma: no cover

    def output_widget(*args, **kwargs):
        kwargs.pop("fillable", None)
        return ui.output_plot(*args, **kwargs)

    def render_widget(func):
        return render.plot(func)


from pypath_shiny.config import UI
from pypath_shiny.pages.analysis import BALANCE_FIRST
from pypath_shiny.pages.utils import is_balanced_model
from pypath_shiny.services.cell_tables import as_cell_table
from pypath_shiny.services.page_theme import page_themed

logger = logging.getLogger(__name__)

PRESS_HELP = (
    "A linear, long-run screening of direct and indirect effects through the "
    "food web. In tests against Ecosim it agreed in sign for 55–100 % of "
    "groups; its numbers are an index, not a forecast of % change. Run Ecosim "
    "before any decision."
)
MULTI_SOURCE_HELP = (
    "Direct, indirect and total are sums of unit presses; the impact index "
    "reflects the changes you chose."
)
DEFAULT_PERCENT = 10.0
TOP_LOOPS = 50
LOOP_LENGTHS = ("2", "3", "4")
NOT_RENDERED = object()  # read() result for a box that is not on the page yet


def status_notice(model):
    """A notice for why the page cannot run yet, or None when it can."""
    if not sespy_available():
        return ui.div(
            ui.tags.i(class_="bi bi-info-circle me-2"),
            "This page needs SESPy 1.23.0 or newer, which is not installed. "
            "Install it with:",
            ui.tags.pre(SESPY_INSTALL, class_="mt-2 mb-0"),
            class_="alert alert-info",
        )
    if not is_balanced_model(model):
        return ui.div(
            ui.tags.i(class_="bi bi-info-circle me-2"),
            BALANCE_FIRST.format(what="the network analysis"),
            class_="alert alert-info",
            style="white-space: pre-line;",
        )
    return None


def press_table(model, percents: dict) -> pd.DataFrame:
    """The press result, sorted by |impact index|; *percents* are in % per source."""
    sources = {name: pct / 100.0 for name, pct in percents.items()}
    df = press_intervention(model, sources)
    order = df["impact_index"].abs().sort_values(ascending=False, kind="stable").index
    df = df.loc[order]
    df.index.name = "Group"
    return df.reset_index()


def safe_press(model, percents: dict):
    """``(table, None)``, or ``(None, message)`` when SESPy rejects the input."""
    try:
        return press_table(model, percents), None
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.debug("press intervention refused: %s", exc)
        return None, str(exc)


def press_figure(table: pd.DataFrame) -> go.Figure:
    """Bar chart of the impact index, the largest effect on top."""
    shown = table.iloc[::-1]  # plotly draws the first row at the bottom
    colours = ["#3b82f6" if v >= 0 else "#ef4444" for v in shown["impact_index"]]
    fig = go.Figure(
        go.Bar(
            x=shown["impact_index"],
            y=shown["Group"],
            orientation="h",
            marker_color=colours,
        )
    )
    fig.update_layout(
        template="plotly_white",
        title="Impact index of the press",
        xaxis_title="Impact index (not a % change)",
        yaxis={"automargin": True},
        margin={"l": 10, "r": 10, "t": 40, "b": 40},
        height=max(300, 22 * len(shown) + 100),
    )
    return fig


def loops_view(model, max_length: int) -> dict:
    """What the loops panel shows for *model* at the chosen loop length."""
    res = loop_strengths(model, max_length=max_length)
    loops = res["loops"]
    top = loops.reindex(loops["net"].abs().sort_values(ascending=False).index)
    top = top.head(TOP_LOOPS).reset_index(drop=True)
    n = int(res["n_loops"])
    diag = res["diagnostics"]
    note = None
    if not diag.get("longer_loops_bounded", True):
        note = (
            f"Loops longer than {max_length} groups may carry as much strength "
            f"as these; the list is complete only up to {max_length}."
        )
    shown = len(top)
    summary = f"{n} loops of up to {max_length} groups" + (
        f"; the {shown} strongest are listed." if n > shown else "."
    )
    return {
        "top": top,
        "self_loops": res["self_loops"],
        "n_loops": n,
        "diagnostics": diag,
        "note": note,
        "summary": summary,
    }


def safe_loops(model, max_length: int) -> dict:
    """``loops_view``, or ``{"error": message}`` when SESPy rejects the model."""
    try:
        return loops_view(model, max_length)
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.debug("loop strengths refused: %s", exc)
        return {"error": str(exc)}


def network_sespy_ui():
    """Network analysis (SESPy) page UI."""
    return ui.div(
        ui.h2("Network analysis (SESPy)", class_="mb-4"),
        ui.output_ui("sespy_status"),
        ui.navset_card_tab(
            ui.nav_panel(
                "Press intervention",
                ui.p(PRESS_HELP, class_="mt-3"),
                ui.output_ui("sespy_source_picker"),
                ui.output_ui("sespy_percent_inputs"),
                ui.output_ui("sespy_press_notes"),
                ui.output_ui("sespy_press_table"),
                output_widget(
                    "sespy_press_plot", height=UI.plot_height_large_px, fillable=True
                ),
            ),
            ui.nav_panel(
                "Loops",
                ui.layout_columns(
                    ui.input_radio_buttons(
                        "sespy_loop_length",
                        "Longest loop (groups)",
                        choices=list(LOOP_LENGTHS),
                        selected="3",
                        inline=True,
                    ),
                    col_widths=[6],
                ),
                ui.output_ui("sespy_loops_summary"),
                ui.h5("Strongest loops", class_="mt-3"),
                ui.output_ui("sespy_loops_table"),
                ui.h5("Self-loops", class_="mt-3"),
                ui.output_ui("sespy_self_loops_table"),
            ),
            full_screen=True,
        ),
    )


def _pct_id(name: str) -> str:
    """A stable input id for a group's % box, unique per full name."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()[:6]  # noqa: S324
    return f"sespy_pct_{slug}_{digest}"


def collect_percents(names, picked, read):
    """Chosen sources' percents, and the chosen sources left without one.

    *read(name)* gives the number in that group's box, or None (empty) or
    ``NOT_RENDERED`` (no such box yet) when there is none. Both results are in model order.
    """
    percents, empty = {}, []
    for name in names:
        if name not in picked:
            continue
        value = read(name)
        if value is None or value is NOT_RENDERED:
            empty.append(name)
        else:
            percents[name] = float(value)
    return percents, empty


def box_values(names, picked, read):
    """``(name, value)`` for each box to show: what is typed is kept.

    A source added since the last build starts at the default; a box the
    user emptied stays empty (None), so it stays excluded.
    """
    out = []
    for name in names:
        if name in picked:
            value = read(name)
            out.append((name, DEFAULT_PERCENT if value is NOT_RENDERED else value))
    return out


def network_sespy_server(
    input: Inputs,
    output: Outputs,
    session: Session,
    model_data: reactive.Value,
):
    """Network analysis (SESPy) page server logic."""

    @reactive.calc
    def usable_model():
        model = model_data.get()
        if status_notice(model) is not None:
            return None
        return model

    @render.ui
    def sespy_status():
        return status_notice(model_data.get())

    @render.ui
    def sespy_source_picker():
        model = usable_model()
        if model is None:
            return ui.div()
        names = [str(g) for g in model.Group]
        return ui.input_selectize(
            "sespy_sources",
            "Press on (groups and fleets)",
            choices=names,
            selected=names[-1] if names else None,
            multiple=True,
        )

    def read_percent(name):
        try:
            return getattr(input, _pct_id(name))()
        except SilentException:  # the box is not on the page yet
            return NOT_RENDERED

    def chosen_sources():
        """``(percent by source, sources with an empty box)``."""
        model = usable_model()
        if model is None:
            return {}, []
        picked = set(input.sespy_sources() or ())
        return collect_percents([str(g) for g in model.Group], picked, read_percent)

    @render.ui
    def sespy_percent_inputs():
        model = usable_model()
        if model is None:
            return ui.div()
        picked = set(input.sespy_sources() or ())
        with reactive.isolate():
            shown = box_values([str(g) for g in model.Group], picked, read_percent)
        boxes = [
            ui.input_numeric(_pct_id(name), f"{name}: press (%)", value=value, step=1)
            for name, value in shown
        ]
        return ui.layout_columns(*boxes, col_widths=[3] * len(boxes)) if boxes else None

    @reactive.calc
    def press_result():
        model = usable_model()
        if model is None:
            return None, None
        sources, empty = chosen_sources()
        if not sources and not empty:
            return None, "Choose at least one group or fleet to press."
        if not sources:
            return None, None  # the notes say which boxes are empty
        return safe_press(model, sources)

    @render.ui
    def sespy_press_notes():
        _, error = press_result()
        sources, empty = chosen_sources()
        parts = [
            ui.div(f"Enter a % for {name}", class_="alert alert-warning")
            for name in empty
        ]
        if error:
            parts.append(ui.div(error, class_="alert alert-warning"))
        if len(sources) > 1:
            parts.append(ui.p(MULTI_SOURCE_HELP, class_="text-muted"))
        return ui.div(*parts)

    @render.ui
    @as_cell_table(decimals=4)
    def sespy_press_table():
        table, _ = press_result()
        if table is None:
            return pd.DataFrame({"Message": ["No press result yet"]})
        return table

    @render_widget
    @page_themed(input)
    def sespy_press_plot():
        table, _ = press_result()
        if table is None:
            fig = go.Figure()
            fig.update_layout(template="plotly_white")
            return fig
        return press_figure(table)

    @reactive.calc
    def loops_result():
        model = usable_model()
        if model is None:
            return None
        return safe_loops(model, int(input.sespy_loop_length()))

    @render.ui
    def sespy_loops_summary():
        view = loops_result()
        if view is None:
            return ui.div()
        if "error" in view:
            return ui.div(view["error"], class_="alert alert-warning")
        parts = [ui.p(view["summary"])]
        if view["note"]:
            parts.append(ui.div(view["note"], class_="alert alert-warning"))
        return ui.div(*parts)

    @render.ui
    @as_cell_table(decimals=4)
    def sespy_loops_table():
        view = loops_result()
        if view is None or "error" in view:
            return pd.DataFrame({"Message": ["No loops available"]})
        return view["top"]

    @render.ui
    @as_cell_table(decimals=4)
    def sespy_self_loops_table():
        view = loops_result()
        if view is None or "error" in view:
            return pd.DataFrame({"Message": ["No loops available"]})
        if view["self_loops"].empty:
            return pd.DataFrame({"Message": ["No self-loops"]})
        return view["self_loops"]
