"""Analysis page module - Network analysis, indicators, and advanced plots."""

import io

import matplotlib
import numpy as np
import pandas as pd
from shiny import Inputs, Outputs, Session, reactive, render, ui

try:
    from shinywidgets import output_widget, render_widget
except ImportError:  # pragma: no cover

    def output_widget(*args, **kwargs):
        kwargs.pop("fillable", None)  # output_plot has no fillable
        return ui.output_plot(*args, **kwargs)

    def render_widget(func):
        return render.plot(func)


# Set non-interactive backend before importing pyplot.
# This must happen before any matplotlib.pyplot import.
matplotlib.use("Agg")
# Import centralized config
import logging

import matplotlib.pyplot as plt

# pypath imports (path setup handled by app/__init__.py)
from pypath.core.analysis import (
    calculate_network_indices,
    check_ecopath_balance,
    export_ecopath_to_dataframe,
    keystoneness_index,
    mixed_trophic_impacts,
)
from pypath.core.indicators import (
    FlowAnalysis,
    SystemMaturityIndices,
    flow_analysis,
    system_maturity,
)
from pypath.core.plotting import (
    plot_foodweb,
    plot_trophic_spectrum,
)

from pypath_shiny.components import download_icon
from pypath_shiny.config import UI
from pypath_shiny.pages.utils import (
    diet_matrix_labels,
    is_balanced_model,
    living_biomass_sum,
)
from pypath_shiny.services.cell_tables import as_cell_table
from pypath_shiny.services.page_theme import page_themed
from pypath_shiny.services.plotly_viz import (
    build_ee_figure,
    build_keystoneness_figure,
    build_mti_heatmap,
)

logger = logging.getLogger(__name__)

#: Shown where a plot would be while the model is not balanced. Models opened
#: from the Home page or imported arrive unbalanced.
BALANCE_FIRST = (
    "The model is not balanced yet.\n"
    "Click Balance Model on the Ecopath Model page to see {what}."
)


def message_figure(message: str):
    """A plot area that says why it holds no plot.

    An empty plot area gives no reason for being empty. The figure is drawn
    light, like the plots themselves: the stylesheet turns image outputs dark
    with the page. The page sizes the figure to its place before saving it,
    so the text wraps to whatever width that is (a card, a phone).
    """
    fig, ax = plt.subplots()
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        color="#475569",  # --pp-text-secondary
        fontsize=12,
        wrap=True,
    )
    ax.axis("off")
    return fig


def foodweb_figure(model):
    """The food web of a balanced model, or a message in its place."""
    if model is None:
        return message_figure(BALANCE_FIRST.format(what="the food web"))
    try:
        return plot_foodweb(model)
    except Exception as e:
        return message_figure(f"Could not plot food web:\n{str(e)[:50]}")


def trophic_spectrum_figure(model, metric: str):
    """The trophic spectrum of a balanced model, or a message in its place."""
    if model is None:
        return message_figure(BALANCE_FIRST.format(what="the trophic spectrum"))
    try:
        return plot_trophic_spectrum(model, by=metric)
    except Exception as e:
        return message_figure(f"Could not plot spectrum:\n{str(e)[:50]}")


#: Shown in place of an index the model's flows do not define.
NOT_DEFINED = "\u2014"


def _is_number(value) -> bool:
    return value is not None and np.isfinite(value)


def diet_matrix_frame(model) -> pd.DataFrame:
    """A balanced model's diet matrix: prey in rows, predators in columns.

    Rows are the living and detritus groups (fleets and Import left out),
    columns the living groups, both picked by type: Ecopath keeps the
    model's group order, so the first ``NUM_LIVING`` groups need not be the
    living ones.
    """
    prey_names, pred_names = diet_matrix_labels(model)
    types = np.asarray(model.type, dtype=float)[: len(prey_names) - 1]
    rows = [i for i, t in enumerate(types) if t < 3]
    dc = np.asarray(model.DC, dtype=float)
    return pd.DataFrame(
        dc[rows, : len(pred_names)],
        index=[prey_names[i] for i in rows],
        columns=pred_names,
    )


def living_biomass(model) -> float:
    """Biomass of the living groups, detritus left out.

    The biomass EwE divides by its total system throughput (its "Total
    biomass (excluding detritus)"); ``NetworkIndices.total_biomass`` counts
    the detritus pools too. Picked by type, as Ecopath keeps the model's
    group order.
    """
    return living_biomass_sum(model.Biomass, model.type)


def ewe_statistics_rows(
    sm: SystemMaturityIndices | None,
) -> list[tuple[str, str]]:
    """EwE's total system throughput and biomass / throughput, formatted.

    The values of EwE's Ecopath Statistics (consumption + exports + flows to
    detritus + respiration; biomass without detritus), which the core checks
    against EwE. ``sm`` is None when they could not be calculated: each row
    then shows a dash with the reason, as does a ratio without throughput.
    """
    tst_label = "Total system throughput (EwE)"
    ratio_label = "Living biomass / total throughput (EwE)"
    if sm is None:
        failed = f"{NOT_DEFINED} (could not be calculated)"
        return [(tst_label, failed), (ratio_label, failed)]
    ratio = sm.b_tst_ratio
    return [
        (tst_label, f"{sm.total_system_throughput:.3f} t/km\u00b2/yr"),
        (
            ratio_label,
            f"{ratio:.4f} yr"
            if _is_number(ratio)
            else f"{NOT_DEFINED} (no throughput)",
        ),
    ]


def cycling_index_rows(fa: FlowAnalysis) -> list[tuple[str, str]]:
    """Label and formatted value of each cycling and indirect-flow index.

    The path length and the realized ratio need the model's imports, and
    the cycling decomposition and the ratios the integral flow matrix: an
    index left undefined shows a dash with the reason, never "nan" or a
    zero that was never computed.
    """
    no_imports = f"{NOT_DEFINED} (no imports)"
    undefined = f"{NOT_DEFINED} (not defined for these flows)"
    no_cycling = not fa.integral_matrix_defined
    has_imports = _is_number(fa.average_path_length)
    unit = "t/km\u00b2/yr"

    def flow(value, needs_inverse=False):
        if needs_inverse and no_cycling:
            return undefined
        return f"{value:.3f} {unit}"

    def ratio(value, reason):
        return f"{value:.3f}" if _is_number(value) else reason

    fcib = fa.finn_cycling_index_all_flows
    if no_cycling or not _is_number(fcib):
        fcib_text = undefined
    else:
        fcib_text = f"{fcib * 100:.1f}%"
    return [
        ("Total throughflow", flow(fa.total_throughflow)),
        ("Cycled throughflow", flow(fa.total_cycled_throughflow, True)),
        ("Straight throughflow", flow(fa.total_straight_throughflow, True)),
        ("Finn cycling index, all flows (FCIb)", fcib_text),
        ("Average path length", ratio(fa.average_path_length, no_imports)),
        (
            "Indirect / direct flow, realized",
            ratio(
                fa.indirect_direct_ratio, no_imports if not has_imports else undefined
            ),
        ),
        (
            "Indirect / direct flow, output oriented",
            ratio(fa.indirect_direct_ratio_output, undefined),
        ),
        (
            "Indirect / direct flow, input oriented",
            ratio(fa.indirect_direct_ratio_input, undefined),
        ),
    ]


def cycled_throughflow_frame(fa: FlowAnalysis, groups) -> pd.DataFrame:
    """Each group's cycled throughflow and its share of the total.

    The flow matrix's internal compartments are the model's living and
    detritus groups in model order (the analysis refuses any other), so
    entry ``i`` belongs to ``groups[i]``. Groups that cycle nothing are
    left out; largest share first.
    """
    if not fa.integral_matrix_defined:
        return pd.DataFrame({"Message": ["The cycling is not defined for these flows"]})
    cycled = np.asarray(fa.node_cycled_throughflow, dtype=float)
    total = fa.total_cycled_throughflow
    if cycled.size == 0 or not total > 0:
        return pd.DataFrame({"Message": ["No throughflow cycles in this model"]})
    df = pd.DataFrame(
        {
            "Group": [str(g) for g in list(groups)[: cycled.size]],
            "Cycled throughflow": cycled,
            "Share (%)": cycled / total * 100,
        }
    )
    df = df[df["Cycled throughflow"] > 0]
    return df.sort_values("Cycled throughflow", ascending=False)


def analysis_ui():
    """Analysis page UI."""
    return ui.div(
        ui.h2("Ecosystem Analysis", class_="mb-4"),
        ui.navset_card_tab(
            # Network Analysis
            ui.nav_panel(
                "Network Analysis",
                ui.h4("Network Indices", class_="mt-3"),
                ui.p(
                    "Ecological network analysis indices following Ulanowicz methodology."
                ),
                ui.output_ui("network_status"),
                ui.layout_columns(
                    ui.card(
                        ui.card_header("System Indices"),
                        ui.card_body(
                            ui.output_ui("system_indices"),
                        ),
                    ),
                    ui.card(
                        ui.card_header("Flow Indices"),
                        ui.card_body(
                            ui.output_ui("flow_indices"),
                        ),
                    ),
                    col_widths=[UI.col_width_medium, UI.col_width_medium],
                ),
                ui.h5("Cycling and Indirect Flows", class_="mt-4"),
                ui.p(
                    "Finn's (1976) decomposition of the throughflow into cycled "
                    "and straight parts, and the ratio of indirect to direct "
                    "flow (Borrett & Lau 2014's enaR: realized for the model's "
                    "own imports, idealized for a unit input to every group). "
                    "Flows are those of the model's flow matrix, imports "
                    "included; FCIb divides the cycled throughflow by all of "
                    "them, not by either throughput in System Indices. Finn's cycling "
                    "index itself is in Flow Indices.",
                    class_="text-muted small",
                ),
                ui.output_ui("cycling_status"),
                ui.layout_columns(
                    ui.card(
                        ui.card_header("Cycling and Indirect Flow Indices"),
                        ui.card_body(
                            ui.output_ui("cycling_indices"),
                        ),
                    ),
                    ui.card(
                        ui.card_header("Cycled Throughflow by Group"),
                        ui.card_body(
                            ui.output_ui("cycled_throughflow_table"),
                        ),
                    ),
                    col_widths=[UI.col_width_medium, UI.col_width_medium],
                ),
                ui.h5("Food Web Structure", class_="mt-4"),
                ui.output_plot(
                    "analysis_foodweb_plot", height=UI.plot_height_medium_px
                ),
            ),
            # Trophic Analysis
            ui.nav_panel(
                "Trophic Analysis",
                ui.h4("Trophic Structure", class_="mt-3"),
                ui.output_ui("trophic_status"),
                ui.layout_columns(
                    ui.card(
                        ui.card_header("Trophic Level Summary"),
                        ui.card_body(
                            ui.output_ui("trophic_summary_table"),
                        ),
                    ),
                    ui.card(
                        ui.card_header("Trophic Spectrum"),
                        ui.card_body(
                            ui.input_select(
                                "spectrum_metric",
                                "Metric",
                                choices={
                                    "biomass": "Biomass",
                                    "production": "Production",
                                },
                            ),
                            ui.output_plot(
                                "trophic_spectrum_plot", height=UI.plot_height_small_px
                            ),
                        ),
                        full_screen=True,
                    ),
                    col_widths=[5, 7],
                ),
            ),
            # Mixed Trophic Impacts
            ui.nav_panel(
                "Trophic Impacts",
                ui.h4("Mixed Trophic Impacts (MTI)", class_="mt-3"),
                ui.p(
                    "MTI quantifies the direct and indirect effects of changes in one group's biomass "
                    "on all other groups. Positive values indicate positive impacts."
                ),
                ui.output_ui("mti_status"),
                output_widget(
                    "mti_heatmap_plot", height=UI.plot_height_large_px, fillable=True
                ),
                ui.tags.hr(),
                ui.h5("MTI Details"),
                ui.layout_columns(
                    ui.card(
                        ui.card_header("Top Positive Impacts"),
                        ui.card_body(
                            ui.output_ui("mti_positive_table"),
                        ),
                    ),
                    ui.card(
                        ui.card_header("Top Negative Impacts"),
                        ui.card_body(
                            ui.output_ui("mti_negative_table"),
                        ),
                    ),
                    col_widths=[UI.col_width_medium, UI.col_width_medium],
                ),
            ),
            # Keystoneness
            ui.nav_panel(
                "Keystoneness",
                ui.h4("Keystone Species Analysis", class_="mt-3"),
                ui.p(
                    "Keystoneness identifies species with disproportionately large ecological effects "
                    "relative to their biomass (Power et al. 1996). Index of Libralato et al. (2006), "
                    "EwE's KS1: log10 of a group's overall effect (from the mixed trophic impacts) "
                    "times one minus its share of the living biomass. Values are usually negative; "
                    "the highest rank first. Living groups only."
                ),
                ui.output_ui("keystone_status"),
                ui.layout_columns(
                    ui.card(
                        ui.card_header("Keystoneness by Group"),
                        ui.card_body(
                            ui.output_ui("keystoneness_table"),
                        ),
                    ),
                    ui.card(
                        ui.card_header("Keystoneness vs Biomass"),
                        ui.card_body(
                            output_widget(
                                "keystoneness_plot",
                                height=UI.plot_height_small_px,
                                fillable=True,
                            ),
                        ),
                        full_screen=True,
                    ),
                    col_widths=[5, 7],
                ),
            ),
            # Model Balance Check
            ui.nav_panel(
                "Balance Check",
                ui.h4("Ecopath Balance Diagnostics", class_="mt-3"),
                ui.p("Check mass balance status and identify potential issues."),
                ui.output_ui("analysis_balance_status"),
                ui.layout_columns(
                    ui.card(
                        ui.card_header("Balance Summary"),
                        ui.card_body(
                            ui.output_ui("balance_summary"),
                        ),
                    ),
                    ui.card(
                        ui.card_header("EE Values"),
                        ui.card_body(
                            # height grows with the number of groups (set by the figure)
                            output_widget("analysis_ee_plot"),
                        ),
                        full_screen=True,
                    ),
                    col_widths=[5, 7],
                ),
                ui.h5("Detailed Diagnostics", class_="mt-4"),
                ui.output_ui("balance_details_table"),
            ),
            # Model Export
            ui.nav_panel(
                "Export Data",
                ui.h4("Export Model Data", class_="mt-3"),
                ui.p("Export Ecopath model data to DataFrames for further analysis."),
                ui.output_ui("export_status"),
                ui.layout_columns(
                    ui.card(
                        ui.card_header("Basic Parameters"),
                        ui.card_body(
                            ui.output_ui("export_params_table"),
                        ),
                    ),
                    ui.card(
                        ui.card_header("Diet Matrix"),
                        ui.card_body(
                            ui.output_ui("export_diet_table"),
                        ),
                    ),
                    col_widths=[UI.col_width_medium, UI.col_width_medium],
                ),
                ui.tags.hr(),
                ui.download_button(
                    "download_model_data",
                    "Download All Data (CSV)",
                    icon=download_icon(),
                    class_="btn-primary",
                ),
            ),
            full_screen=True,
        ),
    )


def analysis_server(
    input: Inputs,
    output: Outputs,
    session: Session,
    model_data: reactive.Value,
    sim_results: reactive.Value,
):
    """Analysis page server logic."""

    # Reactive calculations
    @reactive.calc
    def get_balanced_model():
        """Get the balanced Rpath model if available."""
        data = model_data.get()
        if data is None:
            return None
        # Check if it's a balanced model (Rpath) or just params
        if is_balanced_model(data):
            return data
        return None

    @reactive.calc
    def get_network_indices():
        """Calculate network indices."""
        model = get_balanced_model()
        if model is None:
            return None
        try:
            return calculate_network_indices(model)
        except Exception as e:
            logger.error("Error calculating network indices: %s", e, exc_info=True)
            return None

    @reactive.calc
    def get_system_maturity():
        """EwE's Ecopath Statistics figures of the balanced model."""
        model = get_balanced_model()
        if model is None:
            return None
        try:
            return system_maturity(model)
        except Exception as e:
            logger.error("Error calculating EwE statistics: %s", e, exc_info=True)
            return None

    # Last calculation error, so status messages can distinguish "no balanced
    # model" from "the calculation failed".
    calc_error = reactive.Value(None)

    @reactive.calc
    def get_mti_matrix():
        """Calculate MTI matrix."""
        model = get_balanced_model()
        if model is None:
            return None
        try:
            return mixed_trophic_impacts(model)
        except Exception as e:
            logger.error("Error calculating MTI: %s", e, exc_info=True)
            calc_error.set(str(e))
            return None

    @reactive.calc
    def get_keystoneness():
        """Calculate keystoneness index."""
        model = get_balanced_model()
        if model is None:
            return None
        try:
            return keystoneness_index(model)
        except Exception as e:
            logger.error("Error calculating keystoneness: %s", e, exc_info=True)
            calc_error.set(str(e))
            return None

    @reactive.calc
    def get_balance_check():
        """Run balance check."""
        model = get_balanced_model()
        if model is None:
            return None
        try:
            return check_ecopath_balance(model)
        except Exception as e:
            logger.error("Error checking balance: %s", e, exc_info=True)
            return None

    # === Network Analysis ===

    @render.ui
    def network_status():
        """Show network analysis status."""
        model = get_balanced_model()
        if model is None:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "Balance an Ecopath model first to see network analysis.",
                class_="alert alert-info",
            )
        return ui.div()

    @render.ui
    def system_indices():
        """Display system-level indices."""
        indices = get_network_indices()
        if indices is None:
            return ui.p("No indices available.", class_="text-muted")

        rows = []
        # NetworkIndices is a dataclass, access via attributes
        # Attribute names must match pypath.core.analysis.NetworkIndices
        system_attrs = [
            ("total_throughput", "Consumption + production, living groups", "t/km²/yr"),
            ("total_biomass", "Living biomass", "t/km²"),
            ("mean_trophic_level", "Mean Trophic Level (biomass-weighted)", ""),
            ("max_trophic_level", "Max Trophic Level", ""),
            ("omnivory_index", "Mean Omnivory Index", ""),
            ("system_omnivory", "System Omnivory Index", ""),
        ]

        model = get_balanced_model()
        for attr, label, unit in system_attrs:
            if hasattr(indices, attr):
                value = getattr(indices, attr)
                if attr == "total_biomass":
                    # the network total counts detritus; show the living
                    # groups' biomass, the one the B/TST row divides
                    value = living_biomass(model)
                if value is not None:
                    rows.append(
                        ui.tags.tr(
                            ui.tags.td(label), ui.tags.td(f"{value:.3f} {unit}".strip())
                        )
                    )
            if attr == "total_throughput":
                rows.extend(
                    ui.tags.tr(ui.tags.td(label), ui.tags.td(value))
                    for label, value in ewe_statistics_rows(get_system_maturity())
                )

        if not rows:
            return ui.p("No system indices calculated.", class_="text-muted")

        return ui.tags.table(ui.tags.tbody(*rows), class_="table table-sm")

    @render.ui
    def flow_indices():
        """Display flow-related indices."""
        indices = get_network_indices()
        if indices is None:
            return ui.p("No indices available.", class_="text-muted")

        rows = []
        # Attribute names must match pypath.core.analysis.NetworkIndices
        flow_attrs = [
            ("finn_cycling_index", "Finn Cycling Index", "%"),
            ("transfer_efficiency", "Mean Transfer Efficiency", "%"),
            ("connectance", "Connectance", ""),
            ("linkage_density", "Linkage Density", ""),
            ("n_links", "Number of Links", ""),
        ]

        for attr, label, unit in flow_attrs:
            if hasattr(indices, attr):
                value = getattr(indices, attr)
                if value is not None:
                    if unit == "%":
                        rows.append(
                            ui.tags.tr(
                                ui.tags.td(label), ui.tags.td(f"{value * 100:.1f}%")
                            )
                        )
                    else:
                        rows.append(
                            ui.tags.tr(
                                ui.tags.td(label),
                                ui.tags.td(
                                    f"{value:.3f}"
                                    if isinstance(value, float)
                                    else str(value)
                                ),
                            )
                        )

        if not rows:
            return ui.p("No flow indices calculated.", class_="text-muted")

        return ui.tags.table(ui.tags.tbody(*rows), class_="table table-sm")

    @reactive.calc
    def get_flow_analysis():
        """Cycling and indirect-flow indices of the balanced model."""
        model = get_balanced_model()
        if model is None:
            return None
        try:
            return flow_analysis(model)
        except Exception as e:
            logger.error("Error calculating flow analysis: %s", e, exc_info=True)
            calc_error.set(str(e))
            return None

    @render.ui
    def cycling_status():
        """Say why the cycling indices are missing, if they are."""
        if get_balanced_model() is None:
            return None  # network_status already asks for a balanced model
        if get_flow_analysis() is None:
            return _unavailable_alert("the cycling and indirect flow indices")
        return None

    @render.ui
    def cycling_indices():
        """Display the cycling and indirect-flow indices."""
        fa = get_flow_analysis()
        if fa is None:
            return ui.p("No indices available.", class_="text-muted")
        rows = [
            ui.tags.tr(ui.tags.td(label), ui.tags.td(value))
            for label, value in cycling_index_rows(fa)
        ]
        return ui.tags.table(ui.tags.tbody(*rows), class_="table table-sm")

    @render.ui
    @as_cell_table(decimals={"Cycled throughflow": 3, "Share (%)": 1})
    def cycled_throughflow_table():
        """Each group's cycled throughflow."""
        model = get_balanced_model()
        if model is None:
            return pd.DataFrame({"Message": ["Balance model first"]})
        fa = get_flow_analysis()
        if fa is None:  # cycling_status above gives the reason
            return pd.DataFrame(
                {"Message": ["The cycling could not be calculated for this model"]}
            )
        return cycled_throughflow_frame(fa, model.Group)

    @render.plot
    def analysis_foodweb_plot():
        """Plot food web structure."""
        return foodweb_figure(get_balanced_model())

    # === Trophic Analysis ===

    @render.ui
    def trophic_status():
        """Show trophic analysis status."""
        model = get_balanced_model()
        if model is None:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "Balance an Ecopath model to see trophic analysis.",
                class_="alert alert-info",
            )
        return None

    @render.ui
    @as_cell_table(decimals={"Trophic Level": 2})
    def trophic_summary_table():
        """Display trophic level summary."""
        model = get_balanced_model()
        if model is None:
            return pd.DataFrame({"Message": ["Balance model first"]})

        try:
            groups = model.Group
            tl = model.TL
            biomass = model.Biomass

            df = pd.DataFrame(
                {
                    "Group": groups,
                    "Trophic Level": tl,
                    "Biomass": biomass,
                }
            )
            df = df.sort_values("Trophic Level", ascending=False)
            return df
        except Exception as e:
            logger.error("Error extracting trophic data: %s", e, exc_info=True)
            return pd.DataFrame({"Message": ["Could not extract trophic data"]})

    @render.plot
    def trophic_spectrum_plot():
        """Plot trophic spectrum."""
        return trophic_spectrum_figure(get_balanced_model(), input.spectrum_metric())

    # === Mixed Trophic Impacts ===

    def _unavailable_alert(what):
        """Alert explaining why `what` could not be calculated."""
        if get_balanced_model() is None:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                f"Balance an Ecopath model to calculate {what}.",
                class_="alert alert-info",
            )
        err = calc_error.get()
        return ui.div(
            ui.tags.i(class_="bi bi-exclamation-triangle me-2"),
            f"Could not calculate {what}"
            + (f": {err}" if err else ". See the server log for details."),
            class_="alert alert-warning",
        )

    @render.ui
    def mti_status():
        """Show MTI analysis status."""
        mti = get_mti_matrix()
        if mti is None:
            return _unavailable_alert("Mixed Trophic Impacts")
        return None

    @render_widget
    @page_themed(input)
    def mti_heatmap_plot():
        """Interactive MTI heatmap (Plotly)."""
        mti = get_mti_matrix()
        model = get_balanced_model()
        if mti is None or model is None:
            return build_mti_heatmap(None, [])
        n = mti.shape[0]
        return build_mti_heatmap(mti, [str(g) for g in model.Group[:n]])

    @render.ui
    @as_cell_table(decimals=4)
    def mti_positive_table():
        """Show top positive MTI impacts."""
        mti = get_mti_matrix()
        model = get_balanced_model()
        if mti is None or model is None:
            return pd.DataFrame({"Message": ["No MTI available"]})

        try:
            groups = list(model.Group[: mti.shape[0]])

            # Flatten matrix and find top impacts
            impacts = []
            for i, g1 in enumerate(groups):
                for j, g2 in enumerate(groups):
                    if i != j:
                        impacts.append({"From": g1, "To": g2, "Impact": mti[i, j]})

            df = pd.DataFrame(impacts)
            df = df.nlargest(10, "Impact")
            return df
        except Exception as e:
            logger.error("Error extracting positive impacts: %s", e, exc_info=True)
            return pd.DataFrame({"Message": ["Could not extract impacts"]})

    @render.ui
    @as_cell_table(decimals=4)
    def mti_negative_table():
        """Show top negative MTI impacts."""
        mti = get_mti_matrix()
        model = get_balanced_model()
        if mti is None or model is None:
            return pd.DataFrame({"Message": ["No MTI available"]})

        try:
            groups = list(model.Group[: mti.shape[0]])

            # Flatten matrix and find top negative impacts
            impacts = []
            for i, g1 in enumerate(groups):
                for j, g2 in enumerate(groups):
                    if i != j:
                        impacts.append({"From": g1, "To": g2, "Impact": mti[i, j]})

            df = pd.DataFrame(impacts)
            df = df.nsmallest(10, "Impact")
            return df
        except Exception as e:
            logger.error("Error extracting negative impacts: %s", e, exc_info=True)
            return pd.DataFrame({"Message": ["Could not extract impacts"]})

    # === Keystoneness ===

    @render.ui
    def keystone_status():
        """Show keystoneness status."""
        ks = get_keystoneness()
        if ks is None:
            return _unavailable_alert("keystoneness")
        return None

    @render.ui
    @as_cell_table(decimals=4)
    def keystoneness_table():
        """Display keystoneness table."""
        ks = get_keystoneness()
        model = get_balanced_model()
        if ks is None or model is None:
            return pd.DataFrame({"Message": ["Balance model first"]})

        try:
            groups = list(model.Group[: len(ks)])
            # only living groups have a keystoneness (NaN for the rest)
            keep = np.isfinite(np.asarray(ks, dtype=float))

            # Create DataFrame with group names
            df = pd.DataFrame(
                {
                    "Group": np.asarray(groups)[keep],
                    "Keystoneness": np.asarray(ks)[keep],
                }
            )
            df = df.sort_values("Keystoneness", ascending=False)
            return df
        except Exception as e:
            logger.error("Error extracting keystoneness data: %s", e, exc_info=True)
            return pd.DataFrame({"Message": ["Could not extract keystoneness"]})

    @render_widget
    @page_themed(input)
    def keystoneness_plot():
        """Interactive keystoneness vs biomass (Plotly)."""
        model = get_balanced_model()
        ks = get_keystoneness()
        if model is None or ks is None:
            return build_keystoneness_figure([], np.array([]), np.array([]))
        n = len(ks)
        # only living groups have a keystoneness (NaN for the rest)
        keep = np.isfinite(np.asarray(ks, dtype=float))
        return build_keystoneness_figure(
            list(np.asarray(model.Group[:n])[keep]),
            np.asarray(model.Biomass[:n], dtype=float)[keep],
            np.asarray(ks)[keep],
        )

    @render.ui
    def analysis_balance_status():
        """Show balance check status."""
        model = get_balanced_model()
        if model is None:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "Balance an Ecopath model to see diagnostics.",
                class_="alert alert-info",
            )
        return None

    @render.ui
    def balance_summary():
        """Display balance summary."""
        check = get_balance_check()
        if check is None:
            return ui.p("No balance check available.", class_="text-muted")

        is_balanced = check.get("is_balanced", False)
        issues = [
            m
            for m in check.get("messages", [])
            if not str(m).startswith("Model is properly balanced")
        ]

        badge_class = "bg-success" if is_balanced else "bg-warning"
        status_text = "Balanced" if is_balanced else "Issues Found"

        items = [
            ui.div(
                ui.tags.span(status_text, class_=f"badge {badge_class} fs-6"),
                class_="mb-3",
            )
        ]

        if issues:
            items.append(ui.h6("Issues:"))
            items.append(
                ui.tags.ul(
                    *[ui.tags.li(issue) for issue in issues[:10]], class_="text-warning"
                )
            )

        return ui.div(*items)

    @render_widget
    @page_themed(input)
    def analysis_ee_plot():
        """Interactive ecotrophic efficiency bars (Plotly)."""
        model = get_balanced_model()
        if model is None:
            return build_ee_figure([], np.array([]))
        # Fleets (type 3) have no ecotrophic efficiency; leave them out
        not_fleet = np.asarray(model.type) < 3
        return build_ee_figure(
            list(np.asarray(model.Group)[not_fleet]),
            np.asarray(model.EE, dtype=float)[not_fleet],
        )

    @render.ui
    @as_cell_table()
    def balance_details_table():
        """Display detailed balance diagnostics."""
        check = get_balance_check()
        model = get_balanced_model()
        if check is None or model is None:
            return pd.DataFrame({"Message": ["No diagnostics available"]})

        try:
            groups = model.Group
            ee = model.EE
            biomass = model.Biomass
            pb = model.PB
            qb = model.QB

            df = pd.DataFrame(
                {
                    "Group": groups,
                    "EE": ee,
                    "Biomass": biomass,
                    "P/B": pb,
                    "Q/B": qb,
                    "P/Q": pb / np.where(qb > 0, qb, np.nan),
                }
            )

            # Mark issues
            df["Status"] = np.where(ee > 1, "⚠️ EE>1", "✓")

            return df
        except Exception as e:
            logger.error("Error extracting balance diagnostics: %s", e, exc_info=True)
            return pd.DataFrame({"Message": ["Could not extract diagnostics"]})

    # === Export Data ===

    @render.ui
    def export_status():
        """Show export status."""
        model = get_balanced_model()
        if model is None:
            return ui.div(
                ui.tags.i(class_="bi bi-info-circle me-2"),
                "Balance an Ecopath model to export data.",
                class_="alert alert-info",
            )
        return None

    @render.ui
    @as_cell_table()
    def export_params_table():
        """Display basic parameters table."""
        model = get_balanced_model()
        if model is None:
            return pd.DataFrame({"Message": ["No model available"]})

        try:
            df = model.summary()[["Group", "Type", "Biomass", "PB", "QB", "EE"]].copy()
            return df
        except Exception as e:
            logger.error("Error extracting model parameters: %s", e, exc_info=True)
            return pd.DataFrame({"Message": ["Could not extract parameters"]})

    @render.ui
    @as_cell_table()
    def export_diet_table():
        """Display the diet matrix (prey in rows, predators in columns)."""
        model = get_balanced_model()
        if model is None:
            return pd.DataFrame({"Message": ["No model available"]})

        try:
            diet = diet_matrix_frame(model)
            # Each row is a prey: name it, as the table shows no index
            diet.insert(0, "Prey", diet.index)
            return diet
        except Exception as e:
            logger.error("Error extracting diet matrix: %s", e, exc_info=True)
            return pd.DataFrame({"Message": ["Could not extract diet matrix"]})

    @render.download_button(filename="pypath_model_data.csv")
    def download_model_data():
        """Download model data as CSV."""
        model = get_balanced_model()
        if model is None:
            yield "No model data available"
            return

        try:
            dfs = export_ecopath_to_dataframe(model)

            # Combine into single file with sections
            output = io.StringIO()

            for name, df in dfs.items():
                output.write(f"\n=== {name.upper()} ===\n")
                df.to_csv(output, index=True)
                output.write("\n")

            yield output.getvalue()
        except Exception as e:
            logger.exception("Exporting model data failed")
            yield f"Error exporting: {str(e)}"
