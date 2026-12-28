"""
Multi-stanza Groups Page

Interactive setup and visualization of age-structured populations with von Bertalanffy growth.
"""

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shiny import Inputs, Outputs, Session, reactive, render, ui

from pypath_shiny.components import download_icon
from pypath_shiny.config import PARAM_RANGES
from pypath_shiny.pages.utils import is_balanced_model, is_rpath_params

# Configuration imports
from pypath_shiny.services.cell_tables import with_cell_tips
from pypath_shiny.services.gt_formatters import format_params_table
from pypath_shiny.services.notifications import (
    notify_error,
    notify_info,
    notify_success,
    notify_warning,
)
from pypath_shiny.services.numeric_inputs import NumberField, first_problem
from pypath_shiny.services.page_theme import apply_page_theme, page_is_dark

logger = logging.getLogger(__name__)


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


def growth_inputs_problem(n_stanzas, K, Linf, t0, a, b) -> str | None:
    """Why the stanza calculation cannot use these field values, or None."""
    return first_problem(
        [
            NumberField(
                "Number of Stanzas",
                n_stanzas,
                at_least=PARAM_RANGES.stanzas_min,
                at_most=PARAM_RANGES.stanzas_max,
                whole=True,
            ),
            NumberField("von Bertalanffy K", K, above=0),
            NumberField("L∞", Linf, above=0),
            NumberField("t₀", t0),
            NumberField("Length-Weight a", a, above=0),
            NumberField("Length-Weight b", b, above=0),
        ]
    )


def multistanza_ui():
    """UI for multi-stanza groups page."""
    return ui.div(
        ui.layout_sidebar(
            ui.sidebar(
                ui.h4("Multi-Stanza Setup"),
                ui.input_select(
                    "stanza_group", "Select Group", choices=[], selected=None
                ),
                ui.hr(),
                ui.h5("Stanza Parameters"),
                ui.input_numeric(
                    "n_stanzas",
                    "Number of Stanzas",
                    value=3,
                    min=PARAM_RANGES.stanzas_min,
                    max=PARAM_RANGES.stanzas_max,
                ),
                ui.input_numeric(
                    "vb_k",
                    "von Bertalanffy K (growth rate)",
                    value=PARAM_RANGES.vbgf_k_default,
                    min=PARAM_RANGES.vbgf_k_min,
                    max=PARAM_RANGES.vbgf_k_max,
                    step=0.01,
                ),
                ui.input_numeric(
                    "vb_linf",
                    "L∞ (asymptotic length, cm)",
                    value=PARAM_RANGES.asymptotic_length_default,
                    min=PARAM_RANGES.asymptotic_length_min,
                    max=PARAM_RANGES.asymptotic_length_max,
                    step=1,
                ),
                ui.input_numeric(
                    "vb_t0",
                    "t₀ (theoretical age at length 0)",
                    value=0,
                    min=PARAM_RANGES.t0_min,
                    max=PARAM_RANGES.t0_max,
                    step=0.1,
                ),
                ui.input_numeric(
                    "length_weight_a",
                    "Length-Weight a",
                    value=0.01,
                    min=PARAM_RANGES.length_weight_a_min,
                    max=PARAM_RANGES.length_weight_a_max,
                    step=0.001,
                ),
                ui.input_numeric(
                    "length_weight_b",
                    "Length-Weight b",
                    value=3.0,
                    min=PARAM_RANGES.length_weight_b_min,
                    max=PARAM_RANGES.length_weight_b_max,
                    step=0.1,
                ),
                ui.hr(),
                ui.input_action_button(
                    "calculate_stanzas",
                    "Calculate Stanza Properties",
                    class_="btn-primary w-100",
                ),
                ui.input_action_button(
                    "save_stanzas",
                    "Save to Model",
                    class_="btn-success w-100 mt-2",
                ),
                role="complementary",
                aria_label="Multi-stanza settings",
                width=300,
            ),
            # Main content
            ui.navset_tab(
                ui.nav_panel(
                    "Growth Curves",
                    ui.card(
                        ui.card_header("von Bertalanffy Growth Model"),
                        ui.output_ui("growth_plot"),
                        ui.markdown("""
                        **von Bertalanffy Growth Equation:**

                        Length: $L(t) = L_\\infty (1 - e^{-K(t - t_0)})$

                        Weight: $W(t) = a \\cdot L(t)^b$
                        """),
                    ),
                ),
                ui.nav_panel(
                    "Stanza Properties",
                    ui.card(
                        ui.card_header("Calculated Stanza Parameters"),
                        ui.output_ui(
                            "stanza_table", style="max-height: 400px; overflow: auto;"
                        ),
                        ui.download_button(
                            "download_stanzas",
                            "Download CSV",
                            icon=download_icon(),
                            class_="mt-2",
                        ),
                    ),
                ),
                ui.nav_panel(
                    "Biomass Distribution",
                    ui.card(
                        ui.card_header("Biomass by Stanza"),
                        ui.output_ui("biomass_plot"),
                        ui.markdown("""
                        Shows the distribution of biomass across age stanzas based on:
                        - Growth rate (von Bertalanffy K)
                        - Natural mortality (Z)
                        - Recruitment patterns
                        """),
                    ),
                ),
                ui.nav_panel(
                    "Help",
                    ui.card(
                        ui.card_header(
                            ui.tags.i(class_="bi bi-info-circle me-2"),
                            "Multi-Stanza Groups",
                        ),
                        ui.markdown("""
                        ## What are Multi-Stanza Groups?

                        Multi-stanza groups represent **age-structured populations** where different
                        life stages (stanzas) have distinct ecological properties.

                        ### Key Concepts

                        **von Bertalanffy Growth Model**
                        - K: Growth rate coefficient (higher = faster growth)
                        - L∞: Asymptotic (maximum) length
                        - t₀: Theoretical age at zero length

                        **Length-Weight Relationship**
                        - W = a × L^b
                        - Typical b values: 2.5-3.5 (3.0 for isometric growth)

                        **Stanza Properties**
                        - Each stanza represents an age range
                        - Properties calculated based on growth model
                        - Biomass distributed across stanzas

                        ### Example Use Cases

                        1. **Fish Populations**
                           - Juveniles, Sub-adults, Adults
                           - Different vulnerability to predation
                           - Size-dependent diet preferences

                        2. **Marine Mammals**
                           - Pups, Juveniles, Adults
                           - Age-specific reproduction
                           - Different energy requirements

                        3. **Invertebrates**
                           - Larvae, Juveniles, Adults
                           - Metamorphosis stages
                           - Size-structured populations

                        ### How to Use

                        1. **Select a group** from your model
                        2. **Set number of stanzas** (typically 2-5)
                        3. **Enter growth parameters** (K, L∞, t₀)
                        4. **Set length-weight relationship** (a, b)
                        5. **Calculate** to see growth curves and properties
                        6. **Review** stanza properties and biomass distribution
                        7. **Save** configuration to apply to your model

                        ### Tips

                        - **Start simple**: Begin with 2-3 stanzas
                        - **Use literature values**: Find K, L∞ from FishBase or literature
                        - **Check biomass**: Ensure distribution makes ecological sense
                        - **Validate**: Compare with observed age structure if available
                        """),
                    ),
                ),
            ),
        )
    )


def multistanza_server(input: Inputs, output: Outputs, session: Session, shared_data):
    """Server logic for multi-stanza page."""

    # Reactive value to store stanza calculations
    stanza_data = reactive.Value(None)

    @reactive.effect
    def update_group_choices():
        """Update available groups when model changes."""
        if shared_data.params() is not None:
            params = shared_data.params()
            # Check if it's RpathParams (has model DataFrame)
            if is_rpath_params(params):
                groups = params.model["Group"].tolist()
                ui.update_select("stanza_group", choices=groups)
            elif is_balanced_model(params):
                # Fallback for balanced Rpath model
                groups = params.Group.tolist()
                ui.update_select("stanza_group", choices=groups)

    @reactive.effect
    @reactive.event(input.save_stanzas)
    def save_stanza_configuration():
        """Write the calculated age ranges into the model's stanza parameters.

        `stindiv` holds First/Last as ages in months for each stanza of a
        multi-stanza group, which is what the calculated table provides.
        """
        df = stanza_data()
        if df is None:
            _notify_legacy(
                "Calculate stanza properties first.", type="warning", duration=4
            )
            return

        params = shared_data.params()
        if not is_rpath_params(params):
            _notify_legacy(
                "Load unbalanced model parameters before saving stanzas.",
                type="warning",
                duration=6,
            )
            return

        stanzas = getattr(params, "stanzas", None)
        stindiv = getattr(stanzas, "stindiv", None) if stanzas is not None else None
        group = input.stanza_group()
        if stindiv is None or len(stindiv) == 0 or not group:
            _notify_legacy(
                "This model has no multi-stanza groups to update.",
                type="warning",
                duration=6,
            )
            return

        member = stindiv.index[stindiv["Group"].astype(str) == str(group)]
        if len(member) == 0:
            _notify_legacy(
                f"'{group}' is not part of a multi-stanza group.",
                type="warning",
                duration=6,
            )
            return
        # All groups sharing this stanza group are its stanzas, in order
        st_group_num = stindiv.loc[member[0], "StGroupNum"]
        rows = stindiv.index[stindiv["StGroupNum"] == st_group_num]
        if len(rows) != len(df):
            _notify_legacy(
                f"This stanza group has {len(rows)} stanza(s) but {len(df)} were "
                "calculated. Set 'Number of Stanzas' to match.",
                type="warning",
                duration=8,
            )
            return

        for row_idx, (_, stanza) in zip(rows, df.iterrows()):
            stindiv.loc[row_idx, "First"] = round(stanza["Age_Start"] * 12)
            stindiv.loc[row_idx, "Last"] = round(stanza["Age_End"] * 12)

        logger.info(
            "Saved %d stanza age ranges for stanza group of %s", len(rows), group
        )
        _notify_legacy(
            f"Saved {len(rows)} stanza age ranges to {group}.",
            type="message",
            duration=5,
        )

    @reactive.effect
    @reactive.event(input.calculate_stanzas)
    def calculate_stanzas():
        """Calculate stanza properties based on growth parameters."""
        n_stanzas = input.n_stanzas()
        K = input.vb_k()
        Linf = input.vb_linf()
        t0 = input.vb_t0()
        a = input.length_weight_a()
        b = input.length_weight_b()

        # A cleared field gives None; an error here would end the session
        problem = growth_inputs_problem(n_stanzas, K, Linf, t0, a, b)
        if problem:
            _notify_legacy(problem, type="warning", duration=6)
            return
        n_stanzas = int(n_stanzas)

        # Calculate age ranges for stanzas
        # Assume max age is when length reaches 95% of Linf
        t_max = -np.log(0.05) / K + t0

        # Create age bins
        ages = np.linspace(0, t_max, n_stanzas + 1)

        # Calculate properties for each stanza
        stanzas = []
        for i in range(n_stanzas):
            t_start = ages[i]
            t_end = ages[i + 1]
            t_mid = (t_start + t_end) / 2

            # von Bertalanffy growth
            L_start = Linf * (1 - np.exp(-K * (t_start - t0)))
            L_end = Linf * (1 - np.exp(-K * (t_end - t0)))
            L_mid = Linf * (1 - np.exp(-K * (t_mid - t0)))

            # Length-weight relationship
            W_start = a * (L_start**b)
            W_end = a * (L_end**b)
            W_mid = a * (L_mid**b)

            stanzas.append(
                {
                    "Stanza": i + 1,
                    "Age_Start": round(t_start, 2),
                    "Age_End": round(t_end, 2),
                    "Age_Mid": round(t_mid, 2),
                    "Length_Start_cm": round(L_start, 2),
                    "Length_End_cm": round(L_end, 2),
                    "Length_Mid_cm": round(L_mid, 2),
                    "Weight_Start_g": round(W_start, 2),
                    "Weight_End_g": round(W_end, 2),
                    "Weight_Mid_g": round(W_mid, 2),
                }
            )

        df = pd.DataFrame(stanzas)
        stanza_data.set(df)

    @render.ui
    def growth_plot():
        """Render growth curves plot."""
        if input.calculate_stanzas() == 0:
            return ui.div(
                ui.tags.p(
                    "Click 'Calculate Stanza Properties' to generate growth curves",
                    class_="text-muted text-center p-5",
                )
            )

        K = input.vb_k()
        Linf = input.vb_linf()
        t0 = input.vb_t0()
        a = input.length_weight_a()
        b = input.length_weight_b()

        # Redrawn on every keystroke: say what is missing while a field is empty
        problem = growth_inputs_problem(input.n_stanzas(), K, Linf, t0, a, b)
        if problem:
            return ui.div(ui.tags.p(problem, class_="text-muted text-center p-5"))

        # Calculate max age
        t_max = -np.log(0.05) / K + t0
        ages = np.linspace(0, t_max, 100)

        # von Bertalanffy length
        lengths = Linf * (1 - np.exp(-K * (ages - t0)))

        # Weight from length-weight relationship
        weights = a * (lengths**b)

        # Create subplots
        fig = make_subplots(
            rows=1, cols=2, subplot_titles=("Length Growth", "Weight Growth")
        )

        # Length curve
        fig.add_trace(
            go.Scatter(
                x=ages,
                y=lengths,
                mode="lines",
                name="Length",
                line=dict(color="#2E86AB", width=3),
            ),
            row=1,
            col=1,
        )

        # Weight curve
        fig.add_trace(
            go.Scatter(
                x=ages,
                y=weights,
                mode="lines",
                name="Weight",
                line=dict(color="#A23B72", width=3),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

        # Add stanza boundaries if calculated
        df = stanza_data()
        if df is not None:
            for _, row in df.iterrows():
                # Add vertical line for age boundary
                fig.add_vline(
                    x=row["Age_End"],
                    line_dash="dash",
                    line_color="gray",
                    opacity=0.5,
                    row=1,
                    col=1,
                )
                fig.add_vline(
                    x=row["Age_End"],
                    line_dash="dash",
                    line_color="gray",
                    opacity=0.5,
                    row=1,
                    col=2,
                )

        fig.update_xaxes(title_text="Age (years)", row=1, col=1)
        fig.update_xaxes(title_text="Age (years)", row=1, col=2)
        fig.update_yaxes(title_text="Length (cm)", row=1, col=1)
        fig.update_yaxes(title_text="Weight (g)", row=1, col=2)

        fig.update_layout(
            height=400,
            showlegend=False,
            template="plotly_white",
            margin=dict(l=50, r=50, t=50, b=50),
        )

        return ui.HTML(
            apply_page_theme(fig, page_is_dark(input)).to_html(
                include_plotlyjs="cdn", div_id="growth_plot_fig"
            )
        )

    @render.ui
    def stanza_table():
        """Render stanza properties table."""
        df = stanza_data()
        if df is None:
            return format_params_table(
                pd.DataFrame(
                    {
                        "Message": [
                            'Click "Calculate Stanza Properties" to generate table'
                        ]
                    }
                ),
                title="Stanza Properties",
            )
        return with_cell_tips(format_params_table(df, title="Stanza Properties"), df)

    @render.ui
    def biomass_plot():
        """Render biomass distribution plot."""
        df = stanza_data()
        if df is None:
            return ui.div(
                ui.tags.p(
                    "Calculate stanza properties first to see biomass distribution",
                    class_="text-muted text-center p-5",
                )
            )

        # Simple biomass distribution (can be enhanced with mortality)
        # Assume exponential decline with age
        Z = 0.3  # Natural mortality (can be made adjustable)

        biomass = []
        for _, row in df.iterrows():
            t_mid = row["Age_Mid"]
            W_mid = row["Weight_Mid_g"]
            # Numbers decline exponentially with age
            N = np.exp(-Z * t_mid)
            B = N * W_mid
            biomass.append(B)

        # Normalize to sum to 1
        biomass = np.array(biomass)
        biomass = biomass / biomass.sum()

        fig = go.Figure(
            data=[
                go.Bar(
                    x=df["Stanza"].astype(str),
                    y=biomass * 100,
                    marker_color="#2E86AB",
                    text=[f"{b * 100:.1f}%" for b in biomass],
                    textposition="outside",
                )
            ]
        )

        fig.update_layout(
            xaxis_title="Stanza",
            yaxis_title="Biomass Proportion (%)",
            template="plotly_white",
            height=400,
            showlegend=False,
            margin=dict(l=50, r=50, t=50, b=50),
        )

        return ui.HTML(
            apply_page_theme(fig, page_is_dark(input)).to_html(
                include_plotlyjs="cdn", div_id="biomass_plot_fig"
            )
        )

    @render.download_button(filename="stanza_configuration.csv")
    def download_stanzas():
        """Download stanza configuration as CSV."""
        df = stanza_data()
        if df is not None:
            yield df.to_csv(index=False)
        else:
            yield ""
