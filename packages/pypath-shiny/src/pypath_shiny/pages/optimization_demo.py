"""
Bayesian Optimization Demonstration Page

Interactive demonstration of automated parameter calibration using Gaussian Processes.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shiny import Inputs, Outputs, Session, reactive, render, ui

from pypath_shiny.components import download_icon
from pypath_shiny.config import PARAM_RANGES
from pypath_shiny.services.cell_tables import with_cell_tips

# Configuration imports
from pypath_shiny.services.gt_formatters import format_dataframe
from pypath_shiny.services.notifications import (
    notify_error,
    notify_info,
    notify_success,
    notify_warning,
)
from pypath_shiny.services.page_theme import apply_page_theme, page_is_dark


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


def optimization_demo_ui():
    """UI for Bayesian optimization demonstration page."""
    return ui.div(
        ui.layout_sidebar(
            ui.sidebar(
                ui.h4("Optimization Setup"),
                ui.input_select(
                    "param_type",
                    "Parameter to Optimize",
                    choices={
                        "vulnerabilities": "Vulnerabilities",
                        "search_rates": "Search Rates",
                        "Q0": "Feeding Time (Q0)",
                        "mortality": "Mortality Rates",
                    },
                    selected="vulnerabilities",
                ),
                ui.input_select(
                    "objective",
                    "Objective Function",
                    choices={
                        "rmse": "RMSE - Root Mean Square Error",
                        "nrmse": "NRMSE - Normalized RMSE",
                        "mape": "MAPE - Mean Absolute % Error",
                        "mae": "MAE - Mean Absolute Error",
                        "loglik": "Log-Likelihood",
                    },
                    selected="nrmse",
                ),
                ui.input_slider(
                    "n_iterations",
                    "Number of Iterations",
                    min=PARAM_RANGES.optimization_iterations_min,
                    max=PARAM_RANGES.optimization_iterations_max,
                    value=PARAM_RANGES.optimization_iterations_default,
                    step=PARAM_RANGES.optimization_iterations_step,
                ),
                ui.input_slider(
                    "n_initial",
                    "Initial Random Points",
                    min=PARAM_RANGES.optimization_init_points_min,
                    max=PARAM_RANGES.optimization_init_points_max,
                    value=PARAM_RANGES.optimization_init_points_default,
                    step=1,
                ),
                ui.input_select(
                    "acquisition",
                    "Acquisition Function",
                    choices={
                        "EI": "Expected Improvement",
                        "UCB": "Upper Confidence Bound",
                        "PI": "Probability of Improvement",
                    },
                    selected="EI",
                ),
                ui.hr(),
                ui.input_action_button(
                    "opt_run_demo", "Run Demo Optimization", class_="btn-primary w-100"
                ),
                ui.input_action_button(
                    "generate_data",
                    "Generate Synthetic Data",
                    class_="btn-secondary w-100 mt-2",
                ),
                role="complementary",
                aria_label="Optimization settings",
                width=300,
            ),
            # Main content
            ui.navset_tab(
                ui.nav_panel(
                    "Optimization Progress",
                    ui.card(
                        ui.card_header("Convergence Plot"),
                        ui.output_ui("convergence_plot"),
                        ui.output_code("optimization_summary"),
                    ),
                ),
                ui.nav_panel(
                    "Parameter Space",
                    ui.card(
                        ui.card_header("Gaussian Process Model"),
                        ui.output_ui("gp_plot"),
                        ui.markdown("""
                        **Gaussian Process Visualization:**

                        - **Black dots**: Evaluated points
                        - **Red star**: Best point found
                        - **Blue line**: GP mean prediction
                        - **Shaded area**: 95% confidence interval
                        """),
                    ),
                ),
                ui.nav_panel(
                    "Results Comparison",
                    ui.card(
                        ui.card_header("Optimized vs Observed"),
                        ui.output_ui("opt_comparison_plot"),
                        ui.output_ui(
                            "results_table", style="max-height: 400px; overflow: auto;"
                        ),
                    ),
                ),
                ui.nav_panel(
                    "Code Example",
                    ui.card(
                        ui.card_header("Python Code"),
                        ui.output_code("opt_code_example"),
                        ui.download_button(
                            "opt_download_code",
                            "Download Code",
                            icon=download_icon(),
                            class_="mt-2",
                        ),
                    ),
                ),
                ui.nav_panel(
                    "Help",
                    ui.card(
                        ui.card_header(
                            ui.tags.i(class_="bi bi-graph-up me-2"),
                            "Bayesian Optimization Guide",
                        ),
                        ui.markdown("""
                        ## What is Bayesian Optimization?

                        Bayesian optimization is an **efficient method for finding optimal parameters**
                        when each evaluation is expensive. Perfect for ecosystem models!

                        ### Why Bayesian Optimization?

                        **Traditional Methods:**
                        - Grid search: Try all combinations (very slow)
                        - Random search: Try random points (inefficient)
                        - Gradient descent: Requires derivatives (not available)

                        **Bayesian Optimization:**
                        - ✅ Learns from previous evaluations
                        - ✅ Focuses search on promising regions
                        - ✅ Handles expensive evaluations
                        - ✅ No derivatives needed
                        - ✅ Quantifies uncertainty

                        ### How It Works

                        1. **Build Surrogate Model** (Gaussian Process)
                           - Learns relationship between parameters and objective
                           - Provides mean prediction and uncertainty

                        2. **Acquisition Function**
                           - Decides where to sample next
                           - Balances exploration vs exploitation

                        3. **Iterate**
                           - Evaluate at selected point
                           - Update surrogate model
                           - Repeat until convergence

                        ### Parameters You Can Optimize

                        This page shows the method on a synthetic problem, so the four
                        choices below are examples of what a calibration can address.
                        PyPath's own optimiser, `EcosimOptimizer`, tunes the vulnerability
                        (one value for every predator-prey link) and single entries of the
                        Ecosim parameters: see the Code Example tab.

                        #### 1. Vulnerabilities
                        **What they control**: Predation efficiency
                        - Low (1.0): Hard to catch (prey refuge)
                        - High (3.0+): Easy to catch (no refuge)

                        **Use when**: Matching predator-prey dynamics

                        #### 2. Search Rates
                        **What they control**: Predator search efficiency
                        - Controls encounter rates
                        - Affects foraging arena dynamics

                        **Use when**: Calibrating consumption rates

                        #### 3. Feeding Time (Q0)
                        **What they control**: Time spent feeding vs other activities
                        - Range: 0.1 - 0.9
                        - Higher = more feeding time

                        **Use when**: Matching Q/B ratios

                        #### 4. Mortality Rates
                        **What they control**: Natural mortality (M)
                        - Background death rate
                        - Not from predation or fishing

                        **Use when**: Matching abundance trends

                        ### Objective Functions

                        #### RMSE (Root Mean Square Error)
                        ```
                        RMSE = sqrt(mean((observed - predicted)^2))
                        ```
                        - **Use when**: Want absolute error minimization
                        - **Units**: Same as data
                        - **Best for**: Similar-scale data

                        #### NRMSE (Normalized RMSE)
                        ```
                        NRMSE = RMSE / mean(observed) * 100
                        ```
                        - **Use when**: Comparing different variables
                        - **Units**: Percentage
                        - **Best for**: Multi-group optimization

                        #### MAPE (Mean Absolute Percentage Error)
                        ```
                        MAPE = mean(|observed - predicted| / observed) * 100
                        ```
                        - **Use when**: Percentage error matters
                        - **Units**: Percentage
                        - **Best for**: Relative errors

                        #### MAE (Mean Absolute Error)
                        ```
                        MAE = mean(|observed - predicted|)
                        ```
                        - **Use when**: Robust to outliers
                        - **Units**: Same as data
                        - **Best for**: Skewed distributions

                        #### Log-Likelihood
                        ```
                        LL = -sum(log(2*pi*sigma^2) + (obs-pred)^2/(2*sigma^2))
                        ```
                        - **Use when**: Statistical inference needed
                        - **Units**: Log probability
                        - **Best for**: Probabilistic models

                        ### Acquisition Functions

                        #### Expected Improvement (EI)
                        - **What it does**: Maximizes expected improvement over best
                        - **Behavior**: Balanced exploration-exploitation
                        - **Best for**: General purpose

                        #### Upper Confidence Bound (UCB)
                        - **What it does**: Optimistic estimate (mean + uncertainty)
                        - **Behavior**: More exploration
                        - **Best for**: Uncertain landscapes

                        #### Probability of Improvement (PI)
                        - **What it does**: Maximizes probability of improvement
                        - **Behavior**: More exploitation
                        - **Best for**: Near-optimal solutions

                        ### Example Workflow

                        ```python
                        from pypath.core.optimization import EcosimOptimizer

                        # 1. Set up: observed annual biomass per group, keyed by the
                        #    group's Ecosim number, one value per simulated year
                        optimizer = EcosimOptimizer(
                            model,
                            params,
                            observed_data={5: observed_biomass},
                            years=range(1, 11),
                            objective="nrmse",
                        )

                        # 2. Optimise
                        result = optimizer.optimize(
                            {"vulnerability": (1.0, 5.0)},
                            n_calls=50,
                            n_initial_points=10,
                        )

                        # 3. Get results
                        best_params = result.best_params
                        best_score = result.best_score
                        convergence = result.convergence
                        ```

                        It needs scikit-optimize, which PyPath does not install
                        (`pip install scikit-optimize`). The Code Example tab has a
                        complete script that runs as it is.

                        ### Tips for Success

                        ✅ **DO:**
                        - Start with 10-20 initial points
                        - Run 30-50 iterations minimum
                        - Use NRMSE for multi-group problems
                        - Check convergence plots
                        - Validate with held-out data

                        ⚠️ **DON'T:**
                        - Optimize too many parameters at once (curse of dimensionality)
                        - Use too few iterations (won't converge)
                        - Ignore biological constraints
                        - Over-fit to short time series

                        ### Computational Cost

                        - **Single iteration**: 1 full Ecosim simulation
                        - **Run time**: about the number of iterations times one Ecosim run
                        - **One run at a time**: the evaluations are not run in parallel

                        ### When to Use

                        **Good for:**
                        - Parameter calibration
                        - Uncertainty quantification
                        - Sensitivity analysis
                        - Multi-objective optimization

                        **Not for:**
                        - Very high-dimensional problems (>10 parameters)
                        - Very cheap evaluations (use grid search)
                        - Discrete-only parameters
                        - Real-time applications

                        ### Advanced Features

                        #### Multi-Parameter Optimization
                        ```python
                        result = optimizer.optimize(
                            {"vulnerability": (1.0, 5.0), "PB_5": (24.0, 36.0)},
                            n_calls=60,
                        )
                        ```
                        `PB_5` is the P/B of the group with Ecosim number 5.

                        #### Your Own Objective
                        ```python
                        def relative_error(y_true, y_pred):
                            return float(np.mean(((y_true - y_pred) / y_true) ** 2))

                        optimizer = EcosimOptimizer(
                            model, params, observed, years, objective=relative_error
                        )
                        ```

                        #### Progress Tracking
                        ```python
                        import logging

                        # with verbose=True (the default) each evaluation is logged
                        logging.basicConfig(level=logging.INFO)
                        ```

                        ## Scientific Background

                        **Key Papers:**
                        - Mockus (1974): Original Bayesian optimization
                        - Snoek et al. (2012): Practical implementation
                        - Frazier (2018): Tutorial review

                        **Applications in Ecology:**
                        - Ecosystem model calibration
                        - Species distribution models
                        - Population dynamics
                        - Resource management
                        """),
                    ),
                ),
            ),
        )
    )


#: The page's "Parameter to Optimize" choices, as a sentence names them.
_PAGE_PARAMETERS = {
    "vulnerabilities": "vulnerabilities",
    "search_rates": "search rates",
    "Q0": "feeding time",
    "mortality": "mortality rates",
}

#: Objectives of the page that ``EcosimOptimizer`` does not know by name; it
#: takes any function of (observed, predicted), so the script writes them out.
_WRITTEN_OBJECTIVES = {
    "rmse": (
        "def rmse(y_true, y_pred):\n"
        '    """Root mean square error."""\n'
        "    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))\n"
    ),
    "mae": (
        "def mae(y_true, y_pred):\n"
        '    """Mean absolute error."""\n'
        "    return float(np.mean(np.abs(y_true - y_pred)))\n"
    ),
}


def build_optimization_code(
    param_type, objective, n_iterations, acquisition, n_initial=10
):
    """Build the example script shown on the optimization demo page.

    A plain function (no reactive reads) so the code renderer and the
    download handler can share it. The script is complete: it runs as
    downloaded, on a shipped example model, with the library's own
    ``EcosimOptimizer``. What the page offers and the optimiser does not
    have (three of the four parameter choices, the acquisition function) is
    said in a comment instead of being written as code that cannot run.
    """
    remarks = ""
    if param_type != "vulnerabilities":
        called = _PAGE_PARAMETERS.get(param_type, param_type)
        remarks += (
            f"#\n# EcosimOptimizer cannot tune {called}. It tunes the vulnerability\n"
            "# (one value for every predator-prey link) and single entries of the\n"
            "# Ecosim parameters, so this example tunes the vulnerability.\n"
        )
    remarks += (
        f"#\n# The acquisition function chosen on the page ({acquisition}) belongs to\n"
        "# the page's illustration: EcosimOptimizer has no such option and leaves\n"
        "# the choice to scikit-optimize.\n"
    )

    written = _WRITTEN_OBJECTIVES.get(objective)
    if written is None:
        objective_definition = ""
        objective_argument = f'"{objective}"'
    else:
        objective_definition = (
            "# The objective to minimise, written out: the optimiser knows\n"
            '# "mse", "mape", "nrmse" and "loglik" by name.\n'
            f"{written}\n"
        )
        objective_argument = objective
    n_initial = min(int(n_initial), int(n_iterations))

    return f"""# Calibrating Ecosim by Bayesian optimisation
# Generated by the PyPath optimisation demo.
#
# Needs scikit-optimize, which PyPath does not install:
#     pip install scikit-optimize
{remarks}
import logging

import matplotlib.pyplot as plt
import numpy as np
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.core.optimization import EcosimOptimizer
from pypath.examples import load_example_model

logging.basicConfig(level=logging.INFO)  # each evaluation is logged

# 1. A balanced model. A shipped example here: use your own parameters.
params = load_example_model("Central_Baltic")
model = rpath(params)
years = range(1, 11)

# 2. Observed annual biomass: one series per group, one value per year,
#    keyed by the group's Ecosim number (1 is the model's first group).
#    These "observations" are the model itself run with a vulnerability
#    of 3, so the answer is known. Replace them with your data.
GROUP = 5
truth = rsim_scenario(model, params, years=years)
truth.params.VV[:] = 3.0
observed = {{GROUP: rsim_run(truth, method="RK4").annual_Biomass[:, GROUP]}}

{objective_definition}# 3. Optimise: each evaluation is one Ecosim run.
optimizer = EcosimOptimizer(
    model,
    params,
    observed_data=observed,
    years=years,
    objective={objective_argument},
    verbose=True,
)
result = optimizer.optimize(
    {{"vulnerability": (1.0, 5.0)}},
    n_calls={n_iterations},
    n_initial_points={n_initial},
)
print("Best parameters:", result.best_params)
print(f"Best score: {{result.best_score:.4g}}")

# 4. Ecosim with the fitted value.
fitted = rsim_scenario(model, params, years=years)
fitted.params.VV[:] = result.best_params["vulnerability"]
fitted_run = rsim_run(fitted, method="RK4")

# 5. Convergence: the best score after each evaluation.
plt.figure(figsize=(10, 5))
plt.plot(result.convergence)
plt.xlabel("Evaluation")
plt.ylabel("Best objective value")
plt.title("Optimisation convergence")
plt.grid(True)
plt.show()
"""


def optimization_demo_server(input: Inputs, output: Outputs, session: Session):
    """Server logic for optimization demonstration."""

    def _rng():
        """Seeded generator local to this demo.

        np.random.seed() would reseed the process-global RNG, which is shared
        with every other session and with the IBM/dispersal code.
        """
        return np.random.default_rng(42)

    # Reactive values
    optimization_results = reactive.Value(None)
    synthetic_data = reactive.Value(None)

    @reactive.effect
    @reactive.event(input.generate_data)
    def generate_synthetic_data():
        """Generate synthetic observed data for demonstration."""
        # Generate synthetic time series
        years = np.arange(2000, 2021)
        n_years = len(years)

        # True underlying parameter (hidden)
        true_param = 2.2

        # Generate biomass with this parameter
        # Simple model: exponential decline with parameter
        baseline = 20.0
        biomass = baseline * np.exp(-true_param * 0.05 * np.arange(n_years))

        # Add noise
        noise = _rng().normal(0, 0.5, n_years)
        biomass = biomass + noise

        df = pd.DataFrame({"Year": years, "Observed_Biomass": biomass})

        synthetic_data.set(df)
        # New observations invalidate any previous optimization run
        optimization_results.set(None)

    @reactive.effect
    @reactive.event(input.opt_run_demo)
    def run_optimization():
        """Run demonstration optimization."""
        # Generate data if not already generated
        if synthetic_data() is None:
            # Generate synthetic data inline
            years = np.arange(2000, 2021)
            n_years = len(years)
            true_param = 2.2
            baseline = 20.0
            biomass = baseline * np.exp(-true_param * 0.05 * np.arange(n_years))
            noise = _rng().normal(0, 0.5, n_years)
            biomass = biomass + noise
            df = pd.DataFrame({"Year": years, "Observed_Biomass": biomass})
            synthetic_data.set(df)

        n_iterations = input.n_iterations()
        n_initial = input.n_initial()

        if n_initial >= n_iterations:
            _notify_legacy(
                f"Initial points ({n_initial}) must be fewer than total "
                f"evaluations ({n_iterations}); no optimization steps would run.",
                type="warning",
                duration=6,
            )
            return

        # Simulate Bayesian optimization process
        # (This is a simplified demo - real implementation uses actual Ecosim)

        rng = _rng()

        # True optimum (unknown to optimizer)
        true_optimum = 2.2

        # Parameter space
        param_min, param_max = 1.0, 3.0

        # Initial random points
        X = rng.uniform(param_min, param_max, n_initial)

        # Objective function (simplified)
        def objective(param):
            data = synthetic_data()
            years = np.arange(len(data))
            predicted = 20.0 * np.exp(-param * 0.05 * years)

            if input.objective() == "rmse":
                return np.sqrt(np.mean((data["Observed_Biomass"] - predicted) ** 2))
            elif input.objective() == "nrmse":
                rmse = np.sqrt(np.mean((data["Observed_Biomass"] - predicted) ** 2))
                return (rmse / np.mean(data["Observed_Biomass"])) * 100
            elif input.objective() == "mape":
                return (
                    np.mean(
                        np.abs(
                            (data["Observed_Biomass"] - predicted)
                            / data["Observed_Biomass"]
                        )
                    )
                    * 100
                )
            elif input.objective() == "mae":
                return np.mean(np.abs(data["Observed_Biomass"] - predicted))
            else:  # loglik
                residuals = data["Observed_Biomass"] - predicted
                sigma = np.std(residuals)
                return -np.sum(
                    -0.5 * np.log(2 * np.pi * sigma**2) - residuals**2 / (2 * sigma**2)
                )

        # Evaluate initial points
        y = np.array([objective(x) for x in X])

        # Bayesian optimization iterations
        for i in range(n_iterations - n_initial):
            # Simple acquisition: choose point with lowest GP mean + exploration bonus
            # (Real implementation uses proper acquisition functions)

            # Find best so far
            _best_y = np.min(y)
            best_idx = np.argmin(y)

            # Propose new point (simplified - real uses GP + acquisition)
            # Gradually focus near best point
            exploration = max(0.5 - i / n_iterations, 0.1)
            new_x = X[best_idx] + rng.normal(0, exploration)
            new_x = np.clip(new_x, param_min, param_max)

            X = np.append(X, new_x)
            new_y = objective(new_x)
            y = np.append(y, new_y)

        # Store results
        results = {
            "X": X,
            "y": y,
            "best_x": X[np.argmin(y)],
            "best_y": np.min(y),
            "true_optimum": true_optimum,
            "convergence": [np.min(y[: i + 1]) for i in range(len(y))],
            # Settings this run actually used, so the summary does not report
            # slider values the user changed afterwards.
            "config": {
                "n_initial": n_initial,
                "n_iterations": n_iterations,
                "acquisition": input.acquisition(),
                "objective": input.objective(),
            },
        }

        optimization_results.set(results)

    @render.ui
    def convergence_plot():
        """Plot optimization convergence."""
        results = optimization_results()
        if results is None:
            return ui.div(
                ui.tags.p(
                    "Click 'Run Demo Optimization' to start",
                    class_="text-muted text-center p-5",
                )
            )

        convergence = results["convergence"]
        iterations = np.arange(1, len(convergence) + 1)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=iterations,
                y=convergence,
                mode="lines+markers",
                name="Best Score",
                line=dict(color="#E63946", width=2),
                marker=dict(size=6),
            )
        )

        fig.update_layout(
            xaxis_title="Iteration",
            yaxis_title="Best Objective Value",
            template="plotly_white",
            height=400,
            showlegend=True,
            hovermode="x unified",
        )

        return ui.HTML(
            apply_page_theme(fig, page_is_dark(input)).to_html(include_plotlyjs="cdn")
        )

    @render.code
    def optimization_summary():
        """Display optimization summary."""
        results = optimization_results()
        if results is None:
            return ""

        cfg = results.get(
            "config",
            {
                "n_initial": input.n_initial(),
                "n_iterations": input.n_iterations(),
                "acquisition": input.acquisition(),
                "objective": input.objective(),
            },
        )

        summary = f"""
Optimization Results:
--------------------
Best Parameter Value: {results["best_x"]:.4f}
Best Objective Score: {results["best_y"]:.4f}
True Optimum: {results["true_optimum"]:.4f}
Error: {abs(results["best_x"] - results["true_optimum"]):.4f}

Total Evaluations: {len(results["X"])}
Initial Points: {cfg["n_initial"]}
Optimization Steps: {cfg["n_iterations"] - cfg["n_initial"]}

Acquisition Function: {cfg["acquisition"]}
Objective Function: {cfg["objective"].upper()}
        """
        return summary

    @render.ui
    def gp_plot():
        """Plot Gaussian Process model."""
        results = optimization_results()
        if results is None:
            return ui.div(
                ui.tags.p("Run optimization first", class_="text-muted text-center p-5")
            )

        # Create dense grid for plotting
        _x_plot = np.linspace(1.0, 3.0, 200)

        # Simplified GP visualization (real would use actual GP predictions)
        # Show evaluated points and trend
        X = results["X"]
        y = results["y"]

        fig = go.Figure()

        # Evaluated points
        fig.add_trace(
            go.Scatter(
                x=X,
                y=y,
                mode="markers",
                name="Evaluated Points",
                marker=dict(color="black", size=8),
            )
        )

        # Best point
        fig.add_trace(
            go.Scatter(
                x=[results["best_x"]],
                y=[results["best_y"]],
                mode="markers",
                name="Best Point",
                marker=dict(color="red", size=15, symbol="star"),
            )
        )

        # True optimum (for demo)
        fig.add_vline(
            x=results["true_optimum"],
            line_dash="dash",
            line_color="green",
            opacity=0.5,
            annotation_text="True Optimum",
        )

        fig.update_layout(
            xaxis_title="Parameter Value",
            yaxis_title="Objective Value",
            template="plotly_white",
            height=400,
            showlegend=True,
        )

        return ui.HTML(
            apply_page_theme(fig, page_is_dark(input)).to_html(include_plotlyjs="cdn")
        )

    @render.ui
    def opt_comparison_plot():
        """Plot observed vs optimized."""
        results = optimization_results()
        data = synthetic_data()

        if results is None or data is None:
            return ui.div(
                ui.tags.p("Run optimization first", class_="text-muted text-center p-5")
            )

        best_param = results["best_x"]
        years = np.arange(len(data))
        predicted = 20.0 * np.exp(-best_param * 0.05 * years)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=data["Year"],
                y=data["Observed_Biomass"],
                mode="markers",
                name="Observed",
                marker=dict(color="black", size=8),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=data["Year"],
                y=predicted,
                mode="lines",
                name="Optimized Model",
                line=dict(color="#E63946", width=3),
            )
        )

        fig.update_layout(
            xaxis_title="Year",
            yaxis_title="Biomass",
            template="plotly_white",
            height=400,
            showlegend=True,
            hovermode="x unified",
        )

        return ui.HTML(
            apply_page_theme(fig, page_is_dark(input)).to_html(include_plotlyjs="cdn")
        )

    @render.ui
    def results_table():
        """Display results comparison table."""
        results = optimization_results()
        data = synthetic_data()

        if results is None or data is None:
            return format_dataframe(
                pd.DataFrame({"Message": ["Run optimization first"]}),
                title="Results Comparison",
            )

        best_param = results["best_x"]
        years = np.arange(len(data))
        predicted = 20.0 * np.exp(-best_param * 0.05 * years)

        full = pd.DataFrame(
            {
                "Year": data["Year"],
                "Observed": data["Observed_Biomass"],
                "Predicted": predicted,
                "Error": data["Observed_Biomass"] - predicted,
                "Error_%": (
                    (data["Observed_Biomass"] - predicted)
                    / data["Observed_Biomass"]
                    * 100
                ),
            }
        )
        df = full.round({"Observed": 2, "Predicted": 2, "Error": 2, "Error_%": 1})

        return with_cell_tips(format_dataframe(df, title="Results Comparison"), full)

    def _opt_code():
        return build_optimization_code(
            input.param_type(),
            input.objective(),
            input.n_iterations(),
            input.acquisition(),
            n_initial=input.n_initial(),
        )

    @render.code
    def opt_code_example():
        """Generate Python code example."""
        return _opt_code()

    @render.download_button(filename="optimization_example.py")
    def opt_download_code():
        """Download code example (yield: a returned str is treated as a path)."""
        yield _opt_code()
