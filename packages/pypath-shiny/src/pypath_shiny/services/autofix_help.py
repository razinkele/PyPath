"""What the Ecosim page says about "Auto-fix parameters".

The help describes ``pypath.core.autofix.autofix_parameters`` as it is: what
it changes, and what that does to a run. Its numbers are read from where the
code keeps them (a test checks them against what the function applies), so
the text cannot drift from the behaviour.
"""

from __future__ import annotations

from pypath.core import constants as _core
from shiny import ui

from pypath_shiny.config import THRESHOLDS

# The core keeps its handling-time limits under names of another parameter.
HANDLING_ABOVE = _core.MAX_PREY_SWITCHING_POWER
HANDLING_SET_TO = _core.DEFAULT_PREY_SWITCHING_POWER
HANDLING_BELOW = _core.MIN_PREY_SWITCHING_POWER


def autofix_tip() -> str:
    """The tooltip of the checkbox."""
    return (
        f"Caps VV at {THRESHOLDS.vv_cap:g} and the base flows QQ at "
        f"{THRESHOLDS.qq_cap:g}, raises a reference biomass below "
        f"{THRESHOLDS.min_biomass:g} and limits handling time. Can stop "
        "crashes caused by extreme parameter values, but QQ and the reference "
        "biomass come from the balanced model, so changing them moves the run "
        "off its starting balance. Off by default."
    )


def autofix_help_body() -> ui.Tag:
    """The body of the "What does autofix do?" dialog."""
    vv, qq, low = THRESHOLDS.vv_cap, THRESHOLDS.qq_cap, THRESHOLDS.min_biomass
    return ui.div(
        ui.h5("What it does"),
        ui.p(
            "With the box ticked, Create Scenario checks the new scenario and, "
            "when the check reports a problem, changes its parameters wherever "
            "they pass a fixed limit. It is off by default."
        ),
        ui.tags.ul(
            ui.tags.li(
                ui.tags.strong("VV (vulnerability):"),
                f" above {vv:g} is set to {vv:g}.",
            ),
            ui.tags.li(
                ui.tags.strong("QQ (base consumption flow of a link):"),
                f" above {qq:g} is set to {qq:g}.",
            ),
            ui.tags.li(
                ui.tags.strong("Reference biomass of a living group:"),
                f" below {low:g} is raised to {low:g}.",
            ),
            ui.tags.li(
                ui.tags.strong("DD (handling time):"),
                f" above {HANDLING_ABOVE:g} is set to {HANDLING_SET_TO:g}, "
                f"below {HANDLING_BELOW:g} to 1. Its default of 1000 means no "
                "handling-time limit, so every link gets one. A model run "
                "under EwE's rules does not use DD.",
            ),
        ),
        ui.h5("What it costs"),
        ui.p(
            "QQ and the reference biomass come from the balanced model. Once "
            "they are changed, the run no longer starts at the Ecopath "
            "balance: a predator whose flows were capped eats less than its "
            "balance needs, its prey is released, and biomass drifts from the "
            "first month with fishing unchanged."
        ),
        ui.p(
            "The limits are absolute numbers. How much Auto-fix changes "
            "therefore depends on the model's units and size, and a large "
            "number of changes does not mean the model has problems."
        ),
        ui.h5("When to use it"),
        ui.p(
            "To explore a run that crashes: tick the box, create the scenario "
            "again and compare with the run without it. The notification "
            "after Create Scenario gives the number of changes. A run made "
            "with Auto-fix is not the model's own projection."
        ),
        ui.h5("What it does not fix"),
        ui.tags.ul(
            ui.tags.li(
                ui.tags.strong("EE > 1:"),
                " overconsumption needs the Ecopath model rebalanced.",
            ),
            ui.tags.li(
                ui.tags.strong("The model itself:"),
                " incomplete diets, missing groups.",
            ),
        ),
        class_="p-3",
    )
