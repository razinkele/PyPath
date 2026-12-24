"""One verdict on a run's crash, for the toast and for the status card.

The Ecosim page decided "recovered" twice for one run: the toast compared the
end biomass with 1 % of the group's baseline, the status card with an absolute
0.01. A naturally small group back at its baseline was "recovered" in the
toast and "not recovered" in the card; a large group left at half a percent
of its baseline was the other way round.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pypath_shiny.pages as pages_pkg
from pypath_shiny.config import THRESHOLDS
from pypath_shiny.services.crash_report import (
    CrashVerdict,
    crash_message,
    crash_verdict,
    ended_recovered,
)

ECOSIM_PAGE = Path(pages_pkg.__file__).parent / "ecosim.py"

NAMES = ["Outside", "Cod", "Rare seal", "Sprat", "Herring", "Flounder"]
BASELINE = [0.0, 10.0, 0.004, 2.0, 5.0, 1.0]


def _run(end, crashed, year=3, baseline=BASELINE):
    output = SimpleNamespace(
        crash_year=year,
        crashed_groups=set(crashed),
        end_state=SimpleNamespace(Biomass=np.array(end, dtype=float)),
    )
    params = SimpleNamespace(
        spname=list(NAMES),
        B_BaseRef=None if baseline is None else np.array(baseline, dtype=float),
    )
    return output, params


# --- the rule -----------------------------------------------------------------


def test_a_small_group_back_at_its_baseline_has_recovered():
    """Below the old absolute 0.01, and yet exactly where it started."""
    assert 0.004 < THRESHOLDS.recovery_threshold
    assert ended_recovered(0.004, baseline=0.004)


def test_a_large_group_at_half_a_percent_of_its_baseline_has_not():
    """Above the old absolute 0.01, and yet 200 times below its start."""
    assert 0.05 > THRESHOLDS.recovery_threshold
    assert not ended_recovered(0.05, baseline=10.0)


def test_the_share_of_the_baseline_is_the_configured_one():
    share = THRESHOLDS.recovery_threshold
    assert ended_recovered(2.0 * share * 1.01, baseline=2.0)
    assert not ended_recovered(2.0 * share * 0.99, baseline=2.0)


@pytest.mark.parametrize("baseline", [None, 0.0, float("nan")])
def test_without_a_baseline_the_crash_level_decides(baseline):
    assert ended_recovered(THRESHOLDS.crash_threshold * 2, baseline=baseline)
    assert not ended_recovered(THRESHOLDS.crash_threshold / 2, baseline=baseline)


# --- the verdict --------------------------------------------------------------


def test_a_run_without_a_crash_has_no_verdict():
    output, params = _run([0, 10, 0.004, 2, 5, 1], crashed=[], year=-1)
    assert crash_verdict(output, params) is None


def test_the_verdict_names_the_groups_in_model_order():
    output, params = _run([0, 0.0, 0.004, 0.0, 5, 1], crashed={3, 1, 2})
    verdict = crash_verdict(output, params)
    assert verdict.year == 3
    assert verdict.crashed == ("Cod", "Rare seal", "Sprat")
    assert verdict.recovered == ("Rare seal",)
    assert not verdict.all_recovered


def test_every_group_back_is_all_recovered():
    output, params = _run([0, 9.0, 0.004, 2, 5, 1], crashed={1, 2})
    verdict = crash_verdict(output, params)
    assert verdict.recovered == verdict.crashed == ("Cod", "Rare seal")
    assert verdict.all_recovered


def test_parameters_without_baselines_still_give_a_verdict():
    output, params = _run([0, 9.0, 0.0, 2, 5, 1], crashed={1, 2}, baseline=None)
    verdict = crash_verdict(output, params)
    assert verdict.recovered == ("Cod",)


# --- what the page says ---------------------------------------------------------


def test_all_recovered_is_information():
    output, params = _run([0, 9.0, 0.004, 2, 5, 1], crashed={1, 2})
    level, text = crash_message(crash_verdict(output, params))
    assert level == "info"
    assert text == (
        "Low biomass detected in year 3: Cod, Rare seal. "
        "Recovered by the end of the run: check the plots for details."
    )


def test_one_group_left_behind_is_a_warning_with_the_count():
    """The toast said "Groups recovered" as soon as one of them had."""
    output, params = _run([0, 0.0, 0.004, 0.0, 5, 1], crashed={1, 2, 3})
    level, text = crash_message(crash_verdict(output, params))
    assert level == "warning"
    assert text == (
        "Population crash in year 3: Cod, Rare seal, Sprat. "
        "1 of 3 recovered by the end of the run."
    )


def test_none_recovered_is_a_warning():
    output, params = _run([0, 0.0, 0.0, 2, 5, 1], crashed={1, 2})
    level, text = crash_message(crash_verdict(output, params))
    assert level == "warning"
    assert text == (
        "Population crash in year 3: Cod, Rare seal. "
        "Not recovered by the end of the run."
    )


def test_a_long_list_of_groups_is_cut_after_three():
    output, params = _run([0, 0, 0, 0, 0, 0], crashed={1, 2, 3, 4, 5})
    _, text = crash_message(crash_verdict(output, params))
    assert "Cod, Rare seal, Sprat, +2 more." in text


def test_a_crash_that_names_no_group_is_still_a_warning():
    level, text = crash_message(CrashVerdict(4, (), ()))
    assert (level, text) == ("warning", "Population crash in year 4.")


# --- the wiring -----------------------------------------------------------------


def _function(name: str) -> ast.FunctionDef:
    tree = ast.parse(ECOSIM_PAGE.read_text(encoding="utf-8"))
    found = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    assert len(found) == 1, name
    return found[0]


def _names_used(node: ast.AST) -> set[str]:
    used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    return used | {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


@pytest.mark.parametrize("where", ["_land_result", "simulation_status"])
def test_both_places_take_the_one_verdict(where):
    used = _names_used(_function(where))
    assert "crash_message" in used
    # neither decides for itself any more
    assert "recovery_threshold" not in used
    assert "crash_threshold" not in used
    assert "end_state" not in used


def test_the_help_states_the_rule_that_is_applied():
    text = " ".join(ECOSIM_PAGE.read_text(encoding="utf-8").split())
    assert "final biomass > {THRESHOLDS.recovery_threshold})" not in text
    assert "{THRESHOLDS.recovery_threshold:.0%} of its baseline biomass" in text
