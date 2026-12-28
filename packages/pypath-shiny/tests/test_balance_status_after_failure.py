"""The balance card reports the last attempt, not the last success.

After one successful balance the card read "balanced successfully" for good:
it looked at the task's state only while no balanced model existed. A
re-balance that failed (an edit the validation refuses, a solver error) left
that green line above the results of the earlier balance, which the other
pages went on using.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import pypath_shiny.pages as pages_pkg
from pypath_shiny.pages.ecopath import (
    STALE_BALANCE_NOTE,
    balance_status_alert,
    keeps_its_balance,
)
from pypath_shiny.services.tasks import TaskState, finish_task, new_running_task

ECOPATH_PAGE = Path(pages_pkg.__file__).parent / "ecopath.py"


def _model(ee=(0.5, 0.9), name="Baltic"):
    return SimpleNamespace(EE=np.array(ee, dtype=float), eco_name=name)


def _failed(error="Error balancing model: singular matrix"):
    running = new_running_task("ecopath-balance-2", "Validating model inputs")
    return finish_task(
        running, success=False, message="Model balancing failed", error=error
    )


def _succeeded():
    running = new_running_task("ecopath-balance-1", "Validating model inputs")
    return finish_task(running, success=True, message="Model 'Baltic' balanced")


def test_a_failed_rebalance_is_shown_as_failed():
    alert_class, _icon, message = balance_status_alert(_model(), _failed())
    assert alert_class == "alert alert-danger"
    assert "singular matrix" in message
    assert "balanced successfully" not in message


def test_it_says_whose_results_are_still_shown():
    _class, _icon, message = balance_status_alert(_model(), _failed())
    assert message.endswith(STALE_BALANCE_NOTE)
    assert "last successful balance" in STALE_BALANCE_NOTE


def test_a_first_balance_that_failed_has_no_earlier_results_to_mention():
    alert_class, _icon, message = balance_status_alert(None, _failed())
    assert alert_class == "alert alert-danger"
    assert STALE_BALANCE_NOTE not in message


def test_a_successful_balance_reads_as_before():
    alert_class, _icon, message = balance_status_alert(_model(), _succeeded())
    assert alert_class == "alert alert-success"
    assert message == "Model 'Baltic' balanced successfully!"


def test_a_balance_with_ee_outside_its_range_is_a_warning():
    alert_class, _icon, message = balance_status_alert(
        _model(ee=(1.4, 0.9, -0.1)), _succeeded()
    )
    assert alert_class == "alert alert-warning"
    assert "2 groups have EE outside [0,1]" in message


def test_no_model_and_no_attempt_asks_for_a_balance():
    alert_class, _icon, message = balance_status_alert(None, TaskState(run_id="idle"))
    assert alert_class == "alert alert-info"
    assert message.startswith("Model not yet balanced.")


def test_the_card_renders_this_alert():
    tree = ast.parse(ECOPATH_PAGE.read_text(encoding="utf-8"))
    card = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "balance_status"
    ]
    assert len(card) == 1
    calls = [
        ast.unparse(n)
        for n in ast.walk(card[0])
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "balance_status_alert"
    ]
    assert calls == [
        "balance_status_alert(balanced_model.get(), balance_task_state.get())"
    ]


# --- another model loaded over a balanced one --------------------------------
#
# The page's balanced model was set by a successful balance and never
# cleared: after a second model was loaded, the card went on saying that the
# first one "balanced successfully", above the first one's results.


def test_only_the_model_the_attempt_was_for_keeps_its_balance():
    first, second = object(), object()
    assert keeps_its_balance(first, attempt_for=first)
    assert not keeps_its_balance(second, attempt_for=first)
    assert not keeps_its_balance(second, attempt_for=None)
    assert not keeps_its_balance(None, attempt_for=None)


def _server_function(name: str) -> ast.FunctionDef:
    tree = ast.parse(ECOPATH_PAGE.read_text(encoding="utf-8"))
    found = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    assert len(found) == 1, name
    return found[0]


def test_each_attempt_records_the_model_it_is_for():
    balance = _server_function("_balance")
    first = ast.unparse(balance.body[1])  # after the docstring
    assert first == "params_status['attempt_for'] = p"


def test_a_model_that_replaces_the_balanced_one_clears_the_balance():
    forget = _server_function("_forget_the_balance_of_another_model")
    source = ast.unparse(forget)
    assert "keeps_its_balance(params.get(), params_status.get('attempt_for'))" in source
    assert "balanced_model.set(None)" in source
    assert "balance_task_state.set(TaskState(run_id='ecopath-balance-idle'))" in source
    decorators = [ast.unparse(d) for d in forget.decorator_list]
    assert decorators == ["reactive.effect"]
