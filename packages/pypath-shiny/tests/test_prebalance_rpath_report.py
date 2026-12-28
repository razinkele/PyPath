"""The Rpath diagnostics button's report is made off the event loop.

The button ran the verification script in a child process, for up to 30 s,
inside a reactive effect: on the one event loop every session of the app
shares. The script takes about 0.4 s where it exists; a child that does not
return held every session for the half minute. Where the app is installed
from a package there is no script and no reference data, and the button
then showed a Python ``TypeError`` in place of its report.

The page now hands the report to a worker thread
(``services.io_tasks.blocking_task``) and shows it when it is ready.
"""

import ast
import json
from pathlib import Path

import pytest

import pypath_shiny.pages as pages_pkg
from pypath_shiny.pages import prebalance

PAGE = Path(pages_pkg.__file__).parent / "prebalance.py"

# Cross-package path: the reference diagnostics live in the core package's
# test data, present in the monorepo and absent from an installed app.
_DIAG_DIR = (
    Path(__file__).parent.parent.parent
    / "pypath"
    / "tests"
    / "data"
    / "rpath_reference"
    / "ecosim"
    / "diagnostics"
)


def _server():
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    (server,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "prebalance_server"
    ]
    return server


def _calls(node, name):
    return [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == name
    ]


def test_an_installed_app_says_there_is_nothing_to_verify():
    report = prebalance.rpath_diagnostics_report(None)

    assert report["note"] is None
    assert report["returncode"] == -1
    assert "source checkout" in report["output"]


def test_a_folder_that_is_not_there_is_reported_not_raised(tmp_path):
    report = prebalance.rpath_diagnostics_report(tmp_path / "nowhere")

    assert report["note"] is None
    assert report["output"] == "diagnostics directory not found"


def _no_source_checkout() -> bool:
    """The script and its data come with the repository only; the page finds
    the script from where the app's package lies."""
    script = prebalance._VERIFY_SCRIPT
    return not _DIAG_DIR.exists() or script is None or not script.exists()


@pytest.mark.skipif(_no_source_checkout(), reason="needs a source checkout")
def test_the_report_has_the_note_and_the_script_s_output():
    report = prebalance.rpath_diagnostics_report(_DIAG_DIR)

    assert report["returncode"] == 0
    assert "Verification passed" in report["output"]
    meta = json.loads((_DIAG_DIR / "meta.json").read_text(encoding="utf-8"))
    assert report["note"] == meta.get("note")


def test_the_report_carries_the_data_s_note(monkeypatch, tmp_path):
    (tmp_path / "meta.json").write_text(
        json.dumps({"qq_provided": False, "note": "QQ left out on purpose"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        prebalance,
        "run_verify_rpath",
        lambda diag_dir: {"returncode": 0, "output": "checked"},
    )

    report = prebalance.rpath_diagnostics_report(tmp_path)

    assert report == {
        "returncode": 0,
        "note": "QQ left out on purpose",
        "output": "checked",
    }


def test_a_script_that_gave_no_output_is_said_to_have_given_none(monkeypatch, tmp_path):
    """A script stopped at its time limit leaves no output: the dialog said
    nothing at all then."""
    monkeypatch.setattr(
        prebalance,
        "run_verify_rpath",
        lambda diag_dir: {"returncode": -2, "output": "", "error": "timeout"},
    )

    report = prebalance.rpath_diagnostics_report(tmp_path)

    assert report["returncode"] == -2
    assert report["output"] == "The verification script gave no output (timeout)."


def test_the_page_makes_the_report_on_a_worker_thread():
    server = _server()

    (task,) = _calls(server, "blocking_task")
    assert [arg.id for arg in task.args] == ["rpath_diagnostics_report"]
    # nothing in the server runs the script, or makes the report, itself
    assert _calls(server, "run_verify_rpath") == []
    assert _calls(server, "rpath_diagnostics_report") == []


def test_the_button_starts_the_report_and_another_effect_shows_it():
    server = _server()
    functions = {n.name: n for n in ast.walk(server) if isinstance(n, ast.FunctionDef)}

    start = functions["_start_rpath_report"]
    assert any(
        isinstance(n, ast.Attribute) and n.attr == "invoke" for n in ast.walk(start)
    )
    assert _calls(start, "task_outcome") == []
    show = functions["_show_rpath_report"]
    assert len(_calls(show, "task_outcome")) == 1
    assert not any(
        isinstance(n, ast.Attribute) and n.attr == "invoke" for n in ast.walk(show)
    )
