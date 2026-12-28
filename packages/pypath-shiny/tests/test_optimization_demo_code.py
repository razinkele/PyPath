"""The optimisation demo's code sample is code that the library can run.

The sample, shown on the page and offered for download, imported
``bayesian_optimize_ecosim`` from ``pypath.core.optimization``. No such
function exists: the library's optimiser is the ``EcosimOptimizer`` class,
with other arguments, so the downloaded script failed on its first line.
"""

import ast
import importlib
import inspect
import itertools
from pathlib import Path

import pytest
from pypath.core.optimization import EcosimOptimizer

import pypath_shiny.pages as pages_pkg
from pypath_shiny.pages.optimization_demo import build_optimization_code

DEMO_PAGE = Path(pages_pkg.__file__).parent / "optimization_demo.py"

PARAMETERS = ["vulnerabilities", "search_rates", "Q0", "mortality"]
OBJECTIVES = ["rmse", "nrmse", "mape", "mae", "loglik"]
ACQUISITIONS = ["EI", "UCB", "PI"]
EVERY_CHOICE = list(itertools.product(PARAMETERS, OBJECTIVES, ACQUISITIONS))


def _code(parameter="vulnerabilities", objective="nrmse", acquisition="EI", **kw):
    kw.setdefault("n_iterations", 30)
    kw.setdefault("n_initial", 10)
    return build_optimization_code(parameter, objective, acquisition=acquisition, **kw)


def _calls(tree, name):
    """Calls of ``name(...)`` or ``<something>.name(...)``."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if called == name:
            found.append(node)
    return found


@pytest.mark.parametrize("parameter, objective, acquisition", EVERY_CHOICE)
def test_everything_the_sample_imports_from_the_library_exists(
    parameter, objective, acquisition
):
    tree = ast.parse(_code(parameter, objective, acquisition))
    imported = [
        (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module.startswith("pypath")
        for alias in node.names
    ]
    assert imported, "the sample imports nothing from the library"
    for module, name in imported:
        assert hasattr(importlib.import_module(module), name), f"{module}.{name}"


@pytest.mark.parametrize("parameter, objective, acquisition", EVERY_CHOICE)
def test_the_optimiser_is_called_with_arguments_it_has(
    parameter, objective, acquisition
):
    tree = ast.parse(_code(parameter, objective, acquisition))
    (made,) = _calls(tree, "EcosimOptimizer")
    (run,) = _calls(tree, "optimize")
    constructor = set(inspect.signature(EcosimOptimizer.__init__).parameters)
    optimize = set(inspect.signature(EcosimOptimizer.optimize).parameters)
    assert {k.arg for k in made.keywords} <= constructor
    assert {k.arg for k in run.keywords} <= optimize


@pytest.mark.parametrize("objective", ["nrmse", "mape", "loglik"])
def test_an_objective_the_library_has_is_passed_by_name(objective):
    assert f'objective="{objective}"' in _code(objective=objective)


@pytest.mark.parametrize("objective", ["rmse", "mae"])
def test_an_objective_the_library_lacks_is_written_out_as_a_function(objective):
    tree = ast.parse(_code(objective=objective))
    defined = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert defined == [objective]
    (made,) = _calls(tree, "EcosimOptimizer")
    passed = {k.arg: ast.unparse(k.value) for k in made.keywords}
    assert passed["objective"] == objective  # the function, not a string


def test_the_sliders_set_the_number_of_evaluations():
    code = _code(n_iterations=45, n_initial=8)
    assert "n_calls=45" in code and "n_initial_points=8" in code


def test_no_more_starting_points_than_evaluations():
    assert "n_initial_points=10" in _code(n_iterations=10, n_initial=20)


def test_vulnerability_is_tuned_without_a_remark():
    code = _code("vulnerabilities")
    assert '{"vulnerability": (1.0, 5.0)}' in code
    assert "cannot tune" not in code


@pytest.mark.parametrize(
    "parameter, called",
    [
        ("search_rates", "search rates"),
        ("Q0", "feeding time"),
        ("mortality", "mortality rates"),
    ],
)
def test_a_parameter_the_optimiser_cannot_tune_is_said_so(parameter, called):
    code = _code(parameter)
    assert f"EcosimOptimizer cannot tune {called}" in code
    assert '{"vulnerability": (1.0, 5.0)}' in code


def test_the_acquisition_function_is_said_to_be_the_page_s_only():
    code = _code(acquisition="UCB")
    assert "acquisition" not in ast.unparse(ast.parse(code))  # not in the code
    assert "UCB" in code and "has no such option" in code  # in a comment


def test_no_snippet_on_the_page_uses_the_interface_that_does_not_exist():
    page = DEMO_PAGE.read_text(encoding="utf-8")
    for gone in ("bayesian_optimize_ecosim", "param_config", "log_file"):
        assert gone not in page, gone


def test_the_help_s_own_snippet_uses_the_real_interface():
    page = DEMO_PAGE.read_text(encoding="utf-8")
    assert "from pypath.core.optimization import EcosimOptimizer" in page
    assert "optimizer.optimize(" in page


def test_the_sample_runs_and_finds_the_known_answer(monkeypatch):
    """The whole script, as downloaded, with the fewest evaluations."""
    pytest.importorskip("skopt")  # the optimiser's own, optional, library
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg", force=True)
    names: dict = {}
    exec(compile(_code(n_iterations=12, n_initial=5), "<sample>", "exec"), names)
    best = names["result"].best_params["vulnerability"]
    assert 1.0 <= best <= 5.0
    assert abs(best - 3.0) < 1.0  # the "observations" were made with 3
    assert names["fitted_run"].annual_Biomass.shape[0] == len(names["years"])
