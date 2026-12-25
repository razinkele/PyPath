"""Every core test that is not a benchmark is chosen by a workflow.

The CI job and the weekly job each choose their tests by a marker expression.
The two were written at different times, and for a while a test marked
``slow`` and not ``integration`` was chosen by neither: 56 tests ran nowhere.
These tests read the expressions out of the workflow files and try them on
every combination of the two marks, so the gap cannot open again unseen.

Chosen is not run. A chosen test still skips where its library, its database
or its driver is missing, and these tests cannot see that: only a run's own
list of skipped tests can (the weekly job prints it). The CI job installs no
optional library, so there the tests that need geopandas, pyarrow, networkx,
plotly, pyworms or pyobis skip on every push. The weekly job installs the
package's extras and chooses the CI job's tests too, which is where those run.

Tests marked ``benchmark`` are another matter. The benchmark workflow runs
the three of ``tests/benchmarks/test_spatial_benchmarks.py``. The other six
(the continuous path's speed budgets and ten-year costs) are run by no
workflow, which the weekly job chooses: they assert CPU-time ratios, and a
shared runner cannot hold those steady.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest
from _pytest.mark.expression import Expression

WORKFLOWS = Path(__file__).parents[3] / ".github" / "workflows"

pytestmark = pytest.mark.skipif(
    not WORKFLOWS.is_dir(), reason="the workflows are not in this tree"
)

_WHOLE_SUITE_RUN = re.compile(r'pytest packages/pypath/tests [^\n]*?-m "([^"]+)"')


def _expression(workflow: str) -> str:
    """The marker expression of the workflow's run over the core tests."""
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    found = _WHOLE_SUITE_RUN.findall(text)
    assert len(found) == 1, f"{workflow}: one pytest run over the core tests"
    return found[0]


def _takes(expression: str, marks: frozenset[str]) -> bool:
    return Expression.compile(expression).evaluate(lambda name, **_: name in marks)


def _every_marking() -> list[frozenset[str]]:
    marks = ("integration", "slow")
    return [
        frozenset(chosen)
        for n in range(len(marks) + 1)
        for chosen in itertools.combinations(marks, n)
    ]


def test_a_test_is_chosen_by_ci_or_by_the_weekly_job():
    ci = _expression("ci.yml")
    weekly = _expression("integration-tests.yml")
    chosen_nowhere = [
        sorted(marks)
        for marks in _every_marking()
        if not _takes(ci, marks) and not _takes(weekly, marks)
    ]
    assert chosen_nowhere == []


def test_the_weekly_job_chooses_every_test_that_ci_chooses():
    """Else a test that needs an optional library is run by nobody."""
    ci = _expression("ci.yml")
    weekly = _expression("integration-tests.yml")
    only_ci = [
        sorted(marks)
        for marks in _every_marking()
        if _takes(ci, marks) and not _takes(weekly, marks)
    ]
    assert only_ci == []


def test_ci_chooses_no_test_that_calls_a_live_service():
    """A slow server must not fail a build or a release."""
    ci = _expression("ci.yml")
    assert not any(
        _takes(ci, marks) for marks in _every_marking() if "integration" in marks
    )


def test_the_weekly_job_leaves_out_the_benchmarks():
    weekly = _expression("integration-tests.yml")
    assert not any(_takes(weekly, marks | {"benchmark"}) for marks in _every_marking())
