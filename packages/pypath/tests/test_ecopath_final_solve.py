"""A balance says nothing about a solver that failed when none did.

After its iterations ``rpath`` built the system once more and solved it,
for the debug output only. By then every EE is known, so it is the system
for the biomasses, in which a group that nothing eats or catches (EE 0) has
an empty row: singular in any model with a top predator. The three shipped
examples each have one, and each balance logged the warning "Final solver
failed, falling back to least-squares" on its way to a result the failed
solve had no part in.
"""

import logging

import numpy as np
import pytest

from pypath.core import ecopath
from pypath.core.ecopath import rpath
from pypath.examples import list_example_models, load_example_model

EXAMPLES = [example.name for example in list_example_models()]


@pytest.mark.parametrize("name", EXAMPLES)
def test_a_balance_logs_no_failed_solver(name, caplog):
    with caplog.at_level(logging.DEBUG, logger="pypath.core.ecopath"):
        rpath(load_example_model(name))

    assert [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ] == []


@pytest.mark.parametrize("name", EXAMPLES)
def test_a_balance_solves_only_the_systems_its_result_comes_from(name, monkeypatch):
    """The debug output's system is built and solved when it is asked for."""
    built = []
    real = ecopath._build_balance_system
    monkeypatch.setattr(
        ecopath,
        "_build_balance_system",
        lambda *a, **k: built.append(1) or real(*a, **k),
    )

    plain = rpath(load_example_model(name))
    without = len(built)
    built.clear()
    model, diagnostics = rpath(load_example_model(name), debug=True)

    assert len(built) == without + 1
    assert np.array_equal(model.Biomass, plain.Biomass, equal_nan=True)
    assert np.array_equal(model.EE, plain.EE, equal_nan=True)
    living = int(model.NUM_LIVING)
    assert diagnostics["A"].shape == (living, living)
    assert diagnostics["b_vec"].shape == (living,)
    assert diagnostics["x"].shape == (living,)
    assert np.all(np.isfinite(diagnostics["x"]))
