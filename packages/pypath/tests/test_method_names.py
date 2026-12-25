"""Every runner reads the integration method's name the same way.

``rsim_run`` takes the name in any case and its default is spelled
``"RK4"``. ``run_ecosim`` compared with ``"rk4"`` in lower case and took
everything else for Adams-Bashforth, so the spelling ``rsim_run`` uses, and
any misspelling, silently ran the other method. ``rsim_run_spatial`` did the
reverse: it refused ``"rk4"`` and named RK4 as the one it has.
"""

import copy
from unittest.mock import patch

import numpy as np
import pytest

from pypath.core.ecosim_deriv import run_ecosim
from pypath.spatial.integration import rsim_run_spatial

START = np.array([0.0, 100.0, 20.0])
RATE = 1.2


def _decay(state, *args, **kwargs):
    """A derivative on which the two methods differ: plain decay."""
    return -RATE * np.asarray(state, dtype=float)


def _end(method):
    params = {
        "NUM_GROUPS": 2,
        "NUM_LIVING": 2,
        "NoIntegrate": np.zeros(3),
        "Bbase": START.copy(),
    }
    with patch("pypath.core.ecosim_deriv.deriv_vector", side_effect=_decay):
        return run_ecosim(START, params, {}, {}, years=1.0, method=method)["biomass"][
            -1, 1:
        ]


def test_the_two_methods_differ_on_this_derivative():
    """Without this the tests below could not tell which method ran."""
    assert not np.allclose(_end("rk4"), _end("ab"), rtol=1e-6, atol=0)
    # twelve RK4 steps of a decay of 1.2 a year are exact to seven places
    assert _end("rk4") == pytest.approx(START[1:] * np.exp(-RATE), rel=2e-6)


@pytest.mark.parametrize("name", ["RK4", "Rk4"])
def test_run_ecosim_takes_rk4_in_any_case(name):
    assert np.array_equal(_end(name), _end("rk4"))


@pytest.mark.parametrize("name", ["AB", "Ab"])
def test_run_ecosim_takes_adams_bashforth_in_any_case(name):
    assert np.array_equal(_end(name), _end("ab"))


@pytest.mark.parametrize("name", ["euler", "lsoda", "", "rk"])
def test_run_ecosim_refuses_a_method_it_does_not_have(name):
    with pytest.raises(ValueError, match="'rk4' or 'ab'"):
        _end(name)


def _grid_run(scenario, ecospace, method):
    return rsim_run_spatial(
        copy.deepcopy(scenario),
        ecospace=copy.deepcopy(ecospace),
        years=range(1, 2),
        method=method,
    )


@pytest.mark.parametrize("name", ["rk4", "Rk4"])
def test_a_grid_run_takes_rk4_in_any_case(name, spatial_scenario, simple_ecospace):
    scenario, _ = spatial_scenario
    expected = _grid_run(scenario, simple_ecospace, "RK4")
    got = _grid_run(scenario, simple_ecospace, name)
    assert np.array_equal(got.out_Biomass, expected.out_Biomass)


@pytest.mark.parametrize("name", ["AB", "ab", "lsoda"])
def test_a_grid_run_refuses_any_other_method(name, spatial_scenario, simple_ecospace):
    scenario, _ = spatial_scenario
    with pytest.raises(ValueError, match="RK4"):
        _grid_run(scenario, simple_ecospace, name)
