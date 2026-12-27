"""The Monte Carlo sampler does what its arguments say, or refuses.

``sample_parameters`` had one test of its method, ``method == "lhs"``.
Every other name, "LHS" and a typing error alike, drew plain random
samples without a word. A distribution's ``bounds`` ("hard bounds for
rejection sampling") were read by nothing.
"""

import math

import numpy as np
import pytest
from scipy.stats import lognorm

from pypath.core.montecarlo import MCConfig, run_montecarlo
from pypath.core.pedigree import ScalarDistribution, sample_parameters

N = 40


def _distribution(**kwargs):
    return ScalarDistribution(
        param_name="Biomass", group_idx=0, base_value=2.0, cv=0.5, **kwargs
    )


def _values(method, seed=3, n=N, **kwargs):
    samples = sample_parameters(
        [_distribution(**kwargs)], n, method, np.random.default_rng(seed)
    )
    return np.array([sample[("Biomass", 0)] for sample in samples])


def _strata(values, lower=0.0, upper=1.0):
    """The stratum of [lower, upper) of the distribution each value is in."""
    sigma = math.sqrt(math.log(1 + 0.5**2))
    scale = math.exp(math.log(2.0) - sigma**2 / 2)
    u = (lognorm.cdf(values, s=sigma, scale=scale) - lower) / (upper - lower)
    return np.floor(u * len(values)).astype(int)


def test_latin_hypercube_puts_one_sample_in_each_stratum():
    assert sorted(_strata(_values("lhs"))) == list(range(N))


def test_random_sampling_does_not():
    assert sorted(_strata(_values("random"))) != list(range(N))


@pytest.mark.parametrize("name", ["LHS", "Lhs"])
def test_the_method_is_read_whatever_its_case(name):
    """ "LHS" used to give random samples."""
    assert np.array_equal(_values(name), _values("lhs"))
    assert np.array_equal(_values("RANDOM"), _values("random"))


@pytest.mark.parametrize("name", ["sobol", "latin", "", None])
def test_a_method_the_sampler_does_not_have_is_refused(name):
    with pytest.raises(ValueError, match="'lhs' or 'random'"):
        _values(name)


def test_monte_carlo_refuses_it_before_anything_runs(spatial_scenario):
    params = spatial_scenario[1]
    calls = []
    with pytest.raises(ValueError, match="'lhs' or 'random'"):
        run_montecarlo(
            params,
            MCConfig(n_samples=4, method="sobol", ecopath_only=True),
            progress_callback=lambda done, total: calls.append(done),
        )
    assert calls == []


@pytest.mark.parametrize("method", ["lhs", "random"])
def test_bounds_hold_every_sample(method):
    values = _values(method, bounds=(1.5, 2.5))
    assert values.min() >= 1.5 and values.max() <= 2.5
    # and they are spread over the range, not piled on its ends
    assert np.unique(values).size == N
    assert values.min() < 1.6 and values.max() > 2.4


def test_bounded_latin_hypercube_keeps_its_strata():
    sigma = math.sqrt(math.log(1 + 0.5**2))
    scale = math.exp(math.log(2.0) - sigma**2 / 2)
    lower, upper = lognorm.cdf([1.5, 2.5], s=sigma, scale=scale)
    values = _values("lhs", bounds=(1.5, 2.5))
    assert sorted(_strata(values, lower, upper)) == list(range(N))


def test_a_bounded_distribution_beside_an_unbounded_one():
    """Each column of the hypercube keeps its own distribution."""
    samples = sample_parameters(
        [
            _distribution(),
            ScalarDistribution("PB", 1, base_value=1.0, cv=0.2, bounds=(0.9, 1.1)),
        ],
        N,
        "lhs",
        np.random.default_rng(3),
    )
    assert all(0.9 <= sample[("PB", 1)] <= 1.1 for sample in samples)
    unbounded = np.array([sample[("Biomass", 0)] for sample in samples])
    assert sorted(_strata(unbounded)) == list(range(N))
    assert unbounded.max() > 2.5  # not held by the other's bounds


def test_samples_without_bounds_are_the_ones_drawn_before():
    """Reading the bounds changed no draw of a distribution without any."""
    rng = np.random.default_rng(3)
    sigma = math.sqrt(math.log(1 + 0.5**2))
    expected = rng.lognormal(mean=math.log(2.0) - sigma**2 / 2, sigma=sigma, size=N)
    assert np.array_equal(_values("random"), expected)


@pytest.mark.parametrize("bounds", [(2.5, 1.5), (3.0, 3.0), (-1.0, 0.0), (1e9, 2e9)])
def test_bounds_that_leave_nothing_to_draw_are_refused(bounds):
    with pytest.raises(ValueError, match="bounds"):
        _values("lhs", bounds=bounds)
