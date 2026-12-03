"""VisitorSmeltIBM: arrivals of adult age, emigration, no spawning."""

import numpy as np
import pytest

from pypath.ibm import SmeltParams, VisitorSmeltIBM

N_GROUPS, ZOO = 5, 1


def _visitor(**kw):
    p = SmeltParams.baltic_defaults()
    p.foraging.energy_content = np.full(N_GROUPS + 1, 4.0)
    p.foraging.handling_time = np.ones(N_GROUPS + 1)
    return VisitorSmeltIBM(3, N_GROUPS, p, **kw)


def test_starts_with_adults_of_arrival_age():
    v = _visitor(arrival_ages=(2.0, 4.0))
    v.initialize_from_ecosim(0.4, {}, n_super_individuals=30)
    assert v.get_aggregate_biomass() == pytest.approx(0.4)
    ages = [f.age for f in v.individuals]
    assert min(ages) >= 2.0 and max(ages) <= 4.0
    assert all(f.is_mature for f in v.individuals)


def test_arrivals_join_as_new_fish():
    v = _visitor(cohorts_per_arrival=5)
    v.initialize_from_ecosim(0.4, {}, n_super_individuals=10)
    v.apply_migration(immigration=1.2, emigration_rate=0.0, dt=1 / 12)
    assert len(v.individuals) == 15
    assert v.get_aggregate_biomass() == pytest.approx(0.5)


def test_emigration_thins_every_fish():
    v = _visitor()
    v.initialize_from_ecosim(0.4, {}, n_super_individuals=10)
    v.apply_migration(immigration=0.0, emigration_rate=2.4, dt=1 / 12)
    assert v.get_aggregate_biomass() == pytest.approx(0.4 * np.exp(-0.2))


def test_nobody_spawns_here():
    v = _visitor()
    assert v.params.spawn_in_system is False
    v.initialize_from_ecosim(0.4, {}, n_super_individuals=20)
    prey = np.zeros(N_GROUPS)
    prey[ZOO] = 0.6
    for month in (3, 4, 5):  # Baltic smelt spawn in spring
        res = v.compute_step(prey, 0.0, {"month": month, "temperature": 6.0}, 1 / 12)
        assert res.recruitment_count == 0


def test_arrival_ages_checked():
    with pytest.raises(ValueError, match="arrival_ages"):
        _visitor(arrival_ages=(0.0, 3.0))
    with pytest.raises(ValueError, match="arrival_ages"):
        _visitor(arrival_ages=(2.0, 50.0))
