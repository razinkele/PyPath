"""SmeltIBM units: the Baltic default allometry and the population-level cap
on intake (prey_available is a rate, per unit area)."""

import numpy as np
import pytest

from pypath.ibm import SmeltIBM, SmeltParams
from pypath.ibm.behavior import ForagingParams, adaptive_forage

N_GROUPS, ZOO = 5, 1


def test_default_allometry_gives_smelt_weights():
    """A 15 cm smelt weighs about 20 g (W ~ 0.006 L^3), not kilograms."""
    bp = SmeltParams.baltic_defaults().bioenerg
    weight = (15.0 / bp.a_length) ** (1.0 / bp.b_length)
    assert 10.0 < weight < 40.0


def _smelt(biomass=0.4):
    p = SmeltParams.baltic_defaults()
    p.foraging.energy_content = np.full(N_GROUPS + 1, 4.0)
    p.foraging.handling_time = np.ones(N_GROUPS + 1)
    ibm = SmeltIBM(3, N_GROUPS, p)
    ibm.initialize_from_ecosim(biomass, {}, n_super_individuals=50)
    return ibm


def _step(ibm, flow):
    prey = np.zeros(N_GROUPS)
    prey[ZOO] = flow
    return ibm.compute_step(prey, 0.0, {"month": 1, "temperature": 10.0}, 1 / 12)


def test_intake_is_capped_at_the_available_flow():
    res = _step(_smelt(), flow=0.6)  # t/yr: 0.05 t this month at most
    assert res.consumption_by_prey[ZOO] == pytest.approx(0.6 / 12, rel=1e-9)


def test_abundant_prey_leaves_appetite_in_charge():
    """Above the cap, intake is the fish's appetite, whatever the flow."""
    a = _step(_smelt(), flow=1e3).consumption_by_prey[ZOO]
    b = _step(_smelt(), flow=1e6).consumption_by_prey[ZOO]
    assert a == pytest.approx(b, rel=1e-9)
    assert a < 1e3 / 12


def test_adaptive_forage_without_cap_allocates_all():
    fp = ForagingParams(energy_content=np.array([1.0, 3.0]), handling_time=np.ones(2))
    out = adaptive_forage({0: 0.1, 1: 0.1}, 2.0, 10.0, fp, cap_by_availability=False)
    assert sum(out.values()) == pytest.approx(2.0)
    assert out[1] == pytest.approx(1.5)
    capped = adaptive_forage({0: 0.1, 1: 0.1}, 2.0, 10.0, fp)
    assert sum(capped.values()) == pytest.approx(0.2)
