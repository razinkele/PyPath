"""Adult SmeltIBM appetite against temperature (TemperatureResponse)."""

import numpy as np
import pytest

from pypath.ibm import SmeltIBM, SmeltParams
from pypath.ibm.bioenergetics import TemperatureResponse, thornton_lessem

SMELT = dict(CQ=3.0, CTO=10.0, CTM=12.0, CTL=18.0, CK1=0.4, CK4=0.01)


def test_factor_is_one_at_reference_and_follows_the_dome():
    r = TemperatureResponse(**SMELT, t_ref=10.0)
    assert r.factor(10.0) == pytest.approx(1.0)
    # the shape between CQ and CTL is thornton_lessem's, rescaled
    ref = thornton_lessem(10.0, **SMELT)
    for t in (4.0, 8.0, 13.0, 16.0):
        assert r.factor(t) == pytest.approx(thornton_lessem(t, **SMELT) / ref)


def test_curve_ends_at_ck1_and_ck4():
    r = TemperatureResponse(**SMELT, t_ref=10.0)
    ref = thornton_lessem(10.0, **SMELT)
    assert r.factor(3.0) * ref == pytest.approx(0.4, rel=0.05)
    assert r.factor(18.0) * ref == pytest.approx(0.01, rel=0.05)


def test_below_cq_appetite_falls_but_does_not_vanish():
    """Fish Bioenergetics evaluates the dome below CQ: winter feeding stays."""
    r = TemperatureResponse(**SMELT, t_ref=10.0)
    assert 0.0 < r.factor(0.5) < r.factor(2.0) < r.factor(3.0)
    assert r.factor(0.5) == pytest.approx(0.128, abs=0.002)


def test_bad_curves_refused():
    with pytest.raises(ValueError, match="t_ref"):
        TemperatureResponse(**SMELT, t_ref=25.0)
    with pytest.raises(ValueError):
        TemperatureResponse(**{**SMELT, "CK1": 1.5})


def _appetite(params, temp):
    params.foraging.energy_content = np.full(6, 4.0)
    params.foraging.handling_time = np.ones(6)
    ibm = SmeltIBM(3, 5, params)
    ibm.initialize_from_ecosim(0.4, {}, n_super_individuals=50)
    prey = np.zeros(5)
    prey[1] = 1e6  # plenty: intake is the appetite
    res = ibm.compute_step(prey, 0.0, {"month": 7, "temperature": temp}, 1 / 12)
    return res.consumption_by_prey.sum()


def test_baltic_defaults_eat_less_in_cold_water():
    cold = _appetite(SmeltParams.baltic_defaults(), 0.5)
    ref = _appetite(SmeltParams.baltic_defaults(), 10.0)
    assert cold / ref == pytest.approx(0.128, abs=0.01)


def test_none_keeps_the_temperature_free_appetite():
    def free():
        p = SmeltParams.baltic_defaults()
        p.adult_appetite_temperature = None
        return p

    assert _appetite(free(), 0.5) == pytest.approx(_appetite(free(), 10.0))
    assert _appetite(free(), 10.0) == pytest.approx(
        _appetite(SmeltParams.baltic_defaults(), 10.0)
    )


def test_curve_cannot_change_after_construction():
    """The normalisation is cached, so the parameters are frozen."""
    import dataclasses

    r = TemperatureResponse(**SMELT, t_ref=10.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.t_ref = 8.0
    moved = dataclasses.replace(r, t_ref=8.0)
    assert moved.factor(8.0) == pytest.approx(1.0)
