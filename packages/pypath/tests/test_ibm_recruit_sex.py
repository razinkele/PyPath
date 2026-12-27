"""A recruit's sex comes from the generator its IBM is seeded with.

The smelt IBM draws everything it draws from one seeded NumPy generator,
except a recruit's sex, which ``create_recruits`` took from Python's global
``random``. Two runs of one model therefore gave their recruits different
sexes, and from the first year those recruits spawn the runs differ.
"""

import numpy as np

from pypath.ibm.reproduction import create_recruits
from pypath.ibm.smelt import SmeltIBM, SmeltParams


def _recruits(rng, n=64):
    return create_recruits(
        total_eggs=1_000_000.0,
        spawn_day=100.0,
        zoo_peak_day=100.0,
        patch_idx=0,
        next_id=0,
        params=SmeltParams.baltic_defaults().reproduction,
        n_super_individuals=n,
        rng=rng,
    )


def test_recruits_take_their_sex_from_the_generator_given():
    sexes = [r.sex for r in _recruits(np.random.default_rng(7))]

    assert sexes == np.random.default_rng(7).integers(0, 2, size=64).tolist()
    assert set(sexes) == {0, 1}
    assert all(type(sex) is int for sex in sexes)


def test_recruits_without_a_generator_still_get_a_sex():
    assert {r.sex for r in _recruits(None, n=200)} == {0, 1}


def _sexes_of_the_recruits(months=24):
    """The default smelt IBM, stepped through two years of good food."""
    ibm = SmeltIBM(group_index=2, n_groups=5, params=SmeltParams.baltic_defaults())
    ibm.initialize_from_ecosim(2.0, {}, n_super_individuals=200)
    prey = np.zeros(5)
    prey[1] = 10.0
    seen = {individual.id for individual in ibm.individuals}
    sexes = []
    for month in range(months):
        forcing = {"temperature": 12.0, "month": month % 12 + 1, "zoo_peak_day": 120.0}
        ibm.compute_step(prey, predation_pressure=0.1, env_forcing=forcing, dt=1 / 12)
        new = [i for i in ibm.individuals if i.id not in seen]
        seen.update(i.id for i in new)
        sexes.extend(i.sex for i in new)
    return sexes


def test_two_runs_of_the_smelt_ibm_give_their_recruits_the_same_sexes():
    first = _sexes_of_the_recruits()
    second = _sexes_of_the_recruits()

    assert len(first) > 100 and set(first) == {0, 1}
    assert first == second
