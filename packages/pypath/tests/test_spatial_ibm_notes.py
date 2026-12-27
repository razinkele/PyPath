"""A run on a grid says what it does differently with IBM groups.

``rsim_run`` steps an IBM group once a month. A run on a grid still steps it
at every evaluation of the derivative, in every patch, so its biomass there
is not ``rsim_run``'s, on one patch either. The run is not refused (the
spatial IBM machinery is built on it): it says so in a warning and in its
notes.
"""

import warnings

import numpy as np
import pytest

from pypath.spatial import EcospaceParams, create_1d_grid, rsim_run_spatial
from tests.ibm_toy_support import SMELT, ZOO, StubIBM, _scenario
from tests.spatial_chain_support import chain_scenario, run_on_grid

COD = 4


def _with_a_stub_ibm():
    scenario, model = _scenario(years=2)
    stub = StubIBM(model.NUM_GROUPS)
    scenario.params.ibm_groups = {SMELT: stub}
    return scenario, stub


def _chain_of(scenario, n_patches):
    ng = scenario.params.NUM_GROUPS + 1
    return EcospaceParams(
        grid=create_1d_grid(n_patches=n_patches, spacing=1.0),
        habitat_preference=np.ones((ng, n_patches)),
        habitat_capacity=np.ones((ng, n_patches)),
        dispersal_rate=np.full(ng, 2.0),
        advection_enabled=np.zeros(ng, dtype=bool),
        gravity_strength=np.zeros(ng),
    )


def _notes_about(out, word):
    return [note for note in out.notes if word in note]


def test_a_grid_run_steps_an_ibm_group_more_than_once_a_month():
    """What the note is about: 24 months, and far more than 24 steps."""
    scenario, stub = _with_a_stub_ibm()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rsim_run_spatial(scenario, ecospace=_chain_of(scenario, 3))

    assert stub.calls > 24 * 3


def test_a_grid_run_with_an_ibm_group_says_how_it_is_stepped():
    scenario, _ = _with_a_stub_ibm()

    with pytest.warns(UserWarning, match="Smelt.*every evaluation of the derivative"):
        out = rsim_run_spatial(scenario, ecospace=_chain_of(scenario, 3))

    (note,) = _notes_about(out, "IBM")
    assert "Smelt" in note and "once a month" in note


def test_a_forced_biomass_is_not_held_beside_an_ibm_group_and_the_run_says_so():
    scenario, _ = _with_a_stub_ibm()
    scenario.forcing.ForcedBio[6:, COD] = 1.0  # the base is 2.0

    with pytest.warns(UserWarning, match="Biomass forcing of.*Cod.*is not held"):
        out = rsim_run_spatial(scenario, ecospace=_chain_of(scenario, 3))

    assert len(_notes_about(out, "Biomass forcing")) == 1
    cod = np.asarray(out.out_Biomass)[7:, COD]
    assert not np.allclose(cod, 1.0, rtol=1e-3)


def test_a_grid_run_without_ibm_groups_has_no_such_note():
    scenario = chain_scenario()
    scenario.forcing.ForcedBio[6:, ZOO] = 9.0

    out = run_on_grid(scenario)

    assert not _notes_about(out, "IBM")
    assert not _notes_about(out, "Biomass forcing")
