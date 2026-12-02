"""direct_impact_matrix and the unchanged mixed_trophic_impacts."""

import warnings

import numpy as np
import pytest

from pypath.core.analysis import (
    _living_and_bio_groups,
    direct_impact_matrix,
    mixed_trophic_impacts,
)
from pypath.core.ecopath import rpath as run_rpath
from pypath.examples import list_example_models, load_example_model
from tests.continuous_support import needs_reco, reco_plain


def _mti_reference(rpath):
    """Frozen copy of mixed_trophic_impacts before the refactor."""
    types = np.asarray(rpath.type, dtype=float)
    n = len(types)
    living, bio = _living_and_bio_groups(rpath)
    dead = np.flatnonzero(types == 2)
    fleets = np.flatnonzero(types == 3)
    biomass = np.asarray(rpath.Biomass, dtype=float)
    qb = np.asarray(rpath.QB, dtype=float)
    landings = np.asarray(rpath.Landings, dtype=float)[:n]
    discards = np.asarray(rpath.Discards, dtype=float)[:n]

    # Diet composition [prey, predator] over every group: the living
    # predators' diets without the import row, the fleets' landings;
    # each column then sums to 1
    dcc = np.zeros((n, n))
    diet = np.nan_to_num(np.asarray(rpath.DC, dtype=float))
    for col, pred in enumerate(living[: diet.shape[1]]):
        dcc[bio, pred] = diet[bio, col]
    for k, fleet in enumerate(fleets[: landings.shape[1]]):
        dcc[:, fleet] = landings[:, k]
    with np.errstate(divide="ignore", invalid="ignore"):
        dcc = dcc / dcc.sum(axis=0)
    dcc[~np.isfinite(dcc)] = 0.0

    # Flows [prey, predator]: consumption by the living groups, landings
    # plus discards by the fleets; none to detritus
    flows = np.zeros((n, n))
    for pred in living:
        flows[bio, pred] = biomass[pred] * qb[pred] * dcc[bio, pred]
    for k, fleet in enumerate(fleets[: landings.shape[1]]):
        flows[:, fleet] = landings[:, k] + discards[:, k]
    flows[:, dead] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        fc = flows / flows.sum(axis=1, keepdims=True)
    fc[~np.isfinite(fc)] = 0.0

    direct = dcc - fc.T
    eye = np.eye(n)
    # MASS::ginv's tolerance, as Rpath
    mti = np.linalg.pinv(eye - direct, rcond=np.sqrt(np.finfo(float).eps)) - eye
    mti[dead, dead] = 0.0
    return mti


def _models():
    out = []
    for ex in list_example_models():
        params = load_example_model(ex.name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.append(pytest.param(run_rpath(params), id=ex.name))
    return out


@pytest.fixture(scope="module")
def reco():
    return reco_plain()[0]


@needs_reco
def test_mti_unchanged_bitwise_reco(reco):
    assert np.array_equal(mixed_trophic_impacts(reco), _mti_reference(reco))


@pytest.mark.parametrize("model", _models())
def test_mti_unchanged_bitwise_examples(model):
    assert np.array_equal(mixed_trophic_impacts(model), _mti_reference(model))


def _check_reproduces(model):
    direct = direct_impact_matrix(model)
    n = len(model.type)
    assert direct.shape == (n, n)
    eye = np.eye(n)
    mti = np.linalg.pinv(eye - direct, rcond=np.sqrt(np.finfo(float).eps)) - eye
    dead = np.flatnonzero(np.asarray(model.type, dtype=float) == 2)
    mti[dead, dead] = 0.0
    assert np.array_equal(mti, mixed_trophic_impacts(model))


@needs_reco
def test_direct_matrix_reproduces_mti_reco(reco):
    _check_reproduces(reco)


@pytest.mark.parametrize("model", _models())
def test_direct_matrix_reproduces_mti_examples(model):
    _check_reproduces(model)
