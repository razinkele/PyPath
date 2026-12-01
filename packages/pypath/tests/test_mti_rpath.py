"""Mixed trophic impacts against Rpath 1.2.0, whose MTI() matches EwE.

References made by scripts/extract_rpath_mti.R (README in
data/rpath_reference): REco as shipped, and REco with Seals taking 30 % of
their diet as import.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pypath.core.analysis import keystoneness_index, mixed_trophic_impacts
from pypath.core.ecopath import rpath
from pypath.core.params import create_rpath_params

REF = Path(__file__).parent / "data" / "rpath_reference"
MTI_DIR = REF / "mti"
CASES = ["reco", "reco_import"]


def _model(case):
    model_df = pd.read_csv(REF / "ecopath" / "model_params.csv")
    params = create_rpath_params(model_df["Group"].tolist(), model_df["Type"].tolist())
    params.model = model_df
    params.diet = pd.read_csv(MTI_DIR / f"diet_{case}.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(params)


@pytest.mark.parametrize("case", CASES)
def test_the_inputs_are_rpaths(case):
    model = _model(case)
    ref = pd.read_csv(MTI_DIR / f"inputs_{case}.csv")
    assert list(model.Group) == ref["Group"].tolist()
    np.testing.assert_allclose(model.Biomass, ref["Biomass"], rtol=1e-9)
    np.testing.assert_allclose(model.QB, ref["QB"], rtol=1e-9)
    np.testing.assert_allclose(model.Landings.sum(axis=1), ref["Landings"], rtol=1e-9)
    np.testing.assert_allclose(model.Discards.sum(axis=1), ref["Discards"], rtol=1e-9)


@pytest.mark.parametrize("case", CASES)
def test_mti_matches_rpath_1_2_0(case):
    model = _model(case)
    ref = pd.read_csv(MTI_DIR / f"mti_{case}.csv", index_col=0)
    mti = mixed_trophic_impacts(model)
    # every group, fleets included, in model order; rows impact columns
    assert mti.shape == (model.NUM_GROUPS, model.NUM_GROUPS)
    assert list(ref.index) == list(model.Group)
    np.testing.assert_allclose(mti, ref.to_numpy(), rtol=1e-7, atol=1e-10)


def test_keystoneness_has_a_value_per_living_group_only():
    model = _model("reco")
    ks = keystoneness_index(model)
    assert ks.shape == (model.NUM_GROUPS,)
    living = np.asarray(model.type) < 2
    assert np.all(np.isfinite(ks[living]))
    assert np.all(np.isnan(ks[~living]))  # detritus and fleets
