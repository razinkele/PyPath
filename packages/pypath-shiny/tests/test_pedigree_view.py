"""The Ecopath page's Pedigree tab tables (services/pedigree_view.py)."""

import numpy as np
import pandas as pd
import pytest
from pypath.core.params import create_rpath_params

from pypath_shiny.services.pedigree_view import (
    has_ewe_pedigree,
    pedigree_cv_table,
    pedigree_index_table,
    pedigree_summary,
)


def _model():
    params = create_rpath_params(["Fish", "Phyto", "Detritus", "Trawl"], [0, 1, 2, 3])
    params.model["Trawl"] = [1.0, 0.0, 0.0, np.nan]
    params.pedigree.loc[0, ["Biomass", "PB", "Trawl"]] = [0.15, 0.1, 0.25]
    params.pedigree_index_values = pd.DataFrame(
        {
            "Group": ["Fish", "Phyto", "Detritus", "Trawl"],
            "Biomass": [1.0, 0.4, np.nan, np.nan],
            "PB": [0.8, np.nan, np.nan, np.nan],
            "QB": [np.nan] * 4,
            "Diet": [0.2, np.nan, np.nan, np.nan],
            "Catch": [0.5, np.nan, np.nan, np.nan],
        }
    )
    return params


def test_has_ewe_pedigree():
    assert has_ewe_pedigree(_model())
    plain = create_rpath_params(["Fish", "Detritus"], [0, 2])
    assert not has_ewe_pedigree(plain)
    plain.pedigree_index_values = pd.DataFrame(
        {"Group": ["Fish", "Detritus"], "Biomass": [np.nan, np.nan]}
    )
    assert not has_ewe_pedigree(plain)


def test_index_table_leaves_out_fleets():
    df = pedigree_index_table(_model())
    assert df["Group"].tolist() == ["Fish", "Phyto", "Detritus"]
    assert list(df.columns) == ["Group", "B", "P/B", "Q/B", "Diet", "Catch"]
    assert df.loc[0, "B"] == pytest.approx(1.0)
    assert df.loc[0, "Catch"] == pytest.approx(0.5)
    assert np.isnan(df.loc[1, "P/B"])


def test_cv_table_takes_catch_from_the_fleet_column():
    df = pedigree_cv_table(_model())
    assert df.loc[0, "B"] == pytest.approx(0.15)
    assert df.loc[0, "P/B"] == pytest.approx(0.1)
    assert df.loc[0, "Catch"] == pytest.approx(0.25)
    # unassigned inputs keep the default CV
    assert df.loc[1, "B"] == pytest.approx(1.0)
    # blank where nothing is sampled: producer Q/B and diet, detritus P/B and
    # Q/B, catch of groups without catch
    assert np.isnan(df.loc[1, "Q/B"]) and np.isnan(df.loc[1, "Diet"])
    assert np.isnan(df.loc[2, "P/B"]) and np.isnan(df.loc[2, "Q/B"])
    assert np.isnan(df.loc[1, "Catch"]) and np.isnan(df.loc[2, "Catch"])
    assert df.loc[1, "P/B"] == pytest.approx(1.0)


def test_summary_is_the_model_pedigree_index():
    res = pedigree_summary(_model())
    # Fish B, PB, QB (0), Diet, Catch; Phyto B, Diet (0)
    assert res.n_inputs == 7
    assert res.n_unassigned == 2
    assert res.mean_index == pytest.approx((1.0 + 0.8 + 0.2 + 0.5 + 0.4) / 7)
    assert pedigree_summary(create_rpath_params(["Fish", "Detritus"], [0, 2])) is None
