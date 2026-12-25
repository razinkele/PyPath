"""What PyPath exports for EwE, PyPath reads back.

The export writes a native database where a Microsoft Access driver is
installed, and everywhere else a bundle of CSV tables (``.ewecsv.zip``):
that is every Linux install. Nothing could read the bundle, so no test
ever compared an export with the model it came from. These do.
"""

import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

from pypath.core.ecopath import rpath
from pypath.examples import list_example_models, load_example_model
from pypath.io.ewe_writer import export_model_to_ewe
from pypath.io.ewemdb import (
    EwEDatabaseError,
    list_ewemdb_tables,
    read_ewemdb,
    read_ewemdb_table,
)

EXAMPLES = [model.name for model in list_example_models()]


def _balance(params):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(params)


def _bundle(model, tmp_path, name="model", **kwargs):
    path = tmp_path / f"{name}.ewecsv.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        export_model_to_ewe(model, str(path), backend="csv", **kwargs)
    return str(path)


def _read(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_ewemdb(path)


def _numbers(frame, column):
    if column not in frame.columns:
        return np.zeros(len(frame))
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0).to_numpy(float)


def _assert_same_model(read_back, params):
    """Groups, inputs, catches, detritus fates and diets are the model's."""
    model, back = params.model, read_back.model
    assert list(back["Group"]) == list(model["Group"])
    fleets = list(model.loc[model["Type"] == 3, "Group"])
    pools = list(model.loc[model["Type"] == 2, "Group"])
    columns = ["Type", "Biomass", "PB", "QB", "EE", "BioAcc", "Unassim", "DetInput"]
    columns += fleets + [f"{fleet}.disc" for fleet in fleets] + pools
    for column in columns:
        if column not in model.columns:
            continue
        expected = pd.to_numeric(model[column], errors="coerce").to_numpy(float)
        found = pd.to_numeric(back[column], errors="coerce").to_numpy(float)
        if column in fleets or column.endswith(".disc") or column in pools:
            expected, found = np.nan_to_num(expected), np.nan_to_num(found)
        np.testing.assert_allclose(
            found, expected, rtol=1e-6, atol=1e-12, equal_nan=True, err_msg=column
        )
    assert list(read_back.diet["Group"]) == list(params.diet["Group"])
    assert list(read_back.diet.columns) == list(params.diet.columns)
    np.testing.assert_allclose(
        read_back.diet.drop(columns="Group").fillna(0.0).to_numpy(float),
        params.diet.drop(columns="Group").fillna(0.0).to_numpy(float),
        rtol=1e-6,
        atol=1e-12,
    )


# --- the bundle is read like a database -------------------------------------


def test_a_bundle_lists_its_tables(tmp_path):
    path = _bundle(load_example_model("Central_Baltic"), tmp_path)

    tables = list_ewemdb_tables(path)

    assert {"EcopathGroup", "EcopathDietComp", "EcopathFleet", "EcopathCatch"} <= set(
        tables
    )
    assert "manifest" not in tables


def test_a_table_of_a_bundle_is_read(tmp_path):
    params = load_example_model("Central_Baltic")
    path = _bundle(params, tmp_path)

    groups = read_ewemdb_table(path, "EcopathGroup")
    two = read_ewemdb_table(path, "EcopathGroup", columns=["GroupID", "GroupName"])

    living_and_dead = list(params.model.loc[params.model["Type"] != 3, "Group"])
    assert list(groups["GroupName"]) == living_and_dead
    assert list(two.columns) == ["GroupID", "GroupName"]


def test_a_table_the_bundle_does_not_have_is_an_error(tmp_path):
    path = _bundle(load_example_model("Central_Baltic"), tmp_path)

    with pytest.raises(EwEDatabaseError, match="has no table 'EcospaceScenario'"):
        read_ewemdb_table(path, "EcospaceScenario")


def test_a_zip_that_is_no_bundle_is_not_taken_for_one(tmp_path):
    path = tmp_path / "pictures.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("holiday.txt", "sea")

    with pytest.raises(EwEDatabaseError):
        list_ewemdb_tables(str(path))


@pytest.mark.parametrize("example", EXAMPLES)
def test_a_model_comes_back_from_its_bundle(example, tmp_path):
    params = load_example_model(example)

    read_back = _read(_bundle(params, tmp_path, example))

    _assert_same_model(read_back, params)
    balanced, again = _balance(params), _balance(read_back)
    for field in ("Biomass", "PB", "QB", "EE", "TL"):
        np.testing.assert_allclose(
            np.asarray(getattr(again, field), dtype=float),
            np.asarray(getattr(balanced, field), dtype=float),
            rtol=1e-5,
            atol=1e-9,
            equal_nan=True,
            err_msg=field,
        )


def test_reading_a_bundle_warns_of_no_odd_file_type(tmp_path):
    path = _bundle(load_example_model("Central_Baltic"), tmp_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        read_ewemdb(path)

    assert not [w for w in caught if "Unexpected file extension" in str(w.message)]
