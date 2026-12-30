"""What PyPath exports for EwE, PyPath reads back.

The export writes a native database where a Microsoft Access driver is
installed, and everywhere else a bundle of CSV tables (``.ewecsv.zip``):
that is every Linux install. Nothing could read the bundle, so no test
ever compared an export with the model it came from. These do.
"""

import io
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_scenario
from pypath.core.params import create_rpath_params
from pypath.examples import list_example_models, load_example_model
from pypath.io.ewe_writer import _rpath_to_params, export_model_to_ewe
from pypath.io.ewemdb import (
    EwEDatabaseError,
    ecosim_scenario_from_ewemdb,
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


def _table(path, table):
    """One table of a bundle as it was written, not as a reader takes it."""
    with zipfile.ZipFile(path) as archive:
        return pd.read_csv(io.BytesIO(archive.read(f"{table}.csv")))


def _every_field_model(mixotroph=False):
    """A small model with a value in every field an export carries.

    The bundled examples have no accumulation rate, no emigration rate and
    one detritus pool, so a field the export drops does not show on them.
    """
    names = ["Algae", "Zooplankton", "Sprat", "Cod", "Detritus", "Offal"]
    types = [1, 0, 0, 0, 2, 2]
    if mixotroph:
        names.insert(1, "Ciliates")
        types.insert(1, 0.6)
    params = create_rpath_params(names + ["Trawl", "Gillnet"], types + [3, 3])
    model = params.model.set_index("Group")
    groups = model["Type"] < 3  # a fleet has none of these
    for column in ("BioAcc", "BioAccRate", "Unassim", "Detritus", "Offal"):
        model[column] = np.where(groups, 0.0, np.nan)
    for column in ("Immigration", "Emigration", "EmigRate"):
        model[column] = np.where(groups, 0.0, np.nan)
    values = {
        "Biomass": {"Algae": 20.0, "Zooplankton": 8.0, "Sprat": 3.0, "Cod": 0.8},
        "PB": {"Algae": 150.0, "Zooplankton": 30.0, "Sprat": 1.2, "Cod": 0.5},
        "QB": {"Zooplankton": 100.0, "Sprat": 6.0, "Cod": 2.5},
        "Unassim": {"Zooplankton": 0.3, "Sprat": 0.2, "Cod": 0.2},
        "BioAcc": {"Sprat": 0.05},
        "BioAccRate": {"Cod": 0.02},
        "Immigration": {"Sprat": 0.3},
        "Emigration": {"Sprat": 0.1},
        "EmigRate": {"Cod": 0.04},
        "DetInput": {"Detritus": 4.0, "Offal": 0.0},
        # where each group's detritus, and each fleet's discards, go
        "Detritus": {
            "Algae": 0.7,
            "Zooplankton": 1.0,
            "Sprat": 0.6,
            "Cod": 0.5,
            "Offal": 1.0,
            "Gillnet": 0.2,
        },
        "Offal": {"Algae": 0.3, "Sprat": 0.4, "Cod": 0.5, "Trawl": 1.0, "Gillnet": 0.8},
        "Trawl": {"Sprat": 0.6, "Cod": 0.05},
        "Trawl.disc": {"Sprat": 0.1, "Cod": 0.01},
        "Gillnet": {"Cod": 0.08},
        "Gillnet.disc": {"Sprat": 0.02},
    }
    diet = params.diet.set_index("Group").fillna(0.0)
    diet.loc[["Algae", "Detritus"], "Zooplankton"] = [0.8, 0.2]
    diet.loc[["Zooplankton", "Import"], "Sprat"] = [0.9, 0.1]
    diet.loc[["Sprat", "Zooplankton", "Offal", "Import"], "Cod"] = [0.7, 0.1, 0.1, 0.1]
    if mixotroph:
        values["Biomass"]["Ciliates"] = 4.0
        values["PB"]["Ciliates"] = 60.0
        values["QB"]["Ciliates"] = 150.0
        values["Unassim"]["Ciliates"] = 0.3
        values["Detritus"]["Ciliates"] = 1.0
        diet.loc[["Algae", "Detritus", "Import"], "Ciliates"] = [0.5, 0.4, 0.1]
        diet.loc[["Algae", "Ciliates"], "Zooplankton"] = [0.6, 0.2]
    for column, cells in values.items():
        for group, value in cells.items():
            model.loc[group, column] = value
    params.model = model.reset_index()
    params.diet = diet.reset_index()
    return params


def _assert_same_model(read_back, params):
    """Groups, inputs, catches, detritus fates and diets are the model's."""
    model, back = params.model, read_back.model
    assert list(back["Group"]) == list(model["Group"])
    fleets = list(model.loc[model["Type"] == 3, "Group"])
    pools = list(model.loc[model["Type"] == 2, "Group"])
    columns = ["Type", "Biomass", "PB", "QB", "EE", "ProdCons", "Unassim", "DetInput"]
    flows = ["BioAcc", "BioAccRate", "Immigration", "Emigration", "EmigRate"]
    flows += fleets + [f"{fleet}.disc" for fleet in fleets] + pools
    for column in columns + flows:
        if column not in model.columns:
            continue
        expected = pd.to_numeric(model[column], errors="coerce").to_numpy(float)
        found = pd.to_numeric(back[column], errors="coerce").to_numpy(float)
        if column in flows:  # no flow and a flow of 0 are the same model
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


# --- the bundle is read like a database --------------------------------------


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


# --- a balanced model is exported whole --------------------------------------


def _example_or_every_field(name):
    return _every_field_model() if name == "every field" else load_example_model(name)


@pytest.mark.parametrize("name", EXAMPLES + ["every field"])
def test_a_balanced_model_is_exported_with_its_diet_and_catch(name, tmp_path):
    """Exporting the balanced model wrote no diet and no catch at all."""
    balanced = _balance(_example_or_every_field(name))

    again = _balance(_read(_bundle(balanced, tmp_path)))

    assert [str(g) for g in again.Group] == [str(g) for g in balanced.Group]
    np.testing.assert_allclose(again.type, balanced.type)
    assert np.count_nonzero(balanced.DC) > 0
    np.testing.assert_allclose(again.DC, balanced.DC, rtol=1e-6, atol=1e-9)
    assert np.nansum(balanced.Landings) > 0
    for field in ("Landings", "Discards", "DetFate"):
        np.testing.assert_allclose(
            np.nan_to_num(getattr(again, field)),
            np.nan_to_num(getattr(balanced, field)),
            rtol=1e-6,
            atol=1e-9,
            err_msg=field,
        )
    fields = ("Biomass", "PB", "QB", "EE", "TL", "BA", "Immigration", "Emigration")
    for field in fields + ("EmigRate", "DetInput"):
        np.testing.assert_allclose(
            np.asarray(getattr(again, field), dtype=float),
            np.asarray(getattr(balanced, field), dtype=float),
            rtol=1e-5,
            atol=1e-8,
            equal_nan=True,
            err_msg=field,
        )


def test_a_balanced_model_is_exported_with_ee_left_to_ecopath(tmp_path):
    """With all four inputs entered a balance computes nothing: a flow the
    export lost would not show. EwE computes EE again in that case too."""
    balanced = _balance(_every_field_model())

    groups = _table(_bundle(balanced, tmp_path), "EcopathGroup")

    living = groups["Type"] < 2
    assert (groups.loc[living, "EcoEfficiency"] == -9999).all()
    assert (groups.loc[living, "Biomass"] > 0).all()


def test_a_balanced_mixotroph_is_exported_with_the_diet_it_was_given():
    """Ecopath scales a mixotroph's diet by the part of it that feeds; the
    parameters hold the diet as entered, or a balance scales it twice."""
    params = _every_field_model(mixotroph=True)
    balanced = _balance(params)

    rebuilt = _rpath_to_params(balanced)

    types = dict(zip(rebuilt.model["Group"], rebuilt.model["Type"]))
    assert types["Ciliates"] == pytest.approx(0.6)
    entered = params.diet.set_index("Group")["Ciliates"]
    found = rebuilt.diet.set_index("Group")["Ciliates"].astype(float)
    np.testing.assert_allclose(found.to_numpy(), entered.to_numpy(), atol=1e-12)
    again = _balance(rebuilt)
    np.testing.assert_allclose(again.DC, balanced.DC, atol=1e-12)
    np.testing.assert_allclose(again.EE, balanced.EE, rtol=1e-9)


# --- every input of a model is written ---------------------------------------


def test_every_field_of_a_model_comes_back_from_its_bundle(tmp_path):
    params = _every_field_model()

    read_back = _read(_bundle(params, tmp_path))

    _assert_same_model(read_back, params)
    balanced, again = _balance(params), _balance(read_back)
    for field in ("Biomass", "PB", "QB", "EE", "BA", "Emigration", "EmigRate"):
        np.testing.assert_allclose(
            np.asarray(getattr(again, field), dtype=float),
            np.asarray(getattr(balanced, field), dtype=float),
            rtol=1e-5,
            atol=1e-9,
            err_msg=field,
        )


def test_exported_discards_are_the_ones_that_die(tmp_path):
    """PyPath's discards are dead discards: EwE's DiscardMortality is 1.

    Left empty, the cell is 0 in a native database, where EwE and PyPath's
    own reader take it as "every discard survives".
    """
    catches = _table(_bundle(_every_field_model(), tmp_path), "EcopathCatch")

    assert (catches["Discards"] > 0).any()
    assert catches["DiscardMortality"].tolist() == [1.0] * len(catches)


def test_a_mixotroph_is_written_with_its_share_of_primary_production(tmp_path):
    """EcopathGroup.Type is a real number in EwE: 0.6 is a mixotroph, and
    written as a whole number it becomes a consumer."""
    params = _every_field_model(mixotroph=True)

    groups = _table(_bundle(params, tmp_path), "EcopathGroup")

    types = dict(zip(groups["GroupName"], groups["Type"]))
    assert types["Ciliates"] == pytest.approx(0.6)
    assert types["Algae"] == 1 and types["Detritus"] == 2


# --- effort forcing ----------------------------------------------------------


YEARS = range(1, 4)
SERIES = 1.0 + 0.5 * np.sin(np.arange(12 * len(YEARS)) / 5.0)


def _rewrite_table(path, table, change):
    """Replace one table of a bundle by ``change(table)``."""
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    frame = pd.read_csv(io.BytesIO(members[f"{table}.csv"]))
    members[f"{table}.csv"] = change(frame).to_csv(index=False).encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)


def _scenario_with_effort(params, fleet, series):
    """A scenario whose ``fleet`` (1 = the first) fishes with ``series``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario = rsim_scenario(_balance(params), params, years=YEARS)
    scenario.fishing.ForcedEffort[:, fleet] = series
    return scenario


def _effort_of(scenario, fleet_name):
    names = [str(name) for name in scenario.params.spname]
    first_fleet = scenario.params.NUM_LIVING + scenario.params.NUM_DEAD + 1
    gear = names.index(fleet_name) - first_fleet + 1
    return scenario.fishing.ForcedEffort[:, gear]


def _read_scenario(path, scenario=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ecosim_scenario_from_ewemdb(path, scenario=scenario, years=YEARS)


def test_effort_forcing_is_exported_for_the_fleet_it_belongs_to(tmp_path):
    """A scenario's effort forcing was never written: the writer looked for
    a field the scenario does not have."""
    params = _every_field_model()
    scenario = _scenario_with_effort(params, fleet=2, series=SERIES)  # Gillnet

    back = _read_scenario(_bundle(params, tmp_path, scenarios=[scenario]))

    np.testing.assert_allclose(_effort_of(back, "Gillnet"), SERIES, rtol=1e-6)
    np.testing.assert_allclose(_effort_of(back, "Trawl"), 1.0)


def test_an_effort_shape_is_written_as_ewe_keeps_it(tmp_path):
    """EwE keeps a fleet's effort as a row of EcosimShapeFishRate whose
    zScale is the monthly values, a row of EcosimShape that says it is a
    fishing effort shape (11), and the shape's id on the fleet's row."""
    params = _every_field_model()
    scenario = _scenario_with_effort(params, fleet=2, series=SERIES)

    path = _bundle(params, tmp_path, scenarios=[scenario])

    fleets = _table(path, "EcosimScenarioFleet").set_index("EcopathFleetID")
    shape_id = int(fleets.loc[2, "FishRateShapeID"])
    assert shape_id > 0
    assert fleets.loc[1, "FishRateShapeID"] == 0  # constant: EwE makes its own
    shapes = _table(path, "EcosimShapeFishRate").set_index("ShapeID")
    written = [float(value) for value in str(shapes.loc[shape_id, "zScale"]).split()]
    assert written == pytest.approx(SERIES.tolist(), rel=1e-6)
    assert shapes.loc[shape_id, "Title"] == "Gillnet"
    kinds = _table(path, "EcosimShape").set_index("ShapeID")
    assert kinds.loc[shape_id, "ShapeType"] == 11


def test_each_scenario_keeps_its_own_effort(tmp_path):
    params = _every_field_model()
    first = _scenario_with_effort(params, fleet=1, series=SERIES)
    second = _scenario_with_effort(params, fleet=1, series=2.0 - SERIES / 2.0)

    path = _bundle(params, tmp_path, scenarios=[first, second])

    assert _table(path, "EcosimShapeFishRate")["ShapeID"].is_unique
    np.testing.assert_allclose(
        _effort_of(_read_scenario(path, 1), "Trawl"), SERIES, rtol=1e-6
    )
    np.testing.assert_allclose(
        _effort_of(_read_scenario(path, 2), "Trawl"), 2.0 - SERIES / 2.0, rtol=1e-6
    )


def test_an_effort_shape_goes_to_its_fleet_whatever_the_order_of_the_fleets(tmp_path):
    """The fleets come in the order of the fleet table; the effort shapes
    were handed out in the order of the fleets' ids."""
    params = _every_field_model()
    scenario = _scenario_with_effort(params, fleet=2, series=SERIES)  # Gillnet
    path = _bundle(params, tmp_path, scenarios=[scenario])
    _rewrite_table(path, "EcopathFleet", lambda fleets: fleets.iloc[::-1])

    back = _read_scenario(path)

    names = [str(name) for name in back.params.spname]
    assert names.index("Gillnet") < names.index("Trawl")
    np.testing.assert_allclose(_effort_of(back, "Gillnet"), SERIES, rtol=1e-6)
    np.testing.assert_allclose(_effort_of(back, "Trawl"), 1.0)


def test_an_effort_shape_that_cannot_be_read_is_reported(tmp_path, caplog):
    """It was dropped at debug level: the scenario ran at constant effort
    and nothing said so."""
    params = _every_field_model()
    scenario = _scenario_with_effort(params, fleet=2, series=SERIES)
    path = _bundle(params, tmp_path, scenarios=[scenario])
    _rewrite_table(
        path, "EcosimShapeFishRate", lambda shapes: shapes.assign(zScale="1 one 1")
    )

    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        back = _read_scenario(path)

    np.testing.assert_allclose(_effort_of(back, "Gillnet"), 1.0)
    assert "effort" in caplog.text.lower() and "Gillnet" in caplog.text


def test_an_exported_effort_read_back_is_not_said_to_be_left_out(tmp_path, caplog):
    """The import says so of an effort table of a bundle made by hand, which
    it does not apply (test_bundle_effort_table). An export has no such
    table: its effort is in the tables that warning names."""
    params = _every_field_model()
    scenario = _scenario_with_effort(params, fleet=2, series=SERIES)
    path = _bundle(params, tmp_path, scenarios=[scenario])

    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        back = _read_scenario(path)

    np.testing.assert_allclose(_effort_of(back, "Gillnet"), SERIES, rtol=1e-6)
    assert "is not applied to a run" not in caplog.text


def test_an_export_says_which_forcing_it_leaves_out(tmp_path, caplog):
    """Only the effort is part of an EwE scenario's own tables. A forced
    fishing mortality is a time series in EwE: the exported scenario runs
    without it, and the export has to say so."""
    params = _every_field_model()
    scenario = _scenario_with_effort(params, fleet=2, series=SERIES)
    scenario.fishing.ForcedFRate[1:, 3] = 0.4
    scenario.forcing.ForcedMort[6:, 2] = 1.5

    with caplog.at_level("WARNING", logger="pypath.io._csv_bundle_writer"):
        _bundle(params, tmp_path, scenarios=[scenario])

    said = [r.getMessage() for r in caplog.records if "not exported" in r.getMessage()]
    assert len(said) == 1
    assert "ForcedFRate" in said[0] and "ForcedMort" in said[0]
    assert "ForcedEffort" not in said[0] and "ForcedCatch" not in said[0]


def test_an_export_of_effort_alone_warns_of_nothing(tmp_path, caplog):
    params = _every_field_model()
    scenario = _scenario_with_effort(params, fleet=2, series=SERIES)

    with caplog.at_level("WARNING", logger="pypath.io._csv_bundle_writer"):
        _bundle(params, tmp_path, scenarios=[scenario])

    assert caplog.records == []
