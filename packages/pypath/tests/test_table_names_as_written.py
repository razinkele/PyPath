"""A name in a database table is not taken for a missing value.

Three readers take a table from CSV text: the one of an Access database
(what mdb-export prints), the one of its SQLite copy and the one of a CSV
bundle. pandas reads "NA", "None", "null" and their like as missing values,
which is right for a number and wrong for a name: a group called "NA" lost
its name, and with it its place in every diet.

Only that is mended: a cell of a name column that pandas read as missing gets
the text that was written in it. Whatever pandas read as a value stays as it
read it, so a name that is a number is still read as a number, as before.

A heading of names may also be the name of a group or a fleet over a column
of numbers. The reader of a table that has such columns takes them as numbers
(number_columns), and they are read as before the rule.
"""

import io
import sqlite3
import subprocess
import types
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

from pypath.core.params import create_rpath_params
from pypath.io import _table_csv, ewemdb
from pypath.io.ewe_sqlite import read_sqlite_table
from pypath.io.ewe_writer import export_model_to_ewe
from pypath.io.ewemdb import (
    ecosim_scenario_from_ewemdb,
    read_ewemdb,
    read_ewemdb_table,
)

# What pandas takes for a missing value, and a group may be called
MISSING_LOOKING = ["NA", "None", "N/A", "nan", "null", "NULL", "<NA>"]

# Every spelling pandas takes for a missing value, the empty cell left out
EVERY_SPELLING = MISSING_LOOKING + [
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "NaN",
    "n/a",
]

GROUPS = (
    "GroupID,GroupName,Type,Biomass,ProdBiom,ConsBiom\n"
    "10,Algae,1,20,150,\n"
    "20,{consumer},0,8,30,100\n"
    "30,Det,2,10,,\n"
)


def _bundle_of(tables, tmp_path, name="tables"):
    path = tmp_path / f"{name}.ewecsv.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for table, text in tables.items():
            archive.writestr(f"{table}.csv", text)
    return str(path)


def _read(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_ewemdb(path)


def _model_with_prey(prey):
    """Zooplankton eating a producer called ``prey`` (0.8) and detritus."""
    params = create_rpath_params(
        [prey, "Zooplankton", "Detritus", "Trawl"], [1, 0, 2, 3]
    )
    model = params.model.set_index("Group")
    model.loc[prey, ["Biomass", "PB"]] = [20.0, 150.0]
    model.loc["Zooplankton", ["Biomass", "PB", "QB"]] = [8.0, 30.0, 100.0]
    for column in ("BioAcc", "Unassim", "Detritus"):
        model[column] = np.where(model["Type"] < 3, 0.0, np.nan)
    model.loc["Zooplankton", "Unassim"] = 0.3
    model.loc[[prey, "Zooplankton"], "Detritus"] = 1.0
    model.loc["Detritus", "DetInput"] = 0.0
    params.model = model.reset_index()
    diet = params.diet.set_index("Group").fillna(0.0)
    diet.loc[[prey, "Detritus"], "Zooplankton"] = [0.8, 0.2]
    params.diet = diet.reset_index()
    return params


def _plain(text):
    return pd.read_csv(io.StringIO(text))


# --- a model through its bundle ----------------------------------------------


@pytest.mark.parametrize("prey", MISSING_LOOKING)
def test_a_group_named_like_a_missing_value_comes_back_from_its_bundle(prey, tmp_path):
    params = _model_with_prey(prey)
    path = tmp_path / "model.ewecsv.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        export_model_to_ewe(params, str(path), backend="csv")
    back = _read(str(path))

    assert list(back.model["Group"]) == [prey, "Zooplankton", "Detritus", "Trawl"]
    eaten = back.diet.set_index("Group")["Zooplankton"]
    assert eaten[prey] == pytest.approx(0.8)
    assert np.nansum(eaten.to_numpy(float)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "consumer", ["Shrimp Suriname", "Fish no name", "Suriname", "Zoo"]
)
def test_a_diet_with_a_column_for_each_predator_keeps_its_numbers(consumer, tmp_path):
    # the heading of a column of numbers is a group's name here, and a
    # group's name may end in "name"
    path = _bundle_of(
        {
            "EcopathGroup": GROUPS.format(consumer=consumer),
            "EcopathDietComp": f"Group,Algae,{consumer},Det\nAlgae,0,0.8,0\nDet,0,0.2,0\n",
        },
        tmp_path,
    )

    eaten = _read(path).diet.set_index("Group")[consumer]

    assert eaten["Algae"] == pytest.approx(0.8)
    assert eaten["Det"] == pytest.approx(0.2)


def test_a_fleet_named_by_a_number_keeps_the_catch_that_names_it(tmp_path):
    # the fleet's table and the catch's table both say 7: read alike, as
    # before, they still meet
    path = _bundle_of(
        {
            "EcopathGroup": GROUPS.format(consumer="Zoo"),
            "EcopathDietComp": "PredID,PreyID,Diet\n20,10,0.8\n20,30,0.2\n",
            "EcopathFleet": "FleetID,FleetName\n5,7\n",
            "EcopathCatch": "Group,Fleet,Landing\nZoo,7,0.5\n",
        },
        tmp_path,
    )

    model = _read(path).model.set_index("Group")

    (fleet,) = [column for column in model.columns if str(column) == "7"]
    assert model.loc["Zoo", fleet] == pytest.approx(0.5)


@pytest.mark.parametrize("name", ["NA", "None"])
@pytest.mark.parametrize("in_the_catch", ["FleetID", "FleetName", "Fleet"])
@pytest.mark.parametrize("in_its_table", ["FleetName", "Name", "Fleet"])
def test_a_fleet_named_like_a_missing_value_keeps_its_catch(
    in_its_table, in_the_catch, name, tmp_path
):
    # the fleet's table and the catch's table may head the name differently.
    # Read as missing in both, the two used to meet by accident; a name kept
    # under one heading and lost under the other would part them
    fleets = ("5", "6") if in_the_catch == "FleetID" else ("Trawl", name)
    path = _bundle_of(
        {
            "EcopathGroup": GROUPS.format(consumer="Zoo"),
            "EcopathDietComp": "PredID,PreyID,Diet\n20,10,0.8\n20,30,0.2\n",
            "EcopathFleet": f"FleetID,{in_its_table}\n5,Trawl\n6,{name}\n",
            "EcopathCatch": (
                f"GroupID,{in_the_catch},Landing,Discards\n"
                f"20,{fleets[0]},0.5,0.2\n20,{fleets[1]},0.25,0.1\n"
            ),
        },
        tmp_path,
    )

    model = _read(path).model
    caught = model.set_index("Group").loc["Zoo"]

    assert model.loc[model["Type"] == 3, "Group"].tolist() == ["Trawl", name]
    assert caught["Trawl"] == pytest.approx(0.5)
    assert caught["Trawl.disc"] == pytest.approx(0.2)
    assert caught[name] == pytest.approx(0.25)
    assert caught[f"{name}.disc"] == pytest.approx(0.1)


@pytest.mark.parametrize("in_its_table", ["GroupName", "Name", "group_name", "name"])
def test_a_group_named_like_a_missing_value_is_kept_however_its_table_heads_it(
    in_its_table, tmp_path
):
    # with pandas 3 such a model was not read at all: the catch found no
    # group of that number to land on
    path = _bundle_of(
        {
            "EcopathGroup": GROUPS.format(consumer="NA").replace(
                "GroupName", in_its_table
            ),
            "EcopathDietComp": "PredID,PreyID,Diet\n20,10,0.8\n20,30,0.2\n",
            "EcopathFleet": "FleetID,FleetName\n5,Trawl\n",
            "EcopathCatch": "GroupID,FleetID,Landing\n20,5,0.5\n",
        },
        tmp_path,
    )

    model = _read(path).model.set_index("Group")

    assert model.loc["NA", "Trawl"] == pytest.approx(0.5)


# A group is named in a catch or in a diet under several headings too. Under
# two of them, Prey and Predator, a group called "NA" is still read as
# missing, as it was: see is_name_column for why they are not on the list
_STILL_LOST = pytest.mark.xfail(
    strict=True, reason='a group called "NA" is read as missing under this heading'
)


@pytest.mark.parametrize("in_the_catch", ["GroupID", "GroupName", "Group"])
def test_a_group_named_like_a_missing_value_keeps_its_catch(in_the_catch, tmp_path):
    group = "20" if in_the_catch == "GroupID" else "NA"
    path = _bundle_of(
        {
            "EcopathGroup": GROUPS.format(consumer="NA"),
            "EcopathDietComp": "PredID,PreyID,Diet\n20,10,0.8\n20,30,0.2\n",
            "EcopathFleet": "FleetID,FleetName\n5,Trawl\n",
            "EcopathCatch": f"{in_the_catch},FleetID,Landing\n{group},5,0.5\n",
        },
        tmp_path,
    )

    model = _read(path).model.set_index("Group")

    assert model.loc["NA", "Trawl"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "the_eaten, the_eater",
    [
        ("PreyID", "PredID"),
        ("PreyName", "PredName"),
        pytest.param("Prey", "PredID", marks=_STILL_LOST),
        pytest.param("PreyID", "Predator", marks=_STILL_LOST),
    ],
)
def test_a_group_named_like_a_missing_value_keeps_its_diet(
    the_eaten, the_eater, tmp_path
):
    # "NA" eats "None" (0.8) and detritus
    eaten = ("10", "30") if the_eaten == "PreyID" else ("None", "Det")
    eater = "20" if the_eater == "PredID" else "NA"
    groups = GROUPS.format(consumer="NA").replace("Algae", "None")
    path = _bundle_of(
        {
            "EcopathGroup": groups,
            "EcopathDietComp": (
                f"{the_eater},{the_eaten},Diet\n"
                f"{eater},{eaten[0]},0.8\n{eater},{eaten[1]},0.2\n"
            ),
        },
        tmp_path,
    )

    diet = _read(path).diet.set_index("Group")

    assert diet.loc["None", "NA"] == pytest.approx(0.8)
    assert diet.loc["Det", "NA"] == pytest.approx(0.2)


# --- tables that meet by name --------------------------------------------------
#
# In a bundle made by hand a table may name a group where EwE gives its
# number. The name is then read under two headings, that of the group's own
# table and that of the table naming it, and it has to be kept under both or
# the two no longer meet. "Group" is that second heading for a yearly fishing
# rate, a yearly catch, a forcing series, a dispersal rate and a habitat
# preference. Before, the name was lost in both tables, and some of them met
# by that accident.

ECOSIM = {
    "EcopathGroup": (
        "GroupID,GroupName,Type,Biomass,PB,QB,EE\n"
        "1,Algae,1,20,150,,\n2,{consumer},0,8,30,100,\n3,Detritus,2,10,,,\n"
    ),
    "EcopathDietComp": "PredID,PreyID,Diet\n2,1,0.8\n2,3,0.2\n",
    "EcosimScenario": (
        "ScenarioID,ScenarioName,StartYear,EndYear,NumYears\n1,Test,2000,2001,2\n"
    ),
    "EcosimForcing": (
        "ScenarioID,Time,Parameter,Group,Value\n"
        "1,0,ForcedMort,Algae,1.0\n1,1,ForcedMort,Algae,0.9\n"
    ),
    "EcosimFishing": "ScenarioID,Time,Gear,Effort\n1,0,1,0.5\n",
}
ITS_COLUMN = 2  # of a table by group: after Outside and Algae


def _ecosim_tables(consumer, **others):
    tables = {**ECOSIM, **others}
    tables["EcopathGroup"] = tables["EcopathGroup"].format(consumer=consumer)
    return tables


def _model_and_scenario(tables, tmp_path, name="tables"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = read_ewemdb(_bundle_of(tables, tmp_path, name), include_ecosim=True)
    return params.model, params.ecosim["scenarios"][0]


@pytest.mark.parametrize("in_the_yearly_table", ["GroupName", "Name", "Group"])
@pytest.mark.parametrize(
    "table, column, kept_as",
    [("EcosimFRate", "FRate", "ForcedFRate"), ("EcosimCatch", "Catch", "ForcedCatch")],
)
def test_a_group_named_like_a_missing_value_keeps_its_yearly_rate_and_catch(
    table, column, kept_as, in_the_yearly_table, tmp_path
):
    yearly = (
        f"ScenarioID,Year,{in_the_yearly_table},{column}\n"
        "1,2000,Algae,0.1\n1,2000,NA,0.4\n1,2001,NA,0.5\n"
    )

    model, scenario = _model_and_scenario(
        _ecosim_tables("NA", **{table: yearly}), tmp_path
    )

    # met by its name, and not as two missing values that are alike
    assert "NA" in model["Group"].tolist()
    by_year = getattr(scenario["rsim_fishing"], kept_as)
    assert by_year[:, ITS_COLUMN].tolist() == pytest.approx([0.4, 0.5])


def test_a_group_named_like_a_missing_value_keeps_its_forcing_series(tmp_path):
    def forced_prey_of(consumer):
        forcing = (
            "ScenarioID,Time,Parameter,Group,Value\n"
            "1,0,ForcedPrey,Algae,1.0\n1,1,ForcedPrey,Algae,0.9\n"
            f"1,0,ForcedPrey,{consumer},0.5\n1,1,ForcedPrey,{consumer},0.6\n"
        )
        _, scenario = _model_and_scenario(
            _ecosim_tables(consumer, EcosimForcing=forcing), tmp_path, consumer
        )
        return scenario["rsim_forcing"].ForcedPrey[:, ITS_COLUMN]

    as_any_group = forced_prey_of("Zoo")

    # the series written for it, not the 1.0 of a group that has none
    assert as_any_group.max() < 1.0
    assert forced_prey_of("NA").tolist() == pytest.approx(as_any_group.tolist())


@pytest.mark.parametrize("on_the_map", ["GroupName", "Group"])
def test_a_group_named_like_a_missing_value_keeps_its_place_on_the_map(
    on_the_map, tmp_path
):
    tables = _ecosim_tables(
        "NA",
        EcospaceGrid="PatchID,Area,Lon,Lat\n1,1,20,55\n2,1,21,55\n",
        EcospaceHabitat=(
            f"Patch,{on_the_map},Value\n1,Algae,0.5\n1,NA,0.7\n2,NA,0.9\n"
        ),
        EcospaceDispersal=f"{on_the_map},Rate\nAlgae,1\nNA,300\n",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario = ecosim_scenario_from_ewemdb(_bundle_of(tables, tmp_path))

    ecospace = scenario.ecospace
    assert scenario.params.spname[ITS_COLUMN] == "NA"
    assert ecospace.habitat_preference[ITS_COLUMN].tolist() == pytest.approx([0.7, 0.9])
    assert ecospace.dispersal_rate[ITS_COLUMN] == pytest.approx(300.0)


# --- a column of numbers under a heading of names ------------------------------
#
# Every heading on the list is also a name a group or a fleet may have, and a
# table may have a column of numbers for each of them, headed by its name: a
# diet with a column for each eater, a forcing or a fishing table with one for
# each series, a yearly rate or catch with one for each group. A number left
# out of such a column may be written "NA", as R writes it, and the rule of
# the headings puts that text back. The reader of such a table knows that the
# column holds numbers and reads it as numbers, whatever it is headed: these
# tables are read as they were before the rule.

HEADED_LIKE_NAMES = ["Name", "Fleet", "Group"]


def _diet_by_columns(its_name, first_column, tmp_path):
    """A diet with a column for each eater, and "NA" for a number left out."""
    path = _bundle_of(
        {
            "EcopathGroup": GROUPS.format(consumer=its_name),
            "EcopathDietComp": (
                f"{first_column},Algae,{its_name},Det\n"
                f"Algae,NA,1.0,NA\n{its_name},NA,NA,NA\nDet,NA,NA,NA\n"
            ),
        },
        tmp_path,
    )
    return _read(path).diet.set_index("Group")


@pytest.mark.parametrize("its_name", ["Zoo", "Name", "Fleet"])
def test_a_group_may_be_called_what_a_column_of_names_is_headed(its_name, tmp_path):
    diet = _diet_by_columns(its_name, "Group", tmp_path)

    assert diet.loc["Algae", its_name] == pytest.approx(1.0)
    # and what was left out of its column is left out
    assert diet[its_name].drop("Algae").isna().all()


@pytest.mark.parametrize("first_column", ["Group", "PreyName", "Name"])
def test_the_rows_of_a_diet_by_columns_keep_a_name_that_looks_missing(
    first_column, tmp_path
):
    # the column that names the rows is one of names, and stays one
    path = _bundle_of(
        {
            "EcopathGroup": GROUPS.format(consumer="NA"),
            "EcopathDietComp": (
                f"{first_column},Algae,NA,Det\nAlgae,,0.75,\nNA,,0.25,\nDet,,,\n"
            ),
        },
        tmp_path,
    )

    diet = _read(path).diet.set_index("Group")

    assert diet.loc["Algae", "NA"] == pytest.approx(0.75)
    assert diet.loc["NA", "NA"] == pytest.approx(0.25)


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason=(
        "a group called Group has no column of its own in a table of diets, "
        "whose rows are named under that heading: its diet is not read, and "
        "without a word, with this rule as before it"
    ),
)
def test_a_group_called_group_keeps_its_diet(tmp_path):
    diet = _diet_by_columns("Group", "PreyName", tmp_path)

    assert diet.loc["Algae", "Group"] == pytest.approx(1.0)


@pytest.mark.parametrize("heading", HEADED_LIKE_NAMES)
def test_a_forcing_series_may_be_headed_like_a_column_of_names(heading, tmp_path):
    forcing = (
        f"ScenarioID,Time,ForcedPrey,{heading}\n1,0,0.9,0.5\n1,1,0.8,NA\n1,2,0.7,0.6\n"
    )

    _, scenario = _model_and_scenario(
        _ecosim_tables("Zoo", EcosimForcing=forcing), tmp_path
    )

    stored = scenario["forcing_ts"]
    assert heading in stored
    np.testing.assert_array_equal(stored[heading], [0.5, np.nan, 0.6])
    np.testing.assert_array_equal(stored["ForcedPrey"], [0.9, 0.8, 0.7])


@pytest.mark.parametrize("fleet", ["Name", "Group"])
def test_a_fishing_series_may_be_headed_like_a_column_of_names(fleet, tmp_path):
    # not "Fleet": a table with a column so headed is taken for one in rows
    # that names a fleet in it, with this rule as before it
    fishing = f"ScenarioID,Time,Trawl,{fleet}\n1,0,0.9,0.5\n1,1,0.8,NA\n1,2,0.7,0.6\n"

    _, scenario = _model_and_scenario(
        _ecosim_tables("Zoo", EcosimFishing=fishing), tmp_path
    )

    stored = scenario["fishing_ts"]
    assert fleet in stored
    np.testing.assert_array_equal(stored[fleet], [0.5, 0.0, 0.6])
    np.testing.assert_array_equal(stored["Trawl"], [0.9, 0.8, 0.7])


@pytest.mark.parametrize("heading", HEADED_LIKE_NAMES)
def test_a_column_beside_the_gears_may_be_headed_like_one_of_names(heading, tmp_path):
    # in rows by gear, with a column of numbers beside the effort
    fishing = (
        f"ScenarioID,Time,Gear,Effort,{heading}\n"
        "1,0,Trawl,0.9,0.5\n1,1,Trawl,0.8,NA\n1,2,Trawl,0.7,0.6\n"
    )

    _, scenario = _model_and_scenario(
        _ecosim_tables("Zoo", EcosimFishing=fishing), tmp_path
    )

    stored = scenario["fishing_ts"]
    assert heading in stored
    assert stored[heading]["Trawl"].tolist() == [0.5, 0.0, 0.6]
    assert stored["Effort"]["Trawl"].tolist() == [0.9, 0.8, 0.7]


def test_a_fleet_named_like_a_missing_value_keeps_its_fishing_in_rows(tmp_path):
    # the column that names the fleets is one of names, and stays one
    fishing = (
        "ScenarioID,Time,Fleet,Effort\n"
        "1,0,Trawl,0.9\n1,1,Trawl,0.8\n1,0,NA,0.5\n1,1,NA,0.6\n"
    )

    _, scenario = _model_and_scenario(
        _ecosim_tables("Zoo", EcosimFishing=fishing), tmp_path
    )

    effort = scenario["fishing_ts"]["Effort"]
    assert sorted(effort.columns) == ["NA", "Trawl"]
    assert effort["NA"].tolist() == pytest.approx([0.5, 0.6])


@pytest.mark.parametrize("its_name", HEADED_LIKE_NAMES)
@pytest.mark.parametrize(
    "table, kept_as",
    [("EcosimFRate", "ForcedFRate"), ("EcosimCatch", "ForcedCatch")],
)
def test_a_yearly_table_may_have_a_column_headed_like_one_of_names(
    table, kept_as, its_name, tmp_path
):
    yearly = f"ScenarioID,Year,Algae,{its_name}\n1,2000,0.1,0.4\n1,2001,0.2,NA\n"

    _, scenario = _model_and_scenario(
        _ecosim_tables(its_name, **{table: yearly}), tmp_path
    )

    # the scenario has its fishing, and what was left out is no number in it
    by_year = getattr(scenario["rsim_fishing"], kept_as)
    np.testing.assert_array_equal(by_year[:, 1], [0.1, 0.2])
    np.testing.assert_array_equal(by_year[:, ITS_COLUMN], [0.4, np.nan])


# --- an Access database, as mdb-export prints it -----------------------------


def _mdb_export_prints(monkeypatch, text):
    """Stand in for mdb-export alone; any other program runs as it is.

    The text is what mdb-export is taken to print: a text cell in quotes, a
    cell of no value with nothing in it.
    """
    run_it = subprocess.run

    def run(command, *args, **kwargs):
        if command[0] != "mdb-export":
            return run_it(command, *args, **kwargs)
        return types.SimpleNamespace(returncode=0, stdout=text, stderr="")

    monkeypatch.setattr(subprocess, "run", run)


def test_an_access_table_keeps_a_name_that_looks_missing(monkeypatch, tmp_path):
    database = tmp_path / "model.eweaccdb"
    database.write_bytes(b"")
    _mdb_export_prints(
        monkeypatch,
        "GroupID,GroupName,Type,Biomass\n"
        '1,"NA",1,20.0\n2,"None",0,\n3,"Cod",0,1.5\n4,"007",0,2.5\n',
    )

    table = ewemdb._read_mdb_with_tools(str(database), "EcopathGroup")

    assert table["GroupName"].tolist() == ["NA", "None", "Cod", "007"]
    assert table["GroupID"].tolist() == [1, 2, 3, 4]
    assert table["GroupID"].dtype.kind == "i"
    np.testing.assert_array_equal(table["Biomass"], [20.0, np.nan, 1.5, 2.5])


def test_an_access_table_of_names_that_are_numbers_is_read_as_before(
    monkeypatch, tmp_path
):
    text = 'FleetID,FleetName\n1,"1"\n2,"02"\n'
    database = tmp_path / "model.eweaccdb"
    database.write_bytes(b"")
    _mdb_export_prints(monkeypatch, text)

    table = ewemdb._read_mdb_with_tools(str(database), "EcopathFleet")

    pd.testing.assert_frame_equal(table, _plain(text))


# --- the SQLite copy of a database ------------------------------------------


def test_a_sqlite_table_keeps_a_name_that_looks_missing(tmp_path):
    path = tmp_path / "model.ewesqlite"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE EcopathGroup (GroupID INTEGER, GroupName TEXT, Biomass REAL)"
    )
    con.executemany(
        "INSERT INTO EcopathGroup VALUES (?, ?, ?)",
        [
            (1, "NA", 20.0),
            (2, "None", None),
            (3, None, 1.0),
            (4, "", 2.0),
            (5, "42", 3.0),
        ],
    )
    con.commit()
    con.close()

    table = read_sqlite_table(path, "EcopathGroup")

    assert table["GroupName"].tolist()[:2] == ["NA", "None"]
    # no text and NULL are both missing, as from mdb-export
    assert table["GroupName"].isna().tolist() == [False, False, True, True, False]
    # a name that is a number is read as one, as before
    assert table["GroupName"].tolist()[4] == 42
    np.testing.assert_array_equal(table["Biomass"], [20.0, np.nan, 1.0, 2.0, 3.0])


# --- the rule the three share: which columns ----------------------------------


@pytest.mark.parametrize(
    "column",
    [
        # of PyPath's schema
        "GroupName",
        "FleetName",
        "StanzaName",
        "ScenarioName",
        "MPAname",
        "Name",
        # of an EwE database, and not in PyPath's schema
        "DatName",
        "AreaName",
        "DatasetName",
        # the model reader's other spelling of a diet's two columns
        "PreyName",
        "PredName",
        # under which a fleet's table names it, and a catch its fleet
        "Fleet",
        # under which a table names a group that its own table names under
        # GroupName: a catch, a yearly rate, a forcing series, a place on the map
        "Group",
        # the model reader's other spelling of GroupName
        "group_name",
        # however the heading is cased
        "groupname",
        "fleetNAME",
    ],
)
def test_a_column_of_names_is_known_by_its_heading(column):
    assert _table_csv.is_name_column(column) is True


@pytest.mark.parametrize(
    "column",
    [
        "Biomass",
        "GroupID",
        # text by PyPath's schema, a number in a database of EwE
        "LastSaved",
        "UnitCurrency",
        # text that is not a name
        "Description",
        "NameLocal",
        # a group's own name, heading a column of numbers
        "Shrimp Suriname",
        "Fish no name",
        "Unknown-NAME",
        "Suriname",
        "Noname",
    ],
)
def test_another_column_is_not_taken_for_one_of_names(column):
    assert _table_csv.is_name_column(column) is False


# --- the rule the three share: what is read -----------------------------------


@pytest.mark.parametrize("name", EVERY_SPELLING)
def test_every_spelling_pandas_takes_for_missing_is_kept_in_a_name(name):
    text = f'GroupID,GroupName\n1,"{name}"\n2,Cod\n'

    names = _table_csv.read_table_csv(text)["GroupName"]

    assert names.tolist() == [name, "Cod"]


def test_each_column_of_names_in_a_table_is_kept():
    text = "CodeID,SpeciesName,Rank,CommonName\n1,NA,3,None\n2,Gadus morhua,4,Cod\n"

    table = _table_csv.read_table_csv(text)

    assert table["SpeciesName"].tolist() == ["NA", "Gadus morhua"]
    assert table["CommonName"].tolist() == ["None", "Cod"]
    assert table["Rank"].tolist() == [3, 4]


def test_a_name_keeps_the_spaces_written_around_it():
    text = 'GroupID,GroupName\n1," Cod "\n2,NA\n3, NA \n'

    names = _table_csv.read_table_csv(text)["GroupName"]

    assert names.tolist() == [" Cod ", "NA", " NA "]


def test_a_name_cell_with_nothing_in_it_is_missing():
    text = 'GroupID,GroupName\n1,\n2,""\n3,Cod\n4,NA\n'

    names = _table_csv.read_table_csv(text)["GroupName"]

    assert names.isna().tolist() == [True, True, False, False]
    assert names.tolist()[2:] == ["Cod", "NA"]


def test_a_column_of_nothing_but_names_that_look_missing_is_kept():
    # pandas reads such a column as numbers, all of them missing
    text = "FleetID,FleetName\n1,NA\n2,None\n3,\n"

    names = _table_csv.read_table_csv(text)["FleetName"]

    assert names.tolist()[:2] == ["NA", "None"]
    assert names.isna().tolist() == [False, False, True]


def test_a_lost_name_is_put_back_beside_names_that_are_numbers():
    # the numbers stay what pandas read them as, so they still meet a column
    # of another table that says the same number
    text = "FleetID,FleetName\n1,7\n2,NA\n3,12\n"

    names = _table_csv.read_table_csv(text)["FleetName"].tolist()

    assert names == [7.0, "NA", 12.0]
    assert [type(name) for name in names] == [float, str, float]
    assert _plain(text)["FleetName"].tolist()[::2] == [7.0, 12.0]


def test_a_column_with_a_name_put_back_is_a_column_of_text_like_any_other():
    text = "GroupID,GroupName\n1,NA\n2,Cod\n"

    names = _table_csv.read_table_csv(text)["GroupName"]

    assert names.dtype == _plain("GroupID,GroupName\n1,Eel\n2,Cod\n")["GroupName"].dtype


def test_a_lost_name_is_put_back_where_the_rows_are_longer_than_the_heading():
    # pandas takes the first field of each row for the row's label then, so
    # the rows of the two readings are told apart by their place
    text = "GroupName,Biomass\n10,NA,20\n20,Cod,5\n"

    table = _table_csv.read_table_csv(text)

    assert table.index.tolist() == [10, 20]
    assert table["GroupName"].tolist() == ["NA", "Cod"]
    assert table["Biomass"].tolist() == [20, 5]


def test_a_number_written_as_missing_is_missing_as_before():
    text = (
        "GroupID,GroupName,Biomass,ProdBiom\n1,Cod,NA,1\n2,NA,nan,\n3,Herring,2.5,3\n"
    )

    table = _table_csv.read_table_csv(text)

    np.testing.assert_array_equal(table["Biomass"], [np.nan, np.nan, 2.5])
    np.testing.assert_array_equal(table["ProdBiom"], [1.0, np.nan, 3.0])
    assert table["Biomass"].dtype == float
    assert table["GroupID"].dtype.kind == "i"
    assert table["GroupID"].tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    "text",
    [
        "GroupID,Biomass\n1,NA\n2,3.5\n",  # no column of names
        "GroupID,GroupName\n",  # no rows
        "GroupID,GroupName\n1,\n2,\n",  # no name in any row
        "GroupID,GroupName\n1,Cod\n2,Sprat\n3,\n",  # nothing pandas mistakes
        # names that are all numbers: read as numbers, as before
        "FleetID,FleetName\n1,7\n2,12\n",
        "FleetID,FleetName\n1,007\n2,1.5\n",
        "FleetID,FleetName\n1,True\n2,False\n",
        # a column of numbers whose heading is a group's name
        "Time,Algae,Shrimp Suriname\n2000,1.0,1.5\n2001,1.1,NA\n",
        "Time,Algae,Shrimp Suriname\n2000,1.0,NA\n2001,1.1,NA\n",
        "Time,Algae,Shrimp Suriname\n2000,1.0,low\n2001,1.1,NA\n",
        "Time,Algae,Suriname\n2000,1.0,1.5\n2001,1.1,NA\n",
        "Time,Algae,Suriname\n2000,1.0,NA\n2001,1.1,NA\n",
        "Time,Algae,Suriname\n2000,1.0,low\n2001,1.1,NA\n",
        # text that is not a name
        "ModelID,Name,LastSaved,UnitCurrency,Description\n1,Bay,45997.883,5,None\n",
        "ShapeID,Title,NameLocal\n1,NA,None\n2,007,12\n",
    ],
)
def test_a_table_is_read_as_before_where_no_name_was_lost(text):
    table = _table_csv.read_table_csv(text)

    pd.testing.assert_frame_equal(table, _plain(text))


def test_a_table_is_read_the_same_from_text_bytes_and_an_open_buffer():
    text = 'GroupID,GroupName\n1,"NA"\n2,"Šprotas"\n'
    buffer = io.StringIO()
    buffer.write(text)  # left at its end, as a reader that wrote it leaves it

    from_text = _table_csv.read_table_csv(text)
    from_bytes = _table_csv.read_table_csv(text.encode("utf-8"))
    from_buffer = _table_csv.read_table_csv(buffer)

    assert from_text["GroupName"].tolist() == ["NA", "Šprotas"]
    pd.testing.assert_frame_equal(from_text, from_bytes)
    pd.testing.assert_frame_equal(from_text, from_buffer)


@pytest.mark.parametrize(
    "text, readings",
    [
        ("GroupID,GroupName\n1,Cod\n2,Sprat\n", 1),  # every name is there
        ("GroupID,Biomass\n1,NA\n2,3.5\n", 1),  # no column of names
        ("FleetID,FleetName\n1,7\n2,12\n", 1),  # numbers, none missing
        ("FleetID,FleetName\n1,7\n2,NA\n", 2),  # a name lost among numbers
        ("GroupID,GroupName\n1,Cod\n2,NA\n", 2),  # a name may have been lost
        ("GroupID,GroupName\n1,Cod\n2,\n", 2),  # ... or was never written
    ],
)
def test_a_table_is_read_a_second_time_only_when_a_name_may_be_lost(
    text, readings, monkeypatch
):
    seen = []
    read_csv = pd.read_csv

    def counting(*args, **kwargs):
        seen.append(kwargs)
        return read_csv(*args, **kwargs)

    monkeypatch.setattr(_table_csv.pd, "read_csv", counting)

    _table_csv.read_table_csv(text)

    assert len(seen) == readings


@pytest.mark.parametrize(
    "text, error",
    [
        ("", pd.errors.EmptyDataError),
        ("GroupID,GroupName\n1,NA\n2,Cod,x,y\n", pd.errors.ParserError),
    ],
)
def test_what_pandas_refuses_is_refused_the_same_way(text, error):
    with pytest.raises(error) as plain:
        _plain(text)
    with pytest.raises(error) as ours:
        _table_csv.read_table_csv(text)

    assert str(ours.value) == str(plain.value)


def test_an_odd_table_keeps_the_shape_pandas_gives_it():
    # one more cell in each row than there are column names: pandas takes
    # the first cells for the index, here 0 and 1 as of a regular table
    text = "GroupID,GroupName\n0,NA,x\n1,Cod,y\n"

    table = _table_csv.read_table_csv(text)

    pd.testing.assert_frame_equal(table, _plain(text))


def test_two_columns_of_one_name_do_not_stop_the_read():
    # pandas renames the second, which is then read as any other column
    text = "GroupID,GroupName,GroupName\n1,NA,None\n2,Cod,Sprat\n"

    table = _table_csv.read_table_csv(text)

    assert table.iloc[:, 0].tolist() == [1, 2]
    assert table.iloc[:, 1].tolist() == ["NA", "Cod"]
    pd.testing.assert_series_equal(table.iloc[:, 2], _plain(text).iloc[:, 2])


# --- the rule the three share: a column of numbers, whatever it is headed ------


def _column_of(cells, heading="Fleet"):
    """The table of one such column, as text, and the column as it is read."""
    text = f"Time,{heading}\n" + "".join(
        f"{row},{cell}\n" for row, cell in enumerate(cells)
    )
    return text, _table_csv.read_table_csv(text)[heading]


def _is_as_pandas_reads(numbers, text, heading="Fleet"):
    """The column is, cell for cell, what pandas reads where no name is kept."""
    pd.testing.assert_series_equal(numbers, _plain(text)[heading], check_exact=True)


def test_a_column_of_numbers_is_read_as_numbers_whatever_it_is_headed():
    text, column = _column_of(["0.5", "NA", "0.6"])
    assert column.tolist() == [0.5, "NA", 0.6]

    numbers = _table_csv.number_column(column)

    _is_as_pandas_reads(numbers, text)
    assert numbers.dtype == float
    assert np.isnan(numbers.tolist()[1])


@pytest.mark.parametrize("spelling", EVERY_SPELLING)
def test_every_spelling_of_a_number_left_out_is_a_missing_number_again(spelling):
    text, column = _column_of(["0.5", spelling, "0.6"])

    _is_as_pandas_reads(_table_csv.number_column(column), text)


@pytest.mark.parametrize(
    "cells",
    [
        ["NA", "None", "null"],  # nothing but numbers left out
        ["7", "N/A", "12"],  # whole numbers
        ["0.5", "", "NA"],  # an empty cell beside one
        ['"NA"', "1.5", '"2"'],  # in quotes, as mdb-export prints a text
        ["True", "NA", "False"],
        ["abc", "NA", "0.6"],  # what is no number stays the text it was read as
        ["0.5", "NAN", " NA", "na"],  # what pandas does not take for missing
        # numbers that are not written as they are kept
        ["0.41093048735583115", "NA", "0.30000000000000004", "1e-320", "1e400"],
    ],
)
def test_a_number_column_is_what_pandas_reads_where_no_name_is_kept(cells):
    text, column = _column_of(cells)

    _is_as_pandas_reads(_table_csv.number_column(column), text)


def test_what_is_no_number_is_not_made_one():
    # a text that is no spelling of a missing value: the column stays text,
    # and its reader fails or passes it over as it did before
    _, column = _column_of(["0.5", "abc", "NA"])

    numbers = _table_csv.number_column(column)

    assert numbers.tolist()[:2] == ["0.5", "abc"]
    assert pd.isna(numbers.tolist()[2])


@pytest.mark.parametrize(
    "text, heading",
    [
        ("Time,Notes\n0,abc\n1,NA\n", "Notes"),  # not headed like names
        ("Time,Fleet\n0,0.5\n1,\n", "Fleet"),  # numbers, and nothing put back
        ("GroupID,GroupName\n1,Cod\n2,Eel\n", "GroupName"),  # names, none lost
        ("Time,Fleet\n0,1\n1,2\n", "Fleet"),  # whole numbers
    ],
)
def test_a_column_in_which_no_text_was_put_back_is_returned_as_it_is(text, heading):
    column = _table_csv.read_table_csv(text)[heading]

    assert _table_csv.number_column(column) is column


def test_a_column_not_headed_like_names_is_left_alone_whatever_it_holds():
    # no reader gives such a column: the rule puts no text back under it
    column = pd.Series([0.5, "NA", 0.6], name="Zoo")

    assert _table_csv.number_column(column) is column


def test_the_table_keeps_what_it_holds_when_a_column_is_read_as_numbers():
    table = _table_csv.read_table_csv("GroupName,Fleet\nNA,0.5\nCod,NA\n")

    _table_csv.number_column(table["Fleet"])

    assert table["GroupName"].tolist() == ["NA", "Cod"]
    assert table["Fleet"].tolist() == [0.5, "NA"]


def test_only_the_columns_asked_for_are_read_as_numbers():
    text = "Group,Name,Fleet\nNA,0.5,NA\nCod,NA,0.25\n"
    table = _table_csv.read_table_csv(text)

    numbers = _table_csv.number_columns(table, ["Name"])

    assert numbers["Group"].tolist() == ["NA", "Cod"]
    _is_as_pandas_reads(numbers["Name"], text, "Name")
    assert numbers["Fleet"].tolist() == ["NA", 0.25]
    assert list(numbers.columns) == ["Group", "Name", "Fleet"]
    # and the table given is as it was
    assert table["Name"].tolist() == [0.5, "NA"]


def test_a_table_with_no_such_column_is_returned_as_it_is():
    table = _table_csv.read_table_csv("Group,Zoo,Name\nNA,0.5,0.1\nCod,NA,\n")

    assert _table_csv.number_columns(table, ["Zoo", "Name"]) is table


def test_columns_of_one_heading_are_each_read_as_numbers():
    # pandas renames a second column of a heading; a table put together
    # afterwards may still have two
    table = pd.DataFrame([[0.5, "NA"], ["NA", 0.25]], columns=["Name", "Name"])

    numbers = _table_csv.number_columns(table, ["Name"])

    assert numbers.iloc[:, 0].tolist()[0] == 0.5
    assert np.isnan(numbers.iloc[:, 0].tolist()[1])
    assert np.isnan(numbers.iloc[:, 1].tolist()[0])
    assert numbers.iloc[:, 1].tolist()[1] == 0.25


# --- the readers' own tables ---------------------------------------------------


def test_a_bundle_table_keeps_a_name_that_looks_missing(tmp_path):
    path = _bundle_of(
        {"EcopathGroup": "GroupID,GroupName,Type\n1,NA,1\n2,Cod,0\n3,null,2\n"},
        tmp_path,
    )

    names = read_ewemdb_table(path, "EcopathGroup")["GroupName"].tolist()

    assert names == ["NA", "Cod", "null"]
