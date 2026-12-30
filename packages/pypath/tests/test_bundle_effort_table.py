"""The effort matrix of a scenario read from a bundle with a forcing table.

A bundle of CSV tables made by hand may give a series by group in a table
``EcosimForcing``, which is not a table an export writes.

The effort matrix of a scenario read from such a bundle had one column,
whatever the number of fleets. A run takes a missing column for base effort,
so nothing showed until something wrote to a gear's column:
``adjust_fishing`` on a gear, or a fleet's effort shape from the tables an
export writes. Each stopped with an IndexError.
"""

import warnings
import zipfile

import numpy as np
import pytest

from pypath.core.adjustments import adjust_fishing
from pypath.core.ecosim import rsim_run
from pypath.io.ewemdb import ecosim_scenario_from_ewemdb, read_ewemdb

MODEL = {
    "EcopathGroup": (
        "GroupID,GroupName,Type,Biomass,PB,QB,EE\n"
        "1,Algae,1,20,150,,\n2,Zoo,0,8,30,100,\n3,Detritus,2,10,,,\n"
    ),
    "EcopathDietComp": "PredID,PreyID,Diet\n2,1,0.8\n2,3,0.2\n",
    "EcosimScenario": (
        "ScenarioID,ScenarioName,StartYear,EndYear,NumYears\n1,Test,2000,2001,2\n"
    ),
}
# The fleets of the model, by their number
FLEETS = {
    0: {},
    1: {
        "EcopathFleet": "FleetID,FleetName\n1,Trawl\n",
        "EcopathCatch": "GroupID,FleetID,Landing\n2,1,0.5\n",
    },
    2: {
        "EcopathFleet": "FleetID,FleetName\n1,Trawl\n2,Net\n",
        "EcopathCatch": "GroupID,FleetID,Landing\n2,1,0.5\n2,2,0.25\n",
    },
}
# A series by group that changes nothing
FORCING = {
    "EcosimForcing": (
        "ScenarioID,Time,Parameter,Group,Value\n"
        "1,0,ForcedMort,Algae,1.0\n1,1,ForcedMort,Algae,1.0\n"
    )
}
# The tables an export writes for a fleet's effort: a shape for the trawl
SHAPE_FOR_THE_TRAWL = {
    "EcosimScenarioFleet": "ScenarioID,EcopathFleetID,FishRateShapeID\n1,1,7\n1,2,0\n",
    "EcosimShapeFishRate": "ShapeID,zScale\n7," + " ".join(["0.5"] * 24) + "\n",
}
MONTHS = 24
TRAWL, NET = 1, 2  # their columns of the effort matrix, after Outside


def _bundle(tmp_path, name, fleets=2, forcing=True, **tables):
    tables = {**MODEL, **FLEETS[fleets], **(FORCING if forcing else {}), **tables}
    path = tmp_path / f"{name}.ewecsv.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for table, text in tables.items():
            archive.writestr(f"{table}.csv", text)
    return str(path)


def _scenario(path, scenario=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ecosim_scenario_from_ewemdb(path, scenario=scenario)


def _effort(scenario):
    return np.asarray(scenario.fishing.ForcedEffort, dtype=float)


def _zoo_at_the_end(scenario):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = rsim_run(scenario, method="RK4")
    zoo = list(scenario.params.spname).index("Zoo")
    return float(np.asarray(run.out_Biomass)[-1, zoo])


@pytest.mark.parametrize("forcing", [True, False])
@pytest.mark.parametrize("fleets", [0, 1, 2])
def test_the_effort_matrix_has_a_column_for_each_gear(fleets, forcing, tmp_path):
    scenario = _scenario(_bundle(tmp_path, "columns", fleets, forcing))

    assert int(scenario.params.NUM_GEARS) == fleets
    assert _effort(scenario).shape == (MONTHS, fleets + 1)


def test_the_reader_gives_the_matrix_a_column_for_each_gear(tmp_path):
    """The scenario's entry as the reader leaves it, which the import takes
    over and another program may take as it is."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = read_ewemdb(_bundle(tmp_path, "entry"), include_ecosim=True)

    effort = params.ecosim["scenarios"][0]["rsim_fishing"].ForcedEffort

    assert np.asarray(effort).shape == (MONTHS, 3)
    assert np.all(np.asarray(effort) == 1.0)


def test_a_gear_of_the_scenario_can_be_given_an_effort(tmp_path):
    """It stopped with an IndexError: the gear had no column."""
    scenario = _scenario(_bundle(tmp_path, "adjust"))

    adjust_fishing(scenario, "ForcedEffort", group="Trawl", sim_year=2001, value=2.0)

    effort = _effort(scenario)
    assert effort[:, TRAWL].tolist() == [1.0] * 12 + [2.0] * 12
    assert effort[:, NET].tolist() == [1.0] * MONTHS


def test_a_fleets_effort_shape_is_applied_beside_a_forcing_table(tmp_path):
    """The import itself stopped with an IndexError when the bundle had a
    forcing table too."""
    scenario = _scenario(_bundle(tmp_path, "shape", **SHAPE_FOR_THE_TRAWL))

    effort = _effort(scenario)
    assert effort[:, TRAWL].tolist() == pytest.approx([0.5] * MONTHS)
    assert effort[:, NET].tolist() == [1.0] * MONTHS


def test_a_forcing_table_that_changes_nothing_leaves_the_run_as_it_was(tmp_path):
    without = _zoo_at_the_end(_scenario(_bundle(tmp_path, "plain", forcing=False)))
    beside = _zoo_at_the_end(_scenario(_bundle(tmp_path, "beside", forcing=True)))

    assert beside == pytest.approx(without, rel=1e-12)
