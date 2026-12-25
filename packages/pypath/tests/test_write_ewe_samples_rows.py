"""The rows write_ewe_samples puts into a database's sample tables.

When EwE loads a sample it takes every value above -9999 as an input of
the model (cEcopathSampleManager.LoadSnapshot, EwE 6.7.144), 0 included.
The writer wrote 0 for what a container does not hold: a group's biomass
accumulation and its rate, a catch's discards. Loading such a sample in
EwE set them to 0 in the model.

No Access ODBC driver here: a fake pyodbc records the SQL, and the rows it
records are read back through a CSV bundle.
"""

import re
import sys
import types
import zipfile

import numpy as np
import pandas as pd
import pytest

from pypath.core.sampling import (
    EcopathDietCompSample,
    EcopathGroupCatchSample,
    EcopathGroupSample,
    SampleContainer,
)
from pypath.io.ewe_writer import write_ewe_samples
from pypath.io.ewemdb import read_ewe_samples

NOT_GIVEN = -9999.0
TABLES = {
    "EcopathGroup": pd.DataFrame(
        {"GroupID": [20, 10, 30], "GroupName": ["Zooplankton", "Algae", "Detritus"]}
    ),
    "EcopathFleet": pd.DataFrame({"FleetID": [5], "FleetName": ["Trawl"]}),
    "EcopathSample": pd.DataFrame({"SampleID": [3, 8]}),
}


class _Cursor:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, *params):
        self.conn.calls.append((sql, params))
        return self

    def close(self):
        pass


class _Conn:
    def __init__(self):
        self.calls = []
        self.autocommit = False

    def cursor(self):
        return _Cursor(self)

    def close(self):
        pass


@pytest.fixture
def written(monkeypatch, tmp_path):
    """write_ewe_samples on a fake driver: the rows of each table it fills."""
    conn = _Conn()
    fake = types.ModuleType("pyodbc")
    fake.connect = lambda conn_str: conn
    fake.Error = RuntimeError
    path = tmp_path / "model.eweaccdb"
    path.write_bytes(b"")

    def write(container):
        # the fakes are in place for the writing only: what is read back
        # afterwards goes through the real readers
        with monkeypatch.context() as patched:
            patched.setitem(sys.modules, "pyodbc", fake)
            patched.setattr(
                "pypath.io._access_writer._find_access_driver",
                lambda: "Fake Access Driver",
            )
            patched.setattr(
                "pypath.io.ewemdb.list_ewemdb_tables", lambda p: list(TABLES)
            )
            patched.setattr(
                "pypath.io.ewemdb.read_ewemdb_table", lambda p, t: TABLES[t]
            )
            first = write_ewe_samples(container, str(path))
        tables = {}
        for sql, params in conn.calls:
            found = re.match(r"INSERT INTO \[(\w+)\] \(([^)]*)\)", sql)
            if found:
                columns = [c.strip() for c in found.group(2).split(",")]
                tables.setdefault(found.group(1), []).append(
                    dict(zip(columns, params[0]))
                )
        return first, {name: pd.DataFrame(rows) for name, rows in tables.items()}

    return write


def _container(**more):
    container = SampleContainer(n_replicates=2)
    container.add_group_sample(
        EcopathGroupSample(
            group_name="Zooplankton",
            biomass_samples=np.array([2.2, 2.4]),
            pb_samples=np.array([12.0, 14.0]),
            qb_samples=np.array([42.0, 44.0]),
            ee_samples=np.array([np.nan, NOT_GIVEN]),  # the balance's to find
            ba_rate_samples=more.get("ba_rate"),
        )
    )
    container.add_diet_sample(
        EcopathDietCompSample("Zooplankton", "Algae", np.array([0.8, 1.0]))
    )
    container.add_diet_sample(
        EcopathDietCompSample("Zooplankton", "Detritus", more.get("detritus"))
        if "detritus" in more
        else EcopathDietCompSample("Zooplankton", "Detritus", np.array([0.2, 0.0]))
    )
    container.add_catch_sample(
        EcopathGroupCatchSample(
            group_name="Zooplankton",
            fleet_name="Trawl",
            catch_samples=np.array([1.2, 1.4]),
            discard_samples=more.get("discards"),
        )
    )
    return container


def test_what_a_container_does_not_hold_is_marked_not_given(written):
    """0 there is a value to EwE: it reset the model's accumulation and
    discards when the sample was loaded."""
    _, tables = written(_container())

    groups = tables["EcopathGroupSample"]
    assert list(groups["BiomAcc"]) == [NOT_GIVEN, NOT_GIVEN]
    assert list(groups["BiomAccRate"]) == [NOT_GIVEN, NOT_GIVEN]
    assert list(tables["EcopathGroupCatchSample"]["Discards"]) == [NOT_GIVEN] * 2


def test_discards_and_the_accumulation_rate_are_written(written):
    container = _container(
        ba_rate=np.array([0.02, 0.04]), discards=np.array([0.42, 0.44])
    )

    _, tables = written(container)

    assert list(tables["EcopathGroupSample"]["BiomAccRate"]) == [0.02, 0.04]
    assert list(tables["EcopathGroupCatchSample"]["Discards"]) == [0.42, 0.44]
    assert list(tables["EcopathGroupCatchSample"]["Landing"]) == [1.2, 1.4]


def test_a_parameter_the_balance_finds_is_written_as_ewes_placeholder(written):
    """NaN is how PyPath marks it; EwE's loader fails on an empty cell."""
    _, tables = written(_container())

    assert list(tables["EcopathGroupSample"]["EcoEfficiency"]) == [NOT_GIVEN] * 2


def test_a_diet_link_that_is_not_given_gets_no_row(written):
    """EwE's loader fails on an empty cell, and with it the whole table."""
    container = _container(detritus=np.array([np.nan, 0.3]))

    _, tables = written(container)

    diets = tables["EcopathDietCompSample"]
    detritus = diets[diets["PreyID"] == 30]
    assert list(detritus["Diet"]) == [0.3]
    assert len(diets[diets["PreyID"] == 10]) == 2


def test_the_samples_written_are_read_back(written, tmp_path):
    """Each replicate becomes a sample of its own, after those the
    database has; read_ewe_samples gives the container back."""
    container = _container(
        ba_rate=np.array([0.02, 0.04]), discards=np.array([0.42, 0.44])
    )

    first, tables = written(container)

    assert first == 9  # the database has samples 3 and 8
    bundle = tmp_path / "written.ewecsv.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        for name, table in {**TABLES, **tables}.items():
            archive.writestr(f"{name}.csv", table.to_csv(index=False))
    back = read_ewe_samples(str(bundle))

    assert back.sample_ids == [9, 10]
    zooplankton = back.group_samples["Zooplankton"]
    assert list(zooplankton.biomass_samples) == [2.2, 2.4]
    assert list(zooplankton.ee_samples) == [NOT_GIVEN, NOT_GIVEN]
    assert list(zooplankton.ba_rate_samples) == [0.02, 0.04]
    detritus = back.diet_samples[("Zooplankton", "Detritus")]
    assert list(detritus.diet_fraction_samples) == [0.2, 0.0]
    trawl = back.catch_samples[("Zooplankton", "Trawl")]
    assert list(trawl.catch_samples) == [1.2, 1.4]
    assert list(trawl.discard_samples) == [0.42, 0.44]
