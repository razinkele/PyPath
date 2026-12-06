"""EwE's Ecopath Statistics against the EwE 6.7.144 oracle.

``data/ewe_oracle/*/ecopath_stats.csv`` hold the total system throughput,
B/TST and connectance EwE reports for the balanced LT2022 base model, two
purpose-built LT2022 cases (a group that emigrates, negative other
mortality) and the Black Sea test case (two detritus pools with fates to
themselves). The databases are not in the repository (``Data/`` beside the
checkout, some of them untracked); a test skips without its database or a
database driver.
"""

import csv
import logging
import warnings
from pathlib import Path

import pytest

from pypath.core.analysis import calculate_network_indices
from pypath.core.ecopath import rpath
from pypath.core.indicators import ewe_total_system_throughput, system_maturity

DATA = Path(__file__).parents[3] / "Data"
ORACLE = Path(__file__).parent / "data" / "ewe_oracle"


def _stats():
    out = {}
    for folder in ("lt2022", "blacksea"):
        with (ORACLE / folder / "ecopath_stats.csv").open() as f:
            for row in csv.DictReader(f):
                out.setdefault(row["database"], {})[row["parameter"]] = float(
                    row["value"]
                )
    return out


STATS = _stats()


def _access_driver_usable(ewemdb) -> bool:
    """Whether read_ewemdb has a reader: mdb-tools, or an ODBC module that
    lists a Microsoft Access driver (pyodbc can import without one)."""
    if ewemdb.HAS_MDB_TOOLS:
        return True
    # ewemdb binds pypyodbc to the same name when pyodbc is missing
    if not (ewemdb.HAS_PYODBC or ewemdb.HAS_PYPYODBC):
        return False
    try:
        drivers = ewemdb.pyodbc.drivers()
    except Exception as e:  # an ODBC manager that cannot list its drivers
        logging.getLogger(__name__).debug("listing ODBC drivers failed: %s", e)
        return False
    return any("Microsoft Access Driver" in d for d in drivers)
    return False


def _model(database):
    from pypath.io import ewemdb

    path = DATA / f"{database}.eweaccdb"
    if not path.exists():
        pytest.skip(f"{path.name} not available")
    if not _access_driver_usable(ewemdb):
        pytest.skip("no database reader: install mdb-tools or an Access ODBC driver")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(ewemdb.read_ewemdb(str(path)))


@pytest.mark.parametrize("database", sorted(STATS))
def test_ecopath_statistics_are_ewes(database):
    """EwE computes in single precision: agreement to ~1e-7."""
    r = _model(database)
    expected = STATS[database]
    tst = expected["Total system throughput"]
    assert ewe_total_system_throughput(r) == pytest.approx(tst, rel=1e-6)
    sm = system_maturity(r)
    assert sm.total_system_throughput == pytest.approx(tst, rel=1e-6)
    assert sm.b_tst_ratio == pytest.approx(
        expected["Total biomass/total throughput"], rel=1e-6
    )
    assert calculate_network_indices(r).connectance == pytest.approx(
        expected["Connectance index"], rel=1e-6
    )


def test_access_driver_check():
    """The skip needs a reader that can open the database: an ODBC module
    without an Access driver does not count, mdb-tools does."""
    from types import SimpleNamespace

    def ewemdb(mdb=False, drivers=None):
        odbc = None if drivers is None else SimpleNamespace(drivers=lambda: drivers)
        return SimpleNamespace(
            HAS_MDB_TOOLS=mdb,
            HAS_PYODBC=odbc is not None,
            HAS_PYPYODBC=False,
            pyodbc=odbc,
        )

    assert _access_driver_usable(ewemdb(mdb=True))
    assert not _access_driver_usable(ewemdb())
    assert not _access_driver_usable(ewemdb(drivers=["SQL Server"]))
    assert _access_driver_usable(
        ewemdb(drivers=["Microsoft Access Driver (*.mdb, *.accdb)"])
    )
