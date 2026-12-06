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


def _model(database):
    from pypath.io.ewemdb import EwEDatabaseError, read_ewemdb

    path = DATA / f"{database}.eweaccdb"
    if not path.exists():
        pytest.skip(f"{path.name} not available")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            params = read_ewemdb(str(path))
        except EwEDatabaseError as e:
            # pyodbc can import without an Access driver behind it
            if "driver" in str(e).lower():
                pytest.skip(f"no usable database driver: {e}")
            raise
        return rpath(params)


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
