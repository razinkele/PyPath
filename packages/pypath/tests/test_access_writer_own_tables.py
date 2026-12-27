"""What the Access writer keeps out of a database meant for EwE.

A protected-area zone and a mediation collection are written in a layout of
PyPath's own (patches of PyPath's grid; a shape as nine values), under the
names of EwE's tables. In a CSV bundle only PyPath reads them. In an Access
database they went into EwE's own tables, as rows without the cells, months
and function values that EwE reads there.

No Access ODBC driver here: a fake pyodbc records the SQL.
"""

import sys
import types

import numpy as np
import pytest

from pypath.core.mediation import (
    MediationCollection,
    MediationLink,
    make_positive_shape,
)
from pypath.spatial.mpa import MPAConfig, MPAZone


class _Cursor:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, *params):
        self.conn.calls.append((sql, params))
        return self

    def executemany(self, sql, rows):
        self.conn.calls.append((sql, tuple(rows)))
        return self

    def fetchone(self):
        return (0,)

    def fetchall(self):
        return []

    def columns(self, table=None):
        return []

    def close(self):
        pass


class _Conn:
    def __init__(self):
        self.calls = []
        self.autocommit = False

    def cursor(self):
        return _Cursor(self)

    def commit(self):
        pass

    def close(self):
        pass


def _params():
    from pypath.core.params import create_rpath_params

    params = create_rpath_params(["Phyto", "Fish", "Det", "Trawl"], [1, 0, 2, 3])
    params.model["Biomass"] = [10.0, 1.0, 5.0, np.nan]
    params.model["PB"] = [100.0, 1.0, np.nan, np.nan]
    params.model["QB"] = [np.nan, 5.0, np.nan, np.nan]
    params.diet["Fish"] = [1.0, 0.0, 0.0, 0.0]
    return params


@pytest.fixture
def writer(monkeypatch, tmp_path):
    conn = _Conn()
    fake = types.ModuleType("pyodbc")
    fake.connect = lambda conn_str: conn
    fake.Error = RuntimeError
    monkeypatch.setitem(sys.modules, "pyodbc", fake)
    monkeypatch.setattr(
        "pypath.io._access_writer._find_access_driver", lambda: "Fake Access Driver"
    )
    from pypath.io._access_writer import AccessWriter

    access = AccessWriter(_params(), str(tmp_path / "out.eweaccdb"))
    conn.calls.clear()
    access.sql = conn.calls
    return access


def _tables_touched(writer):
    return " ".join(sql for sql, _ in writer.sql)


def test_protected_areas_are_kept_out_of_a_database_for_ewe(writer):
    config = MPAConfig(zones=[MPAZone(mpa_id=1, name="Reserve", patches=[0, 1])])

    with pytest.warns(UserWarning, match="[Pp]rotected areas are not written"):
        writer.write_mpa(config)

    assert "EcospaceScenarioMPA" not in _tables_touched(writer)


def test_a_mediation_collection_is_kept_out_of_a_database_for_ewe(writer):
    collection = MediationCollection(
        shapes=[make_positive_shape(1, "More cover, less predation")],
        links=[MediationLink(shape_id=1, mediator_idx=0, prey_idx=0, pred_idx=1)],
    )

    with pytest.warns(UserWarning, match="mediation collection is not written"):
        writer.write_mediation(collection)

    touched = _tables_touched(writer)
    assert "EcosimShapeMediation" not in touched
    assert "MedWeights" not in touched


def test_an_export_without_them_says_nothing(writer, recwarn):
    writer.write_mpa(None)
    writer.write_mpa(MPAConfig(zones=[]))
    writer.write_mediation(None)

    assert [str(w.message) for w in recwarn.list] == []
    assert writer.sql == []
