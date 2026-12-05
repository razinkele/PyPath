"""I/O tests for pedigree functions."""

from unittest.mock import patch

import pandas as pd
import pytest


class TestPedigreeSchema:
    def test_pedigree_table_exists(self):
        from pypath.io._ewe_schema import EWE_TABLES

        assert "Pedigree" in EWE_TABLES

    def test_pedigree_table_columns(self):
        from pypath.io._ewe_schema import EWE_TABLES

        tbl = EWE_TABLES["Pedigree"]
        assert tbl["LevelID"] == "INTEGER"
        assert tbl["VarName"] == "TEXT"
        assert tbl["IndexValue"] == "DOUBLE"
        assert tbl["Confidence"] == "DOUBLE"

    def test_group_pedigree_table_exists(self):
        from pypath.io._ewe_schema import EWE_TABLES

        assert "EcopathGroupPedigree" in EWE_TABLES
        tbl = EWE_TABLES["EcopathGroupPedigree"]
        assert "GroupID" in tbl
        assert "VarName" in tbl
        assert "LevelID" in tbl

    def test_sample_tables_exist(self):
        from pypath.io._ewe_schema import EWE_TABLES

        for name in [
            "EcopathSample",
            "EcopathGroupSample",
            "EcopathDietCompSample",
            "EcopathGroupCatchSample",
        ]:
            assert name in EWE_TABLES


class TestReadPedigree:
    def test_reads_pedigree_levels(self):
        from pypath.io.ewemdb import read_pedigree

        ped_df = pd.DataFrame(
            [
                {
                    "LevelID": 6,
                    "LevelName": "Guesstimate",
                    "VarName": "PBInput",
                    "Sequence": 1,
                    "IndexValue": 0.1,
                    "Confidence": 70.0,
                    "LevelColor": 0,
                    "Description": "",
                },
                {
                    "LevelID": 7,
                    "LevelName": "Other model",
                    "VarName": "PBInput",
                    "Sequence": 2,
                    "IndexValue": 0.2,
                    "Confidence": 60.0,
                    "LevelColor": 0,
                    "Description": "",
                },
            ]
        )
        gp_df = pd.DataFrame(
            [
                {"GroupID": 1, "VarName": "PBInput", "LevelID": 6},
            ]
        )

        table_map = {
            "Pedigree": ped_df,
            "EcopathGroupPedigree": gp_df,
        }
        with patch(
            "pypath.io.ewemdb.list_ewemdb_tables", return_value=list(table_map.keys())
        ):
            with patch(
                "pypath.io.ewemdb.read_ewemdb_table",
                side_effect=lambda path, tbl: table_map[tbl],
            ):
                config, group_ped = read_pedigree("fake.eweaccdb")

        # The CV comes from the level's Confidence (+/- percent; EwE's MC
        # limits are mean +/- 2 CV mean, so CV = Confidence / 200), not its
        # IndexValue (the data-quality index, higher = better data).
        assert config.level_to_cv["PBInput"][6] == pytest.approx(0.35)
        assert config.level_to_cv["PBInput"][7] == pytest.approx(0.3)
        assert len(group_ped) == 1
        assert group_ped.iloc[0]["CV"] == pytest.approx(0.35)

    def test_missing_tables_returns_empty(self):
        from pypath.io.ewemdb import read_pedigree

        with patch(
            "pypath.io.ewemdb.list_ewemdb_tables", return_value=["SomeOtherTable"]
        ):
            config, group_ped = read_pedigree("fake.eweaccdb")

        assert config.level_to_cv == {}
        assert len(group_ped) == 0

    def test_db_exception_returns_empty(self):
        from pypath.io.ewemdb import EwEDatabaseError, read_pedigree

        with patch(
            "pypath.io.ewemdb.list_ewemdb_tables",
            side_effect=EwEDatabaseError("No driver"),
        ):
            config, group_ped = read_pedigree("fake.eweaccdb")

        assert len(group_ped) == 0


class TestPedigreeTimeout:
    def test_mdb_timeout_returns_empty(self):
        import subprocess

        from pypath.io.ewemdb import read_pedigree

        with patch(
            "pypath.io.ewemdb.list_ewemdb_tables",
            return_value=["Pedigree", "EcopathGroupPedigree"],
        ):
            with patch(
                "pypath.io.ewemdb.read_ewemdb_table",
                side_effect=subprocess.TimeoutExpired("mdb-export", 60),
            ):
                config, group_ped = read_pedigree("fake.eweaccdb")
        assert config.level_to_cv == {}
        assert len(group_ped) == 0


class TestPedigreeOnImport:
    def test_database_pedigree_fills_params(self):
        from pypath.core.params import create_rpath_params
        from pypath.io.ewemdb import _apply_ewe_pedigree

        params = create_rpath_params(["Zoo", "Fish", "Detritus", "Fleet"], [0, 0, 2, 3])
        # EwE GroupIDs follow creation order, not the model order
        groups_df = pd.DataFrame(
            {"GroupID": [2, 1, 3], "GroupName": ["Zoo", "Fish", "Detritus"]}
        )
        group_ped = pd.DataFrame(
            [
                {"GroupID": 2, "VarName": "BiomassAreaInput", "CV": 0.3},
                {"GroupID": 2, "VarName": "DietComp", "CV": 0.6},
                {"GroupID": 1, "VarName": "PBInput", "CV": 0.2},
                {"GroupID": 1, "VarName": "QBInput", "CV": 0.4},
                {"GroupID": 1, "VarName": "TCatchInput", "CV": 0.5},
                {"GroupID": 9, "VarName": "PBInput", "CV": 0.1},
            ]
        )
        with patch("pypath.io.ewemdb.read_pedigree", return_value=(None, group_ped)):
            n = _apply_ewe_pedigree(params, "fake.eweaccdb", groups_df, "GroupName")

        ped = params.pedigree.set_index("Group")
        assert n == 5
        assert ped.loc["Zoo", "Biomass"] == pytest.approx(0.3)
        assert ped.loc["Zoo", "Diet"] == pytest.approx(0.6)
        assert ped.loc["Fish", "PB"] == pytest.approx(0.2)
        assert ped.loc["Fish", "QB"] == pytest.approx(0.4)
        assert ped.loc["Fish", "Fleet"] == pytest.approx(0.5)
        # Entries the database does not assign keep the default
        assert ped.loc["Zoo", "PB"] == pytest.approx(1.0)
        assert ped.loc["Detritus", "Biomass"] == pytest.approx(1.0)

    def test_no_pedigree_leaves_defaults(self):
        from pypath.core.params import create_rpath_params
        from pypath.io.ewemdb import _apply_ewe_pedigree

        params = create_rpath_params(["Zoo", "Detritus"], [0, 2])
        before = params.pedigree.copy()
        empty = pd.DataFrame(columns=["GroupID", "VarName", "CV"])
        with patch("pypath.io.ewemdb.read_pedigree", return_value=(None, empty)):
            n = _apply_ewe_pedigree(
                params,
                "fake.eweaccdb",
                pd.DataFrame({"GroupID": [1, 2], "GroupName": ["Zoo", "Detritus"]}),
                "GroupName",
            )
        assert n == 0
        pd.testing.assert_frame_equal(params.pedigree, before)
