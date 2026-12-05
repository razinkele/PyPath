"""I/O tests for pedigree functions."""

from unittest.mock import patch

import numpy as np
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
        assert config.level_to_index["PBInput"][6] == pytest.approx(0.1)
        assert group_ped.iloc[0]["IndexValue"] == pytest.approx(0.1)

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


class TestModelPedigreeIndex:
    """EwE's model pedigree index and measure of fit (ComputePedigree)."""

    @staticmethod
    def _params():
        from pypath.core.params import create_rpath_params

        params = create_rpath_params(
            ["Fish", "Zoo", "Phyto", "Mixo", "Detritus", "Fleet"],
            [0, 0, 1, 0.5, 2, 3],
        )
        params.model["Fleet"] = [1.0, 0.0, 0.0, 0.0, 0.0, np.nan]
        nan = np.nan
        params.pedigree_index_values = pd.DataFrame(
            {
                "Group": ["Fish", "Zoo", "Phyto", "Mixo", "Detritus", "Fleet"],
                "Biomass": [1.0, 0.7, 0.4, 0.6, 1.0, nan],
                "PB": [0.5, 0.2, 1.0, 0.6, nan, nan],
                "QB": [0.5, 0.2, 1.0, 0.6, nan, nan],
                "Diet": [1.0, nan, 0.2, 0.6, nan, nan],
                "Catch": [0.7, 1.0, nan, nan, nan, nan],
            }
        )
        return params

    def test_index_and_measure_of_fit(self):
        import math

        from pypath.core.pedigree import model_pedigree_index

        res = model_pedigree_index(self._params())
        # Fish: B, PB, QB, Diet, Catch (has catch) = 1, .5, .5, 1, .7
        # Zoo: B, PB, QB, Diet (unassigned -> 0); no catch, so Catch skipped
        # Phyto (producer): B, Diet only = .4, .2
        # Mixo (0 < Type < 1, living): B, PB, QB, Diet = .6 x 4
        # Detritus and the fleet are skipped.
        values = [1, 0.5, 0.5, 1, 0.7, 0.7, 0.2, 0.2, 0, 0.4, 0.2] + [0.6] * 4
        p = sum(values) / len(values)
        assert res.n_inputs == len(values) == 15
        assert res.n_unassigned == 1
        assert res.n_living == 4
        assert res.mean_index == pytest.approx(p)
        assert res.mean_t_star == pytest.approx(p * math.sqrt(2) / math.sqrt(1 - p * p))
        # EwE 6.7.144 rounds its Integer running total at every step (half to
        # even), in model order: 1, 1.5->2, 2.5->2, 3, 3.7->4, 4.7->5, 5.2->5,
        # 5.2->5, 5, 5.4->5, 5.2->5, then 5.6->6, 6.6->7, 7.6->8, 8.6->9.
        assert res.index == pytest.approx(9 / 15)
        assert res.t_star == pytest.approx(0.6 * math.sqrt(2) / math.sqrt(1 - 0.36))

    def test_none_without_ewe_pedigree(self):
        from pypath.core.params import create_rpath_params
        from pypath.core.pedigree import model_pedigree_index

        params = create_rpath_params(["Zoo", "Detritus"], [0, 2])
        assert model_pedigree_index(params) is None

    def test_t_star_undefined_for_perfect_index(self):
        from pypath.core.pedigree import model_pedigree_index

        params = self._params()
        cols = ["Biomass", "PB", "QB", "Diet", "Catch"]
        params.pedigree_index_values[cols] = 1.0
        res = model_pedigree_index(params)
        assert res.index == pytest.approx(1.0)
        assert res.t_star is None

    def test_import_stores_index_values(self):
        from pypath.core.params import create_rpath_params
        from pypath.io.ewemdb import _apply_ewe_pedigree

        params = create_rpath_params(["Zoo", "Detritus", "Fleet"], [0, 2, 3])
        groups_df = pd.DataFrame({"GroupID": [1, 2], "GroupName": ["Zoo", "Detritus"]})
        group_ped = pd.DataFrame(
            [
                {"GroupID": 1, "VarName": "PBInput", "CV": 0.1, "IndexValue": 0.8},
                {"GroupID": 1, "VarName": "TCatchInput", "CV": 0.35, "IndexValue": 0.1},
            ]
        )
        with patch("pypath.io.ewemdb.read_pedigree", return_value=(None, group_ped)):
            _apply_ewe_pedigree(params, "fake.eweaccdb", groups_df, "GroupName")
        iv = params.pedigree_index_values.set_index("Group")
        assert iv.loc["Zoo", "PB"] == pytest.approx(0.8)
        assert iv.loc["Zoo", "Catch"] == pytest.approx(0.1)
        assert pd.isna(iv.loc["Zoo", "Biomass"])


def test_apply_sample_keeps_pedigree_index_values_and_emig_flag():
    from pypath.core.params import create_rpath_params
    from pypath.core.pedigree import apply_sample, model_pedigree_index

    params = create_rpath_params(["A", "B", "C", "Detritus"], [0, 0, 1, 2])
    params.model["Biomass"] = [1.0, 2.0, 3.0, 10.0]
    params.emig_rate_in_ecosim = True
    params.pedigree_index_values = pd.DataFrame(
        {"Group": ["A", "B", "C", "Detritus"], "Biomass": [1.0, 0.5, 0.4, np.nan]}
    )
    sampled = apply_sample(params, {})
    assert sampled.emig_rate_in_ecosim is True
    assert sampled.pedigree_index_values is params.pedigree_index_values
    assert model_pedigree_index(sampled) == model_pedigree_index(params)
