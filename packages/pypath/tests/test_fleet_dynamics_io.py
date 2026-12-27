"""The schema of the fleet dynamics tables.

What ``read_fleet_dynamics`` reads from them is tested in
``test_ewemdb_side_readers.py``, on databases with EwE's columns.
"""


class TestFleetDynamicsSchema:
    def test_scenario_fleet_table_has_the_columns_ewe_writes(self):
        from pypath.io._ewe_schema import EWE_TABLES

        tbl = EWE_TABLES["EcosimScenarioFleet"]
        assert tbl["EcopathFleetID"] == "INTEGER"
        assert tbl["FishRateShapeID"] == "INTEGER"
        assert tbl["CapDepreciate"] == "DOUBLE"
        assert tbl["CapBaseGrowth"] == "DOUBLE"
        assert tbl["Epower"] == "DOUBLE"
        assert tbl["PCapBase"] == "DOUBLE"
        # EffPower is a column of EcospaceScenarioFleet, not of this table
        assert "EffPower" not in tbl

    def test_quota_table_has_the_columns_ewe_writes(self):
        from pypath.io._ewe_schema import EWE_TABLES

        tbl = EWE_TABLES["EcosimScenarioQuota"]
        assert tbl["EcosimGroupID"] == "INTEGER"
        assert tbl["FleetID"] == "INTEGER"
        assert tbl["QuotaShare"] == "DOUBLE"
        assert tbl["Fweight"] == "DOUBLE"
        assert "TAC" not in tbl

    def test_the_writer_fills_only_columns_the_table_has(self, tmp_path):
        """The scenario fleet rows an export writes fit the table's schema."""
        import warnings
        import zipfile

        import pandas as pd

        from pypath.core.ecopath import rpath
        from pypath.core.ecosim import rsim_scenario
        from pypath.examples import list_example_models, load_example_model
        from pypath.io._ewe_schema import EWE_TABLES
        from pypath.io.ewe_writer import export_model_to_ewe

        params = load_example_model(list_example_models()[0].name)
        path = tmp_path / "model.ewecsv.zip"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scenario = rsim_scenario(rpath(params), params, years=range(1, 3))
            export_model_to_ewe(params, str(path), backend="csv", scenarios=[scenario])

        with zipfile.ZipFile(path) as archive:
            with archive.open("EcosimScenarioFleet.csv") as handle:
                written = pd.read_csv(handle)
        assert len(written) > 0
        assert set(written.columns) <= set(EWE_TABLES["EcosimScenarioFleet"])
