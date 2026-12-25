"""The schema of the protected-area tables.

What ``read_mpa_config`` reads, from a database of EwE and from a bundle of
PyPath's own, is tested in ``test_ewemdb_side_readers.py``.
"""


class TestMPASchema:
    def test_mpa_table_holds_what_a_zone_is(self):
        from pypath.io._ewe_schema import EWE_TABLES

        tbl = EWE_TABLES["EcospaceScenarioMPA"]
        assert tbl["MPAID"] == "INTEGER"
        assert tbl["MPAname"] == "TEXT"
        # a zone of PyPath is patches, bounded by months of the run and of
        # the year
        assert tbl["Patches"] == "MEMO"
        assert tbl["StartMonth"] == "INTEGER"
        assert tbl["EndMonth"] == "INTEGER"
        assert tbl["ActiveMonths"] == "TEXT"
        assert tbl["CapacityBonus"] == "DOUBLE"
        assert tbl["NoTake"] == "YESNO"

    def test_mpa_fishery_table_exists(self):
        from pypath.io._ewe_schema import EWE_TABLES

        assert "EcospaceScenarioMPAFishery" in EWE_TABLES
        tbl = EWE_TABLES["EcospaceScenarioMPAFishery"]
        assert tbl["MPAID"] == "INTEGER"
        assert tbl["FleetID"] == "INTEGER"
        assert tbl["Excluded"] == "YESNO"

    def test_mpa_patch_table_removed(self):
        """EcospaceScenarioMPAPatch doesn't exist in real EwE 6.6+ databases."""
        from pypath.io._ewe_schema import EWE_TABLES

        assert "EcospaceScenarioMPAPatch" not in EWE_TABLES
