"""Suggested habitat preferences go by where a species is usually found.

Two defects, one after the other:

- ``suggest_preferences`` looked for a ``traits`` field with
  ``depth_range_shallow`` and ``depth_range_deep``. A species record has no
  such field, so every suggestion stayed at the default 0.5, after one live
  lookup per group.
- Read from the record's ``depth_range`` instead, the rule "deepest record
  below 200 m" was true of nearly every species found: the range is the
  shallowest and the deepest of the records fetched, and one stray record
  (a cod at 9005 m) is enough. Shelf fish were sent to the deep-sea bed.

The record now also carries percentiles of its occurrence depths, and the
rule reads those. A record that has only a range is judged only where the
range settles it.

No test here uses the network: the lookup is replaced.
"""

from unittest.mock import Mock

import pytest

from pypath.io import biodata
from pypath.io.biodata import (
    SpeciesInfo,
    _fetch_obis_occurrences,
    _merge_species_data,
)
from pypath.io.marine_data import HabitatPreferenceBuilder, lives_in_deep_water

# a type the rule says nothing about, shelf sediment, deep-sea bed
HABITATS = ["A3.1", "A5.2", "A6.1"]

# Depths (m) below which 5, 25, 50, 75 and 95 % of the occurrence records
# lie, as measured on OBIS on 2026-12-25 (first 10,000 records each).
COD = {5: 10.0, 25: 25.0, 50: 44.0, 75: 117.0, 95: 323.0}
GRENADIER = {5: 182.0, 25: 404.0, 50: 599.0, 75: 848.0, 95: 1326.0}


def _record(depth_range, percentiles=None):
    return SpeciesInfo(
        common_name="any",
        scientific_name="Genus species",
        aphia_id=1,
        authority="",
        depth_range=depth_range,
        depth_percentiles=percentiles,
    )


@pytest.fixture
def lookups(monkeypatch):
    """Replace the live lookup; returns the calls it received."""
    records = {}
    calls = []

    def fake(common_name, **kwargs):
        calls.append((common_name, kwargs))
        found = records[common_name]
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(biodata, "get_species_info", fake)
    fake.records = records
    fake.calls = calls
    return fake


def _suggest(groups):
    return HabitatPreferenceBuilder().suggest_preferences(groups, HABITATS).tolist()


# --- the rule ------------------------------------------------------------------


def test_a_shelf_species_is_not_a_deep_water_one_whatever_its_deepest_record():
    assert lives_in_deep_water(COD) is False


def test_a_species_usually_found_below_the_shelf_break_is_a_deep_water_one():
    assert lives_in_deep_water(GRENADIER) is True


# --- suggestions from the percentiles -------------------------------------------


def test_one_stray_deep_record_does_not_send_a_shelf_species_to_the_deep_sea(lookups):
    lookups.records["Cod"] = _record((0.0, 9005.0), COD)
    assert _suggest(["Cod"]) == [[0.5, 0.8, 0.2]]


def test_a_deep_water_species_takes_the_deep_sea_bed(lookups):
    lookups.records["Grenadier"] = _record((0.0, 3516.0), GRENADIER)
    assert _suggest(["Grenadier"]) == [[0.5, 0.8, 0.7]]


# --- a record that has only a range ---------------------------------------------


def test_a_range_wholly_above_the_shelf_break_avoids_the_deep_sea(lookups):
    lookups.records["Flounder"] = _record((0.0, 188.0))
    assert _suggest(["Flounder"]) == [[0.5, 0.8, 0.2]]


def test_a_range_wholly_below_the_shelf_break_takes_the_deep_sea(lookups):
    lookups.records["Rattail"] = _record((450.0, 2100.0))
    assert _suggest(["Rattail"]) == [[0.5, 0.8, 0.7]]


def test_a_range_across_the_shelf_break_is_not_judged(lookups):
    """The shallowest and the deepest record do not say where the rest are."""
    lookups.records["Cod"] = _record((0.0, 9005.0))
    assert _suggest(["Cod"]) == [[0.5, 0.8, 0.5]]


# --- groups with nothing to go by ------------------------------------------------


def test_a_species_with_no_depths_keeps_the_default(lookups):
    lookups.records["Mystery"] = _record(None)
    assert _suggest(["Mystery"]) == [[0.5, 0.5, 0.5]]


def test_a_group_that_is_not_found_keeps_the_default_and_the_rest_go_on(lookups):
    lookups.records["Detritus"] = biodata.SpeciesNotFoundError("no such species")
    lookups.records["Cod"] = _record((0.0, 9005.0), COD)
    assert _suggest(["Detritus", "Cod"]) == [[0.5, 0.5, 0.5], [0.5, 0.8, 0.2]]


def test_only_the_occurrence_depths_are_fetched(lookups):
    """Depths come with the occurrences; the trait tables are not needed."""
    lookups.records["Cod"] = _record((0.0, 9005.0), COD)
    _suggest(["Cod"])
    assert lookups.calls == [
        ("Cod", {"include_occurrences": True, "include_traits": False})
    ]


# --- where the percentiles come from ---------------------------------------------


def _occurrences_with(monkeypatch, depths):
    query = Mock()
    query.execute.return_value = {"data": [{"depth": d} for d in depths]}
    occurrences = Mock()
    occurrences.search.return_value = query
    monkeypatch.setattr(biodata, "occurrences", occurrences)
    monkeypatch.setattr(biodata, "HAS_PYOBIS", True)


def test_the_occurrence_summary_has_percentiles_of_the_depths(monkeypatch):
    # 101 records at 0, 1, ... 100 m: the p-th percentile is p metres
    _occurrences_with(monkeypatch, [float(d) for d in range(101)])
    summary = _fetch_obis_occurrences("Genus species", cache=False)
    assert summary["depth_percentiles"] == pytest.approx(
        {5: 5.0, 25: 25.0, 50: 50.0, 75: 75.0, 95: 95.0}
    )
    assert summary["depth_range"] == (0.0, 100.0)  # as before


def test_one_stray_record_moves_the_range_and_not_the_median(monkeypatch):
    _occurrences_with(monkeypatch, [40.0] * 99 + [9005.0])
    summary = _fetch_obis_occurrences("Genus species", cache=False)
    assert summary["depth_range"] == (40.0, 9005.0)
    assert summary["depth_percentiles"][50] == pytest.approx(40.0)
    assert summary["depth_percentiles"][95] == pytest.approx(40.0)


def test_the_percentiles_read_depths_as_the_range_does(monkeypatch):
    """Negative depths are below the surface; text and gaps are left out."""
    _occurrences_with(monkeypatch, [-30.0, "30", None, "deep", float("nan"), 30.0])
    summary = _fetch_obis_occurrences("Genus species", cache=False)
    assert summary["depth_range"] == (30.0, 30.0)
    assert summary["depth_percentiles"] == pytest.approx(dict.fromkeys(COD, 30.0))


def test_no_depths_no_percentiles(monkeypatch):
    _occurrences_with(monkeypatch, [None, None])
    summary = _fetch_obis_occurrences("Genus species", cache=False)
    assert summary["depth_percentiles"] is None
    assert summary["depth_range"] is None


def test_the_species_record_carries_the_percentiles():
    info = _merge_species_data(
        worms_data={"scientificname": "Gadus morhua", "AphiaID": 126436},
        obis_data={
            "total_occurrences": 10000,
            "depth_range": (0.0, 9005.0),
            "depth_percentiles": COD,
        },
        fishbase_data=None,
        common_name="Atlantic cod",
    )
    assert info.depth_percentiles == COD
    assert info.depth_range == (0.0, 9005.0)


def test_a_record_built_without_them_has_none():
    info = SpeciesInfo(
        common_name="any", scientific_name="Genus species", aphia_id=1, authority=""
    )
    assert info.depth_percentiles is None
