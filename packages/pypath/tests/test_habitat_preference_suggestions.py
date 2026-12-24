"""Suggested habitat preferences use the depth range a species record has.

``suggest_preferences`` looked for a ``traits`` field with
``depth_range_shallow`` and ``depth_range_deep``. A species record has no
such field (its depths are in ``depth_range``), so every suggestion stayed
at the default 0.5, after one live lookup per group.

No test here uses the network: the lookup is replaced.
"""

import pytest

from pypath.io import biodata
from pypath.io.biodata import SpeciesInfo
from pypath.io.marine_data import HabitatPreferenceBuilder

# shelf sediment, deep-sea bed, and a type the rule says nothing about
HABITATS = ["A3.1", "A5.2", "A6.1"]


def _record(depth_range):
    return SpeciesInfo(
        common_name="any",
        scientific_name="Genus species",
        aphia_id=1,
        authority="",
        depth_range=depth_range,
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


def test_a_shelf_species_prefers_the_shelf_and_avoids_the_deep_sea(lookups):
    lookups.records["Cod"] = _record((5.0, 150.0))
    prefs = HabitatPreferenceBuilder().suggest_preferences(["Cod"], HABITATS)
    assert prefs.tolist() == [[0.5, 0.8, 0.2]]


def test_a_species_found_below_200_m_also_takes_the_deep_sea(lookups):
    lookups.records["Grenadier"] = _record((180.0, 1200.0))
    prefs = HabitatPreferenceBuilder().suggest_preferences(["Grenadier"], HABITATS)
    assert prefs.tolist() == [[0.5, 0.8, 0.7]]


def test_a_species_with_no_depths_keeps_the_default(lookups):
    lookups.records["Mystery"] = _record(None)
    prefs = HabitatPreferenceBuilder().suggest_preferences(["Mystery"], HABITATS)
    assert prefs.tolist() == [[0.5, 0.5, 0.5]]


def test_a_group_that_is_not_found_keeps_the_default_and_the_rest_go_on(lookups):
    lookups.records["Detritus"] = biodata.SpeciesNotFoundError("no such species")
    lookups.records["Cod"] = _record((5.0, 150.0))
    prefs = HabitatPreferenceBuilder().suggest_preferences(
        ["Detritus", "Cod"], HABITATS
    )
    assert prefs.tolist() == [[0.5, 0.5, 0.5], [0.5, 0.8, 0.2]]


def test_only_the_occurrence_depths_are_fetched(lookups):
    """Depths come with the occurrences; the trait tables are not needed."""
    lookups.records["Cod"] = _record((5.0, 150.0))
    HabitatPreferenceBuilder().suggest_preferences(["Cod"], HABITATS)
    assert lookups.calls == [
        ("Cod", {"include_occurrences": True, "include_traits": False})
    ]
