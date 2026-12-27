"""A species lookup says what kept it from an answer.

Three causes were reported as one another. While WoRMS answered 503, a
lookup of "Atlantic cod" raised ``SpeciesNotFoundError("Could not find
species: Atlantic cod")``. Without pyworms installed it raised
``APIConnectionError("Failed to get accepted name for AphiaID 126436")``.
A batch in which every lookup failed raised ``SpeciesNotFoundError``
whatever the reasons were. The reason itself went to a warning, which a
page does not show.

No test here uses the network.
"""

from unittest.mock import MagicMock

import pytest

from pypath.io import biodata
from pypath.io.biodata import (
    APIConnectionError,
    SpeciesInfo,
    SpeciesNotFoundError,
    _fetch_worms_vernacular,
    batch_get_species_info,
    get_species_info,
)

COD = {"AphiaID": 126436, "scientificname": "Gadus morhua", "status": "accepted"}


REASONS = {403: "Forbidden", 429: "Too Many Requests", 503: "Service Unavailable"}


def _reply(status, records=None):
    reply = MagicMock()
    reply.status_code = status
    reply.reason = REASONS.get(status, "Error")
    reply.json.return_value = records
    if status >= 400:
        reply.raise_for_status.side_effect = Exception(f"{status} Error for the url")
    return reply


@pytest.fixture
def worms(monkeypatch):
    """Stand in for the request of the WoRMS name search."""
    requests = MagicMock()
    monkeypatch.setattr(biodata, "requests", requests)
    monkeypatch.setattr(biodata, "HAS_REQUESTS", True)
    return requests


@pytest.fixture
def record(monkeypatch):
    """Stand in for pyworms: the record of an AphiaID."""
    pyworms = MagicMock()
    pyworms.aphiaRecordByAphiaID.return_value = COD
    monkeypatch.setattr(biodata, "pyworms", pyworms)
    monkeypatch.setattr(biodata, "HAS_PYWORMS", True)
    return pyworms


# --- the name search: a refused name, a service that cannot answer -----------------


@pytest.mark.parametrize("status", [400, 404, 414, 422])
def test_a_name_the_service_will_not_search_is_a_species_not_found(worms, status):
    """The service is there and refuses this one name: the next name may do."""
    worms.get.return_value = _reply(status)

    with pytest.raises(SpeciesNotFoundError, match=f"HTTP {status}"):
        _fetch_worms_vernacular("Phytoplankton > 20 um", cache=False)


@pytest.mark.parametrize("status", [403, 408, 429, 500, 503])
def test_a_service_that_cannot_answer_now_is_a_failed_connection(worms, status):
    """About the service or the moment, not about the name."""
    worms.get.return_value = _reply(status)

    with pytest.raises(APIConnectionError, match=str(status)):
        _fetch_worms_vernacular("Atlantic cod", cache=False)


def test_the_status_is_given_without_the_address_asked(worms):
    """The message is shown on a page: "503 Service Unavailable" is enough."""
    worms.get.return_value = _reply(503)

    with pytest.raises(APIConnectionError) as failure:
        _fetch_worms_vernacular("Atlantic cod", cache=False)

    assert str(failure.value) == (
        "Failed to query WoRMS: it answered 503 Service Unavailable"
    )


def test_an_answer_that_is_not_a_list_of_records_is_a_failed_connection(worms):
    """A maintenance page sent with status 200, for one."""
    reply = _reply(200)
    reply.json.side_effect = ValueError("Expecting value: line 1 column 1")
    worms.get.return_value = reply

    with pytest.raises(APIConnectionError, match="could not be read"):
        _fetch_worms_vernacular("Atlantic cod", cache=False)


# --- one lookup --------------------------------------------------------------------


def test_a_service_that_does_not_answer_is_not_a_missing_species(worms):
    worms.get.return_value = _reply(503)

    with pytest.raises(APIConnectionError, match="WoRMS.*503"):
        get_species_info("Atlantic cod", cache=False)


def test_a_missing_library_is_not_a_failed_connection(worms, monkeypatch):
    worms.get.return_value = _reply(200, [COD])
    monkeypatch.setattr(biodata, "HAS_PYWORMS", False)

    with pytest.raises(ImportError, match="pyworms"):
        get_species_info("Atlantic cod", cache=False)


def test_without_requests_the_lookup_names_it(monkeypatch):
    monkeypatch.setattr(biodata, "HAS_REQUESTS", False)

    with pytest.raises(ImportError, match="requests"):
        get_species_info("Atlantic cod", cache=False)


def test_a_record_that_does_not_come_says_why(worms, record):
    worms.get.return_value = _reply(200, [COD])
    record.aphiaRecordByAphiaID.side_effect = RuntimeError("502 Bad Gateway")

    with pytest.raises(APIConnectionError, match="502 Bad Gateway"):
        get_species_info("Atlantic cod", cache=False)


def test_a_species_that_is_not_there_is_not_found(worms):
    worms.get.return_value = _reply(204)

    with pytest.raises(SpeciesNotFoundError, match="Nonexistent species"):
        get_species_info("Nonexistent species", cache=False)


def test_extra_data_that_cannot_be_fetched_leaves_the_record(
    worms, record, monkeypatch
):
    """Occurrences are extra: unless strict, the record comes without them."""
    worms.get.return_value = _reply(200, [COD])
    monkeypatch.setattr(biodata, "HAS_PYOBIS", False)

    with pytest.warns(UserWarning, match="pyobis"):
        info = get_species_info("Atlantic cod", include_traits=False, cache=False)

    assert info.scientific_name == "Gadus morhua"
    assert info.depth_range is None


def test_strict_raises_for_the_extra_data_too(worms, record, monkeypatch):
    worms.get.return_value = _reply(200, [COD])
    monkeypatch.setattr(biodata, "HAS_PYOBIS", False)

    with pytest.raises(ImportError, match="pyobis"):
        get_species_info("Atlantic cod", include_traits=False, strict=True, cache=False)


# --- a batch -----------------------------------------------------------------------

NO_ANSWER = "Failed to query WoRMS: 503 Service Unavailable"


@pytest.fixture
def lookup(monkeypatch):
    """Replace the single lookup under the batch: an outcome for each name."""
    outcomes = {}

    def fake(name, **kwargs):
        outcome = outcomes[name]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(biodata, "get_species_info", fake)
    return outcomes


def _found(name):
    return SpeciesInfo(
        common_name=name, scientific_name="Genus species", aphia_id=1, authority=""
    )


def test_a_batch_that_got_no_answer_is_a_failed_connection(lookup):
    lookup["Atlantic cod"] = APIConnectionError(NO_ANSWER)
    lookup["Herring"] = APIConnectionError(NO_ANSWER)

    with pytest.raises(APIConnectionError) as failure:
        batch_get_species_info(["Atlantic cod", "Herring"])

    assert f"Atlantic cod: {NO_ANSWER}" in str(failure.value)
    assert f"Herring: {NO_ANSWER}" in str(failure.value)


def test_a_batch_without_a_library_names_the_library(lookup):
    lookup["Atlantic cod"] = ImportError("pyworms is required for WoRMS integration.")
    lookup["Herring"] = ImportError("pyworms is required for WoRMS integration.")

    with pytest.raises(ImportError, match="pyworms is required"):
        batch_get_species_info(["Atlantic cod", "Herring"])


def test_a_batch_of_names_that_are_not_species_is_species_not_found(lookup):
    lookup["Xyz"] = SpeciesNotFoundError("No species found for common name: Xyz")

    with pytest.raises(SpeciesNotFoundError, match="Xyz: No species found"):
        batch_get_species_info(["Xyz"])


def test_one_unanswered_name_makes_an_empty_batch_a_failed_connection(lookup):
    """A name that got no answer may be found at the next try."""
    lookup["Xyz"] = SpeciesNotFoundError("No species found for common name: Xyz")
    lookup["Herring"] = APIConnectionError(NO_ANSWER)

    with pytest.raises(APIConnectionError) as failure:
        batch_get_species_info(["Xyz", "Herring"])

    assert "Xyz: No species found" in str(failure.value)
    assert f"Herring: {NO_ANSWER}" in str(failure.value)


def test_a_partly_answered_batch_warns_with_each_reason(lookup):
    lookup["Atlantic cod"] = _found("Atlantic cod")
    lookup["Herring"] = APIConnectionError(NO_ANSWER)

    with pytest.warns(UserWarning, match=f"Herring: {NO_ANSWER}"):
        table = batch_get_species_info(["Atlantic cod", "Herring"])

    assert list(table["common_name"]) == ["Atlantic cod"]
