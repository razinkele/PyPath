"""A species lookup gives up on a service that does not answer.

The lookup's ``timeout`` reached neither library it calls. pyworms waits
300 s for an answer and, after an error, 5 s before each of ten more tries
(pyworms 0.4.0, ``do_get``); pyobis sets no timeout at all on the request
that opens a search (pyobis 1.6.2, ``OccResponse.__init__``). A service
that answers with errors kept the caller for 50 s a record; one that
accepts the connection and then says nothing, for most of an hour or for
good. In the app such a call holds one of the four threads its downloads
and lookups share.
"""

import threading
import time
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from pypath.io import biodata
from pypath.io.biodata import (
    OBIS_REQUESTS_PER_SEARCH,
    APIConnectionError,
    _fetch_obis_occurrences,
    _fetch_worms_accepted,
    _within,
)

SOON = 5.0  # generous: the waits below are 0.3 s at most
SILENCE = 12.0  # how long the service says nothing, unless the test ends first


@pytest.fixture
def silent():
    """A call that does not return before the test has ended."""
    release = threading.Event()

    def call(*args, **kwargs):
        release.wait(SILENCE)
        return None

    yield call
    release.set()


# --- the helper --------------------------------------------------------------------


def test_an_answer_in_time_is_returned():
    assert _within(5, "a service", lambda a, b=0: a + b, 2, b=3) == 5


def test_an_error_of_the_call_is_the_caller_s():
    def call():
        raise KeyError("status")

    with pytest.raises(KeyError, match="status"):
        _within(5, "a service", call)


def test_no_answer_in_time_is_a_connection_error(silent):
    started = time.monotonic()
    with pytest.raises(APIConnectionError, match="a service: no result within 0.2 s"):
        _within(0.2, "a service", silent)
    assert time.monotonic() - started < SOON


def test_a_call_given_up_cannot_keep_the_program_from_ending(silent):
    """Its thread is a daemon: the interpreter does not wait for it."""
    with pytest.raises(APIConnectionError):
        _within(0.1, "a service", silent)
    left = [t for t in threading.enumerate() if t.name == "a service request"]
    assert left and all(t.daemon for t in left)


# --- WoRMS -------------------------------------------------------------------------


def test_a_worms_record_that_does_not_come_is_given_up(silent):
    library = MagicMock()
    library.aphiaRecordByAphiaID.side_effect = silent
    with (
        patch.object(biodata, "HAS_PYWORMS", True),
        patch.object(biodata, "pyworms", library),
    ):
        started = time.monotonic()
        with pytest.raises(APIConnectionError, match="WoRMS: no result within 0.2 s"):
            _fetch_worms_accepted(126436, cache=False, timeout=0.2)
    assert time.monotonic() - started < SOON


def test_a_worms_record_that_comes_is_returned_as_before():
    library = MagicMock()
    library.aphiaRecordByAphiaID.return_value = {
        "AphiaID": 126436,
        "status": "accepted",
        "scientificname": "Gadus morhua",
    }
    with (
        patch.object(biodata, "HAS_PYWORMS", True),
        patch.object(biodata, "pyworms", library),
    ):
        record = _fetch_worms_accepted(126436, cache=False, timeout=30)
    assert record["scientificname"] == "Gadus morhua"
    library.aphiaRecordByAphiaID.assert_called_once_with(126436)


# --- OBIS --------------------------------------------------------------------------


def test_an_obis_search_that_cannot_be_opened_is_given_up(silent):
    """pyobis asks for the number of records when the search is made."""
    library = MagicMock()
    library.search.side_effect = silent
    with (
        patch.object(biodata, "HAS_PYOBIS", True),
        patch.object(biodata, "occurrences", library),
    ):
        started = time.monotonic()
        with pytest.raises(APIConnectionError, match="OBIS: no result within"):
            _fetch_obis_occurrences("Gadus morhua", cache=False, timeout=0.1)
    assert time.monotonic() - started < SOON


def test_obis_records_that_do_not_come_are_given_up(silent):
    library = MagicMock()
    library.search.return_value.execute.side_effect = silent
    with (
        patch.object(biodata, "HAS_PYOBIS", True),
        patch.object(biodata, "occurrences", library),
    ):
        started = time.monotonic()
        with pytest.raises(APIConnectionError, match="OBIS: no result within"):
            _fetch_obis_occurrences("Gadus morhua", cache=False, timeout=0.1)
    assert time.monotonic() - started < SOON


def test_the_obis_search_gets_the_time_of_each_request_it_makes(silent):
    """A search is up to three requests; ``timeout`` is for one."""
    library = MagicMock()
    library.search.side_effect = silent
    with (
        patch.object(biodata, "HAS_PYOBIS", True),
        patch.object(biodata, "occurrences", library),
    ):
        with pytest.raises(APIConnectionError) as given_up:
            _fetch_obis_occurrences("Gadus morhua", cache=False, timeout=0.1)
    assert OBIS_REQUESTS_PER_SEARCH == 3
    assert "no result within 0.3 s" in str(given_up.value)


def test_obis_records_that_come_are_summarised_as_before():
    library = MagicMock()
    library.search.return_value.execute.return_value = pd.DataFrame(
        {
            "depth": [10.0, 30.0, 50.0],
            "decimalLongitude": [20.0, 20.5, 21.0],
            "decimalLatitude": [55.0, 55.5, 56.0],
        }
    )
    with (
        patch.object(biodata, "HAS_PYOBIS", True),
        patch.object(biodata, "occurrences", library),
    ):
        summary = _fetch_obis_occurrences("Gadus morhua", cache=False, timeout=30)
    assert summary["total_occurrences"] == 3
    assert summary["depth_range"] == (10.0, 50.0)
    library.search.assert_called_once_with(scientificname="Gadus morhua", size=10000)
