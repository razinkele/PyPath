"""An OBIS lookup: the request and the summary of what it returned.

The whole lookup sat in one ``try`` that turned every exception into an
``APIConnectionError``, so an error of the summary's own (a coordinate that
came as text beside one that came as a number) reached the caller, and the
app's visitor, as a connection that had failed. The coordinates were also
the one part of the summary read as they came: a missing one in a table
made the extent "not a number".
"""

import math
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from pypath.io.biodata import APIConnectionError, _fetch_obis_occurrences


def _lookup(answer=None, error=None):
    query = Mock()
    if error is not None:
        query.execute.side_effect = error
    else:
        query.execute.return_value = answer
    with (
        patch("pypath.io.biodata.HAS_PYOBIS", True),
        patch("pypath.io.biodata.occurrences") as occurrences,
    ):
        occurrences.search.return_value = query
        return _fetch_obis_occurrences("Gadus morhua", cache=False)


def test_a_request_that_fails_is_a_failed_connection():
    with pytest.raises(APIConnectionError, match="Failed to query OBIS for Gadus"):
        _lookup(error=RuntimeError("502 Bad Gateway"))


def test_an_error_in_the_summary_is_not_a_failed_connection():
    """Records that are no records: the request worked, the summary cannot
    read its answer, and the error is the summary's own."""
    with pytest.raises(AttributeError):
        _lookup({"data": ["not a record"]})


def test_coordinates_that_come_as_text_are_read():
    summary = _lookup(
        {
            "data": [
                {"decimalLongitude": "12.5", "decimalLatitude": "55.0"},
                {"decimalLongitude": 13.0, "decimalLatitude": 54.5},
            ]
        }
    )

    assert summary["total_occurrences"] == 2
    assert summary["geographic_extent"] == {
        "min_lon": 12.5,
        "max_lon": 13.0,
        "min_lat": 54.5,
        "max_lat": 55.0,
    }


def test_a_missing_coordinate_in_a_table_is_left_out_of_the_extent():
    """pyobis returns a table, in which a missing value is "not a number"."""
    table = pd.DataFrame(
        {
            "decimalLongitude": [float("nan"), 20.0, 21.0],
            "decimalLatitude": [55.0, float("nan"), 56.0],
            "depth": [10.0, 20.0, float("nan")],
            "year": [2001, 2002, 2003],
        }
    )

    summary = _lookup(table)

    extent = summary["geographic_extent"]
    assert not any(math.isnan(v) for v in extent.values())
    assert extent == {
        "min_lon": 20.0,
        "max_lon": 21.0,
        "min_lat": 55.0,
        "max_lat": 56.0,
    }
    assert summary["depth_range"] == (10.0, 20.0)


def test_coordinates_that_are_no_numbers_leave_no_extent():
    summary = _lookup({"data": [{"decimalLongitude": "east", "decimalLatitude": "?"}]})

    assert summary["total_occurrences"] == 1
    assert summary["geographic_extent"] is None
