"""A database table read from CSV text.

Three readers take a table from CSV text: the one of an Access database
(what ``mdb-export`` prints), the one of its SQLite copy and the one of a CSV
bundle. They share the rule here, so a model reads the same from each.

The rule is about names. pandas reads "NA", "None", "null" and their like as
missing values. That is right for a number and wrong for a name: a group
called "NA" lost its name, and with it its place in every diet. In a column
of names, a cell that pandas read as missing gets the text that was written
in it, and only a cell with nothing in it stays missing. Every other cell of
the table is what pandas read: a name that is a number is still a number.
"""

from __future__ import annotations

import io
from typing import IO, Union

import pandas as pd

from pypath.io._ewe_schema import EWE_TABLES

# Headings of name columns that PyPath's schema of an EwE database does not
# list. Three of EwE's own tables have the first three. The others are
# spellings the model reader takes: for the two columns of a diet table, for
# the name of a group in its own table, and "Fleet", under which a table of
# fleets may name each fleet and a table of catches its fleet.
OTHER_NAME_HEADINGS = (
    "AreaName",
    "DatName",
    "DatasetName",
    "PreyName",
    "PredName",
    "group_name",
    "Fleet",
)

# Every heading of a name column, in lower case: the text columns of the
# schema whose heading ends in "name" (GroupName, FleetName, MPAname, Name),
# and the others above.
_NAME_HEADINGS = frozenset(
    heading.lower()
    for heading in (
        *(
            column
            for columns in EWE_TABLES.values()
            for column, kind in columns.items()
            if kind in ("TEXT", "MEMO") and column.lower().endswith("name")
        ),
        *OTHER_NAME_HEADINGS,
    )
)


def is_name_column(column: str) -> bool:
    """Whether a column with this heading holds names.

    The headings are a closed list, the same for every table and whatever
    their case: the name columns of PyPath's schema of an EwE database, and
    ``OTHER_NAME_HEADINGS``.
    """
    # TODO(maintainer): which headings are names is a choice, and yours to
    # make. A rule by the heading is not right everywhere: tables may meet by
    # name, and a heading is then right or wrong together with the heading
    # it meets. What each side of the choice costs:
    #
    # - Where two tables name the same thing, one under a listed heading and
    #   one under an unlisted, a name like "NA" is kept in the first and
    #   lost in the second. Before, it was lost in both, and some joins
    #   found it by that accident. Every heading under which the reader
    #   takes the name of a fleet is therefore listed. "Group" is not: a
    #   yearly fishing rate written in rows (EcosimFRate) that names a group
    #   called "NA" under "Group" no longer reaches it, nor does a dispersal
    #   rate with pandas 2. Adding "Group" to OTHER_NAME_HEADINGS mends both.
    # - Every listed heading is also a name that a group may have. In a
    #   table with a column of numbers for each group (a diet, a forcing
    #   series), a missing number written as "NA" under such a heading
    #   becomes the text "NA", and the model is then not read (TypeError).
    #   That holds today for a group called "Name" or "Fleet", and would
    #   for one called "Group", "Prey" or "Predator" if those were listed.
    #   It is why the list is closed: "Shrimp Suriname" ends in "name" too.
    #
    # Unlisted, and as it was before: a group called "NA" that a catch or a
    # diet names under Group, Prey or Predator is lost there.
    return column.lower() in _NAME_HEADINGS


def read_table_csv(source: Union[str, bytes, IO]) -> pd.DataFrame:
    """The table that CSV text holds.

    Parameters
    ----------
    source : str, bytes or an open buffer
        The table as CSV, with its column headings in the first line. A
        buffer is read from its start whatever its position, and a second
        time when a name may have been lost, so it must be one that can be
        rewound.

    Returns
    -------
    pd.DataFrame
        As ``pandas.read_csv`` gives it, except that in a column of names
        (:func:`is_name_column`) a cell pandas took for a missing value
        ("NA", "None", "null") holds the text that was written. A cell with
        nothing in it is missing, there as anywhere, and a cell pandas read
        as a value keeps that value.
    """
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    elif isinstance(source, str):
        source = io.StringIO(source)

    source.seek(0)
    frame = pd.read_csv(source)
    may_be_lost = [
        position
        for position, column in enumerate(frame.columns)
        if is_name_column(str(column)) and frame.iloc[:, position].isna().any()
    ]
    if not may_be_lost:
        return frame

    # Read once more with every cell as the text it is: the same rows and
    # columns as the first reading, and nothing but an empty cell missing.
    source.seek(0)
    written = pd.read_csv(source, dtype=object, keep_default_na=False, na_values=[""])
    for position in may_be_lost:
        read = frame.iloc[:, position]
        text = written.iloc[:, position]
        text.index = read.index
        lost = read.isna() & text.notna()
        if lost.any():
            # as objects first: a column of numbers cannot take a text
            names = read.astype(object).where(~lost, text)
            frame.isetitem(position, names.infer_objects())
    return frame
