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

Which columns hold names is told by their headings, and a heading may also be
the name of a group or a fleet over a column of numbers. The reader of a table
that has such columns takes them with :func:`number_columns`, and has them as
pandas read them.
"""

from __future__ import annotations

import csv
import functools
import io
from typing import IO, Iterable, Union

import numpy as np
import pandas as pd

from pypath.io._ewe_schema import EWE_TABLES

# Headings of name columns that PyPath's schema of an EwE database does not
# list. Three of EwE's own tables have the first three. The others are
# spellings the model reader takes: for the two columns of a diet table, for
# the name of a group in its own table, "Fleet", under which a table of
# fleets may name each fleet and a table of catches its fleet, and "Group",
# under which a table made by hand names a group where EwE gives its number
# (a catch, a yearly rate or catch, a forcing series, a place on the map).
OTHER_NAME_HEADINGS = (
    "AreaName",
    "DatName",
    "DatasetName",
    "PreyName",
    "PredName",
    "group_name",
    "Fleet",
    "Group",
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
    #   found it by that accident: a yearly fishing rate or catch written in
    #   rows, and a dispersal rate with pandas 2. So the headings under which
    #   a fleet is named in its own table and in a catch are listed, and
    #   "Group", under which the reader takes a group's name in a catch, a
    #   yearly table, a forcing series and the tables of a map.
    # - Every listed heading is also a name that a group or a fleet may
    #   have, and a table may have a column of numbers for each of them,
    #   headed by its name: a diet by columns, a forcing series, a monthly
    #   fishing table, a yearly rate or catch. A number left out of such a
    #   column and written "NA" is put back as the text "NA". The model
    #   reader takes those columns with number_columns() and has the
    #   numbers as before; a table read by itself (read_ewemdb_table) has
    #   the text, and so would a reader that took such a column without
    #   it. That is the cost of each heading added, and why the list is
    #   closed: "Shrimp Suriname" ends in "name" too.
    # - Two tables are misread for a group or a fleet called what a column
    #   is headed, with this rule as before it: a group called "Group" has
    #   no column of its own in a table of diets, whose rows are named
    #   under that heading, and a monthly fishing table by columns with a
    #   fleet called "Fleet" is taken for one that names a fleet in rows.
    #
    # Unlisted, and as it was before: a group called "NA" is lost where a
    # diet names it under Prey or Predator and a habitat table under
    # Species, and a fleet so called where an effort table names it under
    # Gear.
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


@functools.lru_cache(maxsize=4096)
def _reads_as_missing(text: str) -> bool:
    """Whether pandas reads a cell that holds this text as a missing value.

    pandas is asked, with a table of that one cell, so that no list of its
    spellings is kept here. The cell is read as text: no number is read.
    """
    cell = io.StringIO()
    csv.writer(cell, quoting=csv.QUOTE_ALL).writerow([text])
    cell.seek(0)
    read = pd.read_csv(cell, header=None, dtype=object, skip_blank_lines=False)
    return read.shape == (1, 1) and bool(read.isna().iat[0, 0])


def number_column(column: pd.Series) -> pd.Series:
    """A column of numbers as pandas read it, whatever it is headed.

    A heading that :func:`is_name_column` takes for one of names may be the
    name of a group or a fleet over a column of numbers, and a number left
    out of it, written "NA", was then put back as that text
    (:func:`read_table_csv`). Here it is a missing number again.

    Parameters
    ----------
    column : pd.Series
        A column of a table that :func:`read_table_csv` gave, named by its
        heading.

    Returns
    -------
    pd.Series
        The column as ``pandas.read_csv`` reads it where no name is kept: a
        text that pandas reads as a missing value is missing, and every
        other cell is the one given, a number not read again and a text that
        is no number still that text. The column itself, and no copy, when
        its heading is not one of names or no such text is in it.
    """
    if not is_name_column(str(column.name)) or pd.api.types.is_numeric_dtype(column):
        return column
    put_back = column.map(
        lambda cell: isinstance(cell, str) and _reads_as_missing(cell)
    ).astype(bool)
    if not put_back.any():
        return column
    return column.astype(object).mask(put_back, np.nan).infer_objects()


def number_columns(table: pd.DataFrame, headings: Iterable) -> pd.DataFrame:
    """A table whose columns under these headings are read as numbers.

    For the reader of a table that has a column of numbers for each group,
    fleet or series, headed by its name: the reader knows which columns
    those are, and the rule of the headings does not.

    Parameters
    ----------
    table : pd.DataFrame
        A table that :func:`read_table_csv` gave. It is not changed.
    headings : iterable
        The headings of its columns of numbers. Never the heading of a
        column that the reader takes for names: a name put back there would
        be lost.

    Returns
    -------
    pd.DataFrame
        The table itself when :func:`number_column` changes none of those
        columns, as for every table without a column of numbers headed like
        one of names. A copy with those columns changed otherwise.
    """
    wanted = set(headings)
    changed = {}
    for position, heading in enumerate(table.columns):
        if heading in wanted:
            column = table.iloc[:, position]
            numbers = number_column(column)
            if numbers is not column:
                changed[position] = numbers
    if not changed:
        return table
    table = table.copy()
    for position, numbers in changed.items():
        table.isetitem(position, numbers)
    return table
