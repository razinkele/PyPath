"""Reader for the CSV bundle the EwE export writes (``.ewecsv.zip``).

The bundle is a zip archive with one CSV file per EwE table and a
``manifest.json`` (see :mod:`pypath.io._csv_bundle_writer`). The functions
here are what ``list_ewemdb_tables`` and ``read_ewemdb_table`` call for such
a file, so everything that reads an EwE database reads a bundle too.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import List, Union

import pandas as pd

from pypath.io._table_csv import read_table_csv

PathLike = Union[str, Path]

# The table every EwE model has; a zip archive without it is not a bundle
_MARKER_TABLE = "EcopathGroup"

# The largest table read, uncompressed. A table of a real model is a few
# megabytes; an archive is free to claim any size for what it holds.
MAX_TABLE_BYTES = 512 * 1024 * 1024


class CsvBundleError(Exception):
    """A CSV bundle could not be read."""


def _member(table: str) -> str:
    return f"{table}.csv"


def is_csv_bundle(path: PathLike) -> bool:
    """True for a zip archive that holds EwE tables as CSV files."""
    try:
        if not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path) as archive:
            return _member(_MARKER_TABLE) in archive.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def list_bundle_tables(path: PathLike) -> List[str]:
    """The tables of a bundle, in the order they were written."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except (OSError, zipfile.BadZipFile) as exc:
        raise CsvBundleError(f"Could not open the bundle {path}: {exc}") from exc
    # Tables sit at the top of the archive, one CSV file each
    return [name[:-4] for name in names if name.endswith(".csv") and "/" not in name]


def read_bundle_table(path: PathLike, table: str) -> pd.DataFrame:
    """One table of a bundle, as ``read_ewemdb_table`` returns a database's."""
    try:
        with zipfile.ZipFile(path) as archive:
            try:
                info = archive.getinfo(_member(table))
            except KeyError:
                raise CsvBundleError(
                    f"The bundle {Path(path).name} has no table '{table}'"
                ) from None
            if info.file_size > MAX_TABLE_BYTES:
                raise CsvBundleError(
                    f"Table '{table}' of the bundle {Path(path).name} is "
                    f"{info.file_size} bytes; the limit is {MAX_TABLE_BYTES}"
                )
            raw = archive.read(info)
    except (OSError, zipfile.BadZipFile) as exc:
        raise CsvBundleError(f"Could not read the bundle {path}: {exc}") from exc
    if not raw.strip():
        return pd.DataFrame()
    try:
        return read_table_csv(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise CsvBundleError(
            f"Table '{table}' of the bundle {Path(path).name} is not a CSV table: {exc}"
        ) from exc
