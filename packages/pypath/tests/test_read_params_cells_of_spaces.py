"""A cell that holds only spaces is read as a blank cell.

In a spreadsheet such a cell looks empty, and a CSV exported from one keeps
the spaces. ``read_rpath_params`` kept them as text, which turned the whole
column into text, and the solver then failed with "could not convert
string to float: '  '".
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from pypath.core.ecopath import rpath
from pypath.core.params import (
    create_rpath_params,
    read_rpath_params,
    write_rpath_params,
)


def _write_model(folder: Path):
    params = create_rpath_params(["Phyto", "Zoo", "Det"], [1, 0, 2])
    params.model.loc[0, ["Biomass", "PB", "EE"]] = [10.0, 100.0, 0.8]
    params.model.loc[1, ["Biomass", "PB", "QB", "EE"]] = [2.0, 20.0, 100.0, 0.5]
    params.model.loc[2, "Biomass"] = 50.0
    params.model["BioAcc"] = 0.0
    params.model["Unassim"] = [0.0, 0.2, 0.0]
    params.model["Det"] = 1.0
    params.diet["Zoo"] = [1.0, 0.0, 0.0, 0.0]  # Phyto, Zoo, Det, Import
    folder.mkdir()
    write_rpath_params(params, "m", folder)
    return folder / "m_model.csv", folder / "m_diet.csv"


def _spaces_into_first_blank_cell(file: Path, spaces: str = "  ") -> str:
    """Put spaces into the first empty cell of the first data row."""
    lines = file.read_text().splitlines()
    header, row = lines[0].split(","), lines[1].split(",")
    blank = next(i for i, cell in enumerate(row) if cell == "")
    row[blank] = spaces
    lines[1] = ",".join(row)
    file.write_text("\n".join(lines) + "\n")
    return header[blank]


def _balanced(model_file, diet_file):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(read_rpath_params(model_file, diet_file))


@pytest.fixture
def reference(tmp_path):
    files = _write_model(tmp_path / "reference")
    return np.asarray(_balanced(*files).EE, dtype=float)


@pytest.mark.parametrize("spaces", [" ", "  ", "\t"])
def test_spaces_in_a_diet_cell_are_a_blank_cell(tmp_path, reference, spaces):
    model_file, diet_file = _write_model(tmp_path / "spaced")
    column = _spaces_into_first_blank_cell(diet_file, spaces)
    params = read_rpath_params(model_file, diet_file)
    assert params.diet[column].dtype.kind == "f"  # numbers, not text
    assert np.isnan(params.diet[column].iloc[0])
    np.testing.assert_array_equal(
        np.asarray(_balanced(model_file, diet_file).EE, dtype=float), reference
    )


def test_spaces_in_a_model_cell_are_a_blank_cell(tmp_path, reference):
    model_file, diet_file = _write_model(tmp_path / "spaced")
    column = _spaces_into_first_blank_cell(model_file)
    params = read_rpath_params(model_file, diet_file)
    assert params.model[column].dtype.kind == "f"
    assert np.isnan(params.model[column].iloc[0])
    np.testing.assert_array_equal(
        np.asarray(_balanced(model_file, diet_file).EE, dtype=float), reference
    )


def test_a_group_name_keeps_the_spaces_inside_it(tmp_path):
    folder = tmp_path / "names"
    params = create_rpath_params(["Small fish", "Det"], [0, 2])
    folder.mkdir()
    write_rpath_params(params, "m", folder)
    read = read_rpath_params(folder / "m_model.csv", folder / "m_diet.csv")
    assert read.model["Group"].tolist() == ["Small fish", "Det"]
    assert "Small fish" in read.diet.columns


def test_text_in_a_number_column_is_still_text(tmp_path):
    """Only blank-looking cells change: a typing error stays visible."""
    model_file, diet_file = _write_model(tmp_path / "typo")
    column = _spaces_into_first_blank_cell(diet_file, "abc")
    params = read_rpath_params(model_file, diet_file)
    assert params.diet[column].iloc[0] == "abc"
