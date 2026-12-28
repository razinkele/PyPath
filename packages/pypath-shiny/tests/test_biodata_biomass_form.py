"""The biomass form of "model from species data" takes any species name.

The form's field ids were made from the common names. A name with an
apostrophe, a bracket, a dot or a slash gave an id Shiny refuses, so the
whole form failed to render; Create Model then found no field, gave every
species a biomass of 1.0 and said so only in the debug log.
"""

import ast
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pypath.io.biodata import biodata_to_rpath
from shiny import ui

import pypath_shiny.pages as pages_pkg
from pypath_shiny.services.biodata_biomass import (
    biomass_fields,
    biomass_input_id,
    collect_biomass,
    missing_biomass_note,
    species_label,
)

DATA_IMPORT_PAGE = Path(pages_pkg.__file__).parent / "data_import.py"

AWKWARD = ["St. Peter's fish", "Cod (juvenile)", "Sand-eel / lance", "Atlantic cod"]


def _species(common=AWKWARD, scientific=None):
    scientific = scientific or [f"Genus species{i}" for i in range(len(common))]
    return pd.DataFrame({"common_name": common, "scientific_name": scientific})


def _reader(values):
    """What the page passes: the value of a field, or an error when it is absent."""

    def read(input_id):
        return values[input_id]

    return read


# --- the form ----------------------------------------------------------------


def test_every_field_has_an_id_shiny_accepts():
    for input_id, label in biomass_fields(_species()):
        ui.input_numeric(input_id, label, value=1.0)  # raised for three of four


def test_the_fields_keep_the_names_as_labels_in_table_order():
    assert [label for _id, label in biomass_fields(_species())] == AWKWARD


def test_two_species_with_one_common_name_get_two_fields():
    ids = [i for i, _label in biomass_fields(_species(["Goby", "Goby"]))]
    assert len(set(ids)) == 2


def test_the_id_is_by_position_in_the_table():
    df = _species(["a", "b", "c"]).iloc[[2, 0, 1]]  # any index labels
    assert [i for i, _ in biomass_fields(df)] == [biomass_input_id(n) for n in range(3)]


@pytest.mark.parametrize("no_name", [None, np.nan, "", "  "])
def test_a_species_with_no_common_name_is_labelled_by_its_scientific_one(no_name):
    row = pd.Series({"common_name": no_name, "scientific_name": "Gadus morhua"})
    assert species_label(row, 0) == "Gadus morhua"


def test_a_species_with_no_name_at_all_still_gets_a_label():
    row = pd.Series({"common_name": None, "scientific_name": None})
    assert species_label(row, 4) == "Species 5"


# --- reading it ----------------------------------------------------------------


def test_what_was_entered_is_keyed_by_the_name_the_model_gives_the_group():
    df = _species(["St. Peter's fish", "Atlantic cod"], ["Zeus faber", "Gadus morhua"])
    values = {biomass_input_id(0): 0.4, biomass_input_id(1): 2.5}
    estimates, missing = collect_biomass(df, _reader(values))
    assert estimates == {"Zeus faber": 0.4, "Gadus morhua": 2.5}
    assert missing == []


@pytest.mark.parametrize("nothing", [None, 0, -1.0, float("nan")])
def test_a_field_with_no_positive_number_gives_no_estimate_and_is_named(nothing):
    df = _species(["St. Peter's fish", "Atlantic cod"], ["Zeus faber", "Gadus morhua"])
    values = {biomass_input_id(0): nothing, biomass_input_id(1): 2.5}
    estimates, missing = collect_biomass(df, _reader(values))
    assert estimates == {"Gadus morhua": 2.5}
    assert missing == ["St. Peter's fish"]


def test_a_field_that_cannot_be_read_is_named_not_given_a_made_up_biomass():
    df = _species(["St. Peter's fish", "Atlantic cod"], ["Zeus faber", "Gadus morhua"])
    estimates, missing = collect_biomass(df, _reader({}))  # no field exists
    assert estimates == {}
    assert missing == ["St. Peter's fish", "Atlantic cod"]


def test_the_note_names_the_species_and_says_what_happens_to_them():
    note = missing_biomass_note(["St. Peter's fish", "Atlantic cod"])
    assert "No biomass entered for St. Peter's fish, Atlantic cod" in note
    assert "occurrence" in note and "blank" in note
    assert "Ecopath Model" in note


def test_a_long_list_is_cut_with_a_count():
    note = missing_biomass_note([f"Species {i}" for i in range(1, 10)])
    assert "Species 1, Species 2, Species 3, Species 4, Species 5 and 4 more" in note
    assert "Species 6" not in note


def test_no_note_when_every_species_has_a_biomass():
    assert missing_biomass_note([]) == ""


def test_the_model_gets_the_entered_biomass_for_awkward_names():
    df = _species()
    df["trophic_level"] = [3.2, 4.0, 3.1, 4.1]
    df["k"] = [0.3, 0.2, 0.6, 0.2]
    values = {biomass_input_id(n): 0.5 + n for n in range(len(df))}
    estimates, missing = collect_biomass(df, _reader(values))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = biodata_to_rpath(df, biomass_estimates=estimates, area_km2=1000.0)
    assert missing == []
    assert params.model["Biomass"].iloc[:4].tolist() == [0.5, 1.5, 2.5, 3.5]


# --- the page ----------------------------------------------------------------


def _function(name: str) -> ast.FunctionDef:
    tree = ast.parse(DATA_IMPORT_PAGE.read_text(encoding="utf-8"))
    found = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    assert len(found) == 1, name
    return found[0]


def test_the_page_draws_the_form_from_the_fields():
    source = ast.unparse(_function("biodata_biomass_section"))
    assert "for input_id, label in biomass_fields(df)" in source
    assert "common_name" not in source


def test_the_page_reads_the_form_with_the_same_ids_and_reports_what_is_missing():
    source = ast.unparse(_function("_create_biodata_model"))
    assert "collect_biomass(df, lambda input_id: input[input_id]())" in source
    assert "missing_biomass_note(missing)" in source
    assert "= 1.0" not in source


def test_no_field_id_is_made_from_a_name_any_more():
    assert 'f"biomass_{' not in DATA_IMPORT_PAGE.read_text(encoding="utf-8")
