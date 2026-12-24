"""A diet file with blank cells can be uploaded on the Ecopath page.

A blank diet cell means "not eaten": the solver reads it as 0, the library
writes one for every cell that was never set (a producer's whole column), and
Rpath's own files have NA there. The upload check counted such cells as
"non-numeric" and refused the file, so a model the library had just written
could not be loaded into the app.
"""

import warnings

import numpy as np
import pandas as pd
from pypath.core.ecopath import rpath
from pypath.core.params import (
    create_rpath_params,
    read_rpath_params,
    write_rpath_params,
)

from pypath_shiny.pages.import_validation import (
    get_import_error_suggestion,
    validate_csv_file_pair,
    validate_diet_csv_structure,
)


def _diet(fish):
    return pd.DataFrame(
        {
            "Group": ["Fish", "Plankton", "Detritus"],
            "Fish": fish,
            "Plankton": [np.nan, np.nan, np.nan],
        }
    )


def test_blank_cells_are_not_an_error():
    ok, errors = validate_diet_csv_structure(_diet([np.nan, 0.7, 0.3]))
    assert ok, errors


def test_cells_of_spaces_are_blank_too():
    ok, errors = validate_diet_csv_structure(_diet(["", 0.7, "  "]))
    assert ok, errors


def test_text_is_still_refused_and_only_the_text_is_counted():
    ok, errors = validate_diet_csv_structure(_diet(["high", np.nan, 0.3]))
    assert not ok
    (error,) = errors
    assert "Diet column 'Fish' has 1 non-numeric value" in error
    assert "Plankton" not in error


def test_the_hint_says_a_blank_is_fine():
    hint = get_import_error_suggestion(
        "Diet column 'Fish' has 1 non-numeric value.\n\nAll diet fractions..."
    )
    assert "use 0 where a prey is not eaten" not in hint
    assert "blank" in hint


def _library_model():
    """Three groups; the producer's diet column is never set."""
    params = create_rpath_params(["Phyto", "Zoo", "Det"], [1, 0, 2])
    params.model.loc[0, ["Biomass", "PB", "EE"]] = [10.0, 100.0, 0.8]
    params.model.loc[1, ["Biomass", "PB", "QB", "EE"]] = [2.0, 20.0, 100.0, 0.5]
    params.model.loc[2, "Biomass"] = 50.0
    params.model["BioAcc"] = 0.0
    params.model["Unassim"] = [0.0, 0.2, 0.0]
    params.model["Det"] = 1.0
    params.diet["Zoo"] = [1.0, 0.0, 0.0, 0.0]  # Phyto, Zoo, Det, Import
    return params


def test_what_the_library_writes_can_be_uploaded_and_balanced(tmp_path):
    params = _library_model()
    assert params.diet["Phyto"].isna().all()
    write_rpath_params(params, "small", tmp_path)
    model_file, diet_file = tmp_path / "small_model.csv", tmp_path / "small_diet.csv"

    # the two steps of the page's upload: the check, then the reader
    ok, errors = validate_csv_file_pair(pd.read_csv(model_file), pd.read_csv(diet_file))
    assert ok, errors
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        balanced = rpath(read_rpath_params(model_file, diet_file))
    assert np.isfinite(np.asarray(balanced.EE, dtype=float)[:2]).all()
