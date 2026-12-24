"""The app's pre-balance checks agree with what Ecopath balances.

Two disagreements:

- a mixotroph (a group type between 0 and 1: the share of its production that
  is primary) was an "invalid group type", so a model with one could not be
  balanced in the app, though the library balances it and an EcoBase import
  produces such types;
- the validation panel wanted every diet column to sum to 1, so it warned
  about every primary producer, whose diet is empty: a real diet problem hid
  among permanent false ones.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from pypath.core.ecopath import rpath
from pypath.core.params import create_rpath_params

from pypath_shiny.config import VALIDATION
from pypath_shiny.pages.ecopath import collect_ecopath_validation_issues
from pypath_shiny.pages.validation import (
    validate_group_types,
    validate_model_parameters,
    validate_pb,
)
from pypath_shiny.services.validation import ValidationSeverity

GROUPS = ["Phyto", "Mixo", "Fish", "Detritus", "Fleet"]


def _model(mixo_type=0.5, mixo_pb=10.0):
    """Five groups; "Mixo" eats Phyto and Detritus and is half a producer."""
    types = [1.0, mixo_type, 0.0, 2.0, 3.0]
    params = create_rpath_params(groups=GROUPS, types=types)
    m = params.model
    m.loc[m["Group"] == "Detritus", "Biomass"] = 100.0
    m.loc[m["Group"] == "Phyto", ["Biomass", "PB", "EE"]] = [10.0, 50.0, 0.8]
    m.loc[m["Group"] == "Mixo", ["Biomass", "PB", "QB", "EE"]] = [
        5.0,
        mixo_pb,
        30.0,
        0.9,
    ]
    m.loc[m["Group"] == "Fish", ["Biomass", "PB", "QB", "EE"]] = [2.0, 1.0, 5.0, 0.5]
    m["BioAcc"] = 0.0
    m["Unassim"] = 0.2
    m.loc[m["Group"].isin(["Detritus", "Phyto"]), "Unassim"] = 0.0
    m.loc[m["Group"] == "Fleet", ["BioAcc", "Unassim"]] = np.nan
    m["Detritus"] = 1.0
    m.loc[m["Group"] == "Detritus", "Detritus"] = 0.0
    m.loc[m["Group"] == "Fleet", "Detritus"] = np.nan
    prey = list(params.diet["Group"])
    params.diet["Mixo"] = [{"Detritus": 0.2, "Phyto": 0.8}.get(g, 0.0) for g in prey]
    params.diet["Fish"] = [{"Mixo": 1.0}.get(g, 0.0) for g in prey]
    m.loc[m["Group"] == "Fish", "Fleet"] = 0.3
    return params


# --- group types --------------------------------------------------------------


@pytest.mark.parametrize("share", [0.01, 0.3, 0.5, 0.99])
def test_a_share_between_0_and_1_is_a_group_type(share):
    ok, error = validate_group_types([1, share, 0, 2, 3])
    assert ok and error is None


@pytest.mark.parametrize("bad", [1.5, 2.5, -0.2, 4, float("nan")])
def test_other_numbers_are_still_refused(bad):
    ok, error = validate_group_types([0, bad])
    assert not ok and error


def test_the_refusal_names_the_mixotroph_code_too():
    _, error = validate_group_types([7])
    assert "between 0 and 1 = Mixotroph" in error


def test_the_whole_number_codes_are_unchanged():
    assert VALIDATION.valid_group_types == frozenset({0, 1, 2, 3})


# --- the gate before balancing ---------------------------------------------------


def test_a_model_with_a_mixotroph_passes_the_gate_and_balances():
    params = _model()
    ok, errors = validate_model_parameters(
        params.model, check_groups=True, check_biomass=True, check_pb=True
    )
    assert ok, errors
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        balanced = rpath(params)
    assert np.all(np.isfinite(np.asarray(balanced.EE, dtype=float)[:3]))


def test_a_mixotroph_may_turn_over_as_fast_as_a_producer():
    """Between the consumers' limit and the producers'."""
    fast = (VALIDATION.max_pb + VALIDATION.max_pb_producer) / 2
    assert validate_pb(fast, "Mixo", 0.5)[0]
    assert not validate_pb(fast, "Fish", 0)[0]
    assert not validate_pb(VALIDATION.max_pb_producer * 1.1, "Mixo", 0.5)[0]


# --- the diet check of the validation panel ------------------------------------


def _diet_warnings(params):
    return [
        issue.message
        for issue in collect_ecopath_validation_issues(params)
        if issue.section == "Diet"
    ]


def test_a_producer_with_no_diet_is_not_a_diet_problem():
    params = _model(mixo_type=0.0)  # Phyto is the only producer; Mixo a consumer
    assert _diet_warnings(params) == []


def test_a_consumer_whose_diet_falls_short_is_named():
    params = _model(mixo_type=0.0)
    prey = list(params.diet["Group"])
    params.diet["Fish"] = [{"Mixo": 0.6}.get(g, 0.0) for g in prey]
    (message,) = _diet_warnings(params)
    assert "Fish" in message
    assert "Phyto" not in message and "Mixo" not in message


def test_a_producer_that_eats_is_named():
    params = _model(mixo_type=0.0)
    prey = list(params.diet["Group"])
    params.diet["Phyto"] = [{"Detritus": 0.4}.get(g, 0.0) for g in prey]
    (message,) = _diet_warnings(params)
    assert "Phyto" in message


@pytest.mark.parametrize("given", [1.0, 0.5])
def test_a_mixotroph_may_give_its_whole_diet_or_its_consumed_share(given):
    """Ecopath scales the diet of a mixotroph by its consumer share."""
    params = _model(mixo_type=0.5)
    prey = list(params.diet["Group"])
    params.diet["Mixo"] = [
        {"Detritus": 0.2 * given, "Phyto": 0.8 * given}.get(g, 0.0) for g in prey
    ]
    assert _diet_warnings(params) == []


def test_a_mixotroph_diet_that_is_neither_is_named():
    params = _model(mixo_type=0.5)
    prey = list(params.diet["Group"])
    params.diet["Mixo"] = [{"Phyto": 0.75}.get(g, 0.0) for g in prey]
    (message,) = _diet_warnings(params)
    assert "Mixo" in message


def test_the_issue_is_a_warning_that_says_what_was_expected():
    params = _model(mixo_type=0.0)
    prey = list(params.diet["Group"])
    params.diet["Fish"] = [{"Mixo": 0.6}.get(g, 0.0) for g in prey]
    issue = next(
        i for i in collect_ecopath_validation_issues(params) if i.section == "Diet"
    )
    assert issue.severity is ValidationSeverity.WARNING
    assert "Fish (0.60, expected 1)" in issue.message


def test_a_diet_frame_with_a_stray_column_does_not_break_the_panel():
    params = _model(mixo_type=0.0)
    params.diet["Ghost"] = 0.0  # a predator column with no group behind it
    assert isinstance(_diet_warnings(params), list)


def test_the_model_frame_used_here_has_the_columns_the_panel_reads():
    params = _model()
    assert {"Group", "Type"} <= set(params.model.columns)
    assert isinstance(params.diet, pd.DataFrame) and "Group" in params.diet.columns
