"""``rsim_scenario`` reads the override keys it documents, and no others.

``scenario_overrides`` is how a reader hands EwE's scenario settings to
``rsim_scenario``. A key it does not know was dropped without a word, so a
misspelt key left the default in place; and ``forced_bio`` was documented
and read by nothing (review A5.7).
"""

import logging
import re

import pytest

from pypath.core import ecosim
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_scenario
from pypath.examples import load_example_model


@pytest.fixture(scope="module")
def baltic():
    logging.disable(logging.WARNING)
    try:
        params = load_example_model("Central_Baltic")
        return rpath(params), params
    finally:
        logging.disable(logging.NOTSET)


def _scenario(baltic, overrides):
    model, params = baltic
    logging.disable(logging.WARNING)
    try:
        return rsim_scenario(
            model, params, years=range(1, 3), scenario_overrides=overrides
        )
    finally:
        logging.disable(logging.NOTSET)


def test_a_key_it_does_not_know_is_refused(baltic):
    with pytest.raises(ValueError, match="ftime_adjst") as refusal:
        _scenario(baltic, {"ftime_adjst": {0: 0.5}})
    # and the keys it does know are listed
    assert "ftime_adjust" in str(refusal.value)


def test_forced_bio_is_refused_with_the_way_to_force_a_biomass(baltic):
    with pytest.raises(ValueError, match="forced_bio") as refusal:
        _scenario(baltic, {"forced_bio": {0: [1.0, 1.0]}})
    assert "ForcedBio" in str(refusal.value)


def test_a_known_key_is_taken(baltic):
    scenario = _scenario(baltic, {"ftime_adjust": {0: 0.25}})
    assert scenario.params.FtimeAdj[1] == 0.25


def test_no_overrides_and_empty_overrides_are_fine(baltic):
    assert _scenario(baltic, None) is not None
    assert _scenario(baltic, {}) is not None


def test_every_key_it_reads_is_documented_and_no_other():
    documented = set(re.findall(r"- '([a-z_]+)':", rsim_scenario.__doc__))
    assert documented == set(ecosim.SCENARIO_OVERRIDE_KEYS)
    assert "forced_bio" not in documented


def test_every_key_it_knows_is_read():
    """A key in the list that the function never looks up would be a second
    ``forced_bio``."""
    import inspect

    source = inspect.getsource(rsim_scenario)
    for key in ecosim.SCENARIO_OVERRIDE_KEYS:
        assert f'"{key}"' in source, key
