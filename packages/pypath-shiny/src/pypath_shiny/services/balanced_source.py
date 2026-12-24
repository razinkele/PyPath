"""What a balanced model was balanced from.

A balanced ``Rpath`` holds no stanza tables: they stay in the parameters, and
``rsim_scenario`` takes both. The app publishes only the balanced model, so
the Ecopath page records, at each balance, the stanza tables of the
parameters it solved, and the Ecosim page asks for them when it builds a
scenario from that model. Without them juveniles and adults run as unlinked
ordinary groups.
"""

from __future__ import annotations

import copy
from typing import Any, NamedTuple

from pypath.core.stanzas import has_stanza_tables


class BalancedFrom(NamedTuple):
    """A balanced model and the stanza tables of its parameters."""

    model: Any
    stanzas: Any


def record_balance(model, params) -> BalancedFrom:
    """Record the stanza tables ``model`` was balanced with.

    The tables are copied: the Ecopath page goes on editing its parameters
    in place, and a scenario built later must get the age structure the
    balanced model was solved with. ``stanzas`` is None when the parameters
    describe no stanza group.
    """
    stanzas = getattr(params, "stanzas", None)
    kept = copy.deepcopy(stanzas) if has_stanza_tables(stanzas) else None
    return BalancedFrom(model, kept)


def stanza_tables_for(model, record: BalancedFrom | None):
    """The stanza tables recorded for this very ``model``, else None.

    A record made for another balanced model says nothing about this one,
    whatever its groups are called.
    """
    if record is None or record.model is not model:
        return None
    return record.stanzas


def age_structure_note(scenario) -> str:
    """What to add to "Scenario created": its multi-stanza groups, if any."""
    stanzas = getattr(scenario, "stanzas", None)
    n = int(getattr(stanzas, "n_split", 0) or 0)
    if n < 1:
        return ""
    return f" Age structure: {n} multi-stanza group{'s' if n > 1 else ''}."


def age_structure_lost(stanza_tables, scenario) -> bool:
    """True when the model has stanza tables and the scenario no age structure.

    ``rsim_scenario`` only logs a stanza setup that failed and returns a
    scenario without one; the page has to say so.
    """
    return stanza_tables is not None and getattr(scenario, "stanzas", None) is None
