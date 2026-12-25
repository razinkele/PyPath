"""What the Ecospace wizard says about its automatic habitat preferences."""

import numpy as np

# The value a preference has before anything is suggested or entered.
DEFAULT_PREFERENCE = 0.5


# The habitat types a suggestion is made for: sublittoral sediment and the
# deep-sea bed (EUNIS). Depths say nothing about the others.
SUGGESTED_HABITATS = ("A5", "A6")


def _looked_up(prefs, living) -> np.ndarray:
    """Which rows of ``prefs`` the lookups ask about: all, unless ``living``
    (one mark per row) tells detritus and fleets apart."""
    if living is None:
        return np.ones(len(prefs), dtype=bool)
    return np.asarray(list(living), dtype=bool)


def auto_preference_note(prefs, habitat_types=None, living=None) -> str:
    """One or two sentences on what "Auto-suggest" found.

    A group it finds no depths for keeps the default, which is also what
    "Manual" starts from: the table alone cannot tell the two apart. With
    the area's ``habitat_types`` given, an area that has none of the types
    a suggestion is made for is named as the reason nothing was suggested.
    ``living`` marks the rows that were looked up; the groups are counted
    among those, and the note says how many rows were not.
    """
    prefs = np.asarray(prefs, dtype=float)
    asked = _looked_up(prefs, living)
    n_groups = int(asked.sum())
    not_asked = len(prefs) - n_groups
    suggested = int(np.any(prefs[asked] != DEFAULT_PREFERENCE, axis=1).sum())
    if (
        suggested == 0
        and habitat_types is not None
        and not any(str(h).startswith(SUGGESTED_HABITATS) for h in habitat_types)
    ):
        return (
            "A suggestion is made for sublittoral sediment (EUNIS A5) and the "
            "deep-sea bed (A6) only, and this area has neither, so every value "
            f"is the default {DEFAULT_PREFERENCE}."
        )
    if suggested == 0:
        return (
            f"No suggestion could be made for any of the {n_groups} groups, so "
            f"every value is the default {DEFAULT_PREFERENCE}. A suggestion needs "
            "a group named as a species name the online lookup knows."
        )
    note = f"Suggested for {suggested} of {n_groups} groups from their depth records"
    rest = n_groups - suggested
    if rest:
        keeps = "keeps" if rest == 1 else "keep"
        note += f"; the other {rest} {keeps} the default {DEFAULT_PREFERENCE}"
    note += "."
    if not_asked:
        rows = "row" if not_asked == 1 else "rows"
        note += f" Detritus and fleets ({not_asked} {rows}) are not looked up."
    return note


def auto_preset_note(
    state: str,
    prefs,
    habitat_types=None,
    failure=None,
    retry: bool = True,
    living=None,
) -> str:
    """The line under the preference table while "Auto-suggest" is chosen.

    It goes by where the online lookups stand (``state``, as
    ``wizard_jobs.suggestion_state`` gives it): still running, broken
    (``failure`` says why), or answered. Only an answer is described by
    what it found: a table of defaults means something else in each case.
    ``retry`` says whether another try could end otherwise
    (``wizard_jobs.lookup_can_be_retried``); one is offered only then.
    ``living`` marks the rows that are looked up (all, without it).
    """
    if state == "pending":
        return (
            f"Looking {int(_looked_up(prefs, living).sum())} groups up online, a "
            "few seconds each: the values above are the defaults until that is "
            "done."
        )
    if state == "failed" and not retry:
        return (
            f"Auto-suggest cannot work here ({failure}), so every value is the "
            f"default {DEFAULT_PREFERENCE}. Choose another preset, or keep the "
            "defaults."
        )
    if state == "failed":
        return (
            f"The online lookup failed ({failure}), so every value is the "
            f"default {DEFAULT_PREFERENCE}. Choose another preset and then "
            "Auto-suggest again to try once more."
        )
    return auto_preference_note(prefs, habitat_types, living)
