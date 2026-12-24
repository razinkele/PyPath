"""What the Ecospace wizard says about its automatic habitat preferences."""

import numpy as np

# The value a preference has before anything is suggested or entered.
DEFAULT_PREFERENCE = 0.5


def auto_preference_note(prefs) -> str:
    """One or two sentences on what "Auto-suggest" found.

    A group it finds no depths for keeps the default, which is also what
    "Manual" starts from: the table alone cannot tell the two apart.
    """
    prefs = np.asarray(prefs, dtype=float)
    n_groups = len(prefs)
    suggested = int(np.any(prefs != DEFAULT_PREFERENCE, axis=1).sum())
    if suggested == 0:
        return (
            f"No suggestion could be made for any of the {n_groups} groups, so "
            f"every value is the default {DEFAULT_PREFERENCE}. A suggestion needs "
            "a group named as a species name the online lookup knows, and the "
            "species-data libraries (pyworms, pyobis) installed."
        )
    note = f"Suggested for {suggested} of {n_groups} groups from their depth records"
    rest = n_groups - suggested
    if rest:
        keeps = "keeps" if rest == 1 else "keep"
        note += f"; the other {rest} {keeps} the default {DEFAULT_PREFERENCE}"
    return note + "."
