"""The biomass form of "model from species data" on the Data Import page."""

import logging
from collections.abc import Callable

import pandas as pd

logger = logging.getLogger(__name__)

# How many species a notification names before it counts the rest.
MAX_NAMED = 5


def biomass_input_id(position: int) -> str:
    """Id of the biomass field of the species in row ``position`` of the table.

    By position, not by name: a common name with an apostrophe, a bracket, a
    dot or a slash makes an id Shiny refuses, and one refused id keeps the
    whole form from rendering. Two species can also share a common name.
    """
    return f"biodata_biomass_{position}"


def _text(value) -> str:
    """``value`` as a stripped string, '' for a missing one."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def species_label(row, position: int) -> str:
    """What the form calls a species: its common name, else its scientific one."""
    return (
        _text(row.get("common_name"))
        or _text(row.get("scientific_name"))
        or f"Species {position + 1}"
    )


def _group_name(row, position: int) -> str:
    """The name ``biodata_to_rpath`` gives the species' group."""
    return _text(row.get("scientific_name")) or species_label(row, position)


def biomass_fields(df: pd.DataFrame) -> list[tuple[str, str]]:
    """(input id, label) of every species in the table, in its order."""
    return [
        (biomass_input_id(position), species_label(row, position))
        for position, (_, row) in enumerate(df.iterrows())
    ]


def collect_biomass(
    df: pd.DataFrame, read: Callable[[str], object]
) -> tuple[dict[str, float], list[str]]:
    """Biomass per group as entered, and the species with nothing usable.

    ``read(input_id)`` gives a field's value and may raise when the field
    does not exist. A field that is blank, not a positive number or
    unreadable gives no estimate, and its species is named in the second
    list for the page to report: no biomass is made up for it.
    """
    estimates: dict[str, float] = {}
    missing: list[str] = []
    for position, (_, row) in enumerate(df.iterrows()):
        try:
            value = read(biomass_input_id(position))
        except Exception as e:  # an absent input raises Shiny's own exception
            logger.debug("No biomass field for row %d: %r", position, e)
            value = None
        if isinstance(value, (int, float)) and value > 0:  # False for NaN
            estimates[_group_name(row, position)] = float(value)
        else:
            missing.append(species_label(row, position))
    return estimates, missing


def missing_biomass_note(missing: list[str]) -> str:
    """One sentence about the species with no biomass entered ('' for none)."""
    if not missing:
        return ""
    names = ", ".join(missing[:MAX_NAMED])
    if len(missing) > MAX_NAMED:
        names += f" and {len(missing) - MAX_NAMED} more"
    return (
        f"No biomass entered for {names}: it is a rough guess from occurrence "
        "counts where there are any, and blank otherwise. Check it on the "
        "Ecopath Model page."
    )
