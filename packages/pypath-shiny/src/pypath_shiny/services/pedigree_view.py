"""Tables for the Ecopath page's Pedigree tab.

An EwE model's pedigree classifies where each input came from (local
sampling, another model, a guess...). Each level carries an index value
(data quality, 0-1, higher is better) and a confidence range, which PyPath
turns into the coefficient of variation Monte Carlo samples with
(``CV = Confidence / 200``, see ``pypath.io.ewemdb.read_pedigree``).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from pypath.core.pedigree import PedigreeIndex, model_pedigree_index

#: Pedigree inputs shown, with their column in ``RpathParams.pedigree``
#: (CVs) and in ``RpathParams.pedigree_index_values``.
PEDIGREE_INPUTS = (
    ("B", "Biomass", "Biomass"),
    ("P/B", "PB", "PB"),
    ("Q/B", "QB", "QB"),
    ("Diet", "Diet", "Diet"),
    ("Catch", None, "Catch"),
)


def has_ewe_pedigree(params) -> bool:
    """True when the model carries EwE pedigree levels (read from a database)."""
    values = getattr(params, "pedigree_index_values", None)
    if values is None or len(values) == 0:
        return False
    cols = [c for _, _, c in PEDIGREE_INPUTS if c in values.columns]
    return bool(cols) and bool(values[cols].notna().to_numpy().any())


def pedigree_index_table(params) -> pd.DataFrame:
    """Group x input table of pedigree index values (blank = no level).

    Fleets are left out; detritus rows are kept (EwE lets a level be set for
    them, though the model index skips them).
    """
    values = params.pedigree_index_values.set_index("Group")
    living = _non_fleet_groups(params)
    out = pd.DataFrame({"Group": living})
    for label, _, col in PEDIGREE_INPUTS:
        if col in values.columns:
            out[label] = [_num(values, g, col) for g in living]
        else:
            out[label] = np.nan
    return out


def pedigree_cv_table(params) -> pd.DataFrame:
    """Group x input table of the sampling CVs Monte Carlo uses.

    Blank where Monte Carlo samples nothing (``build_distributions``): P/B
    and Q/B of detritus, Q/B of producers, the diet of non-consumers. The
    catch CV is the one put in the group's fleet columns (all fleets get the
    same value from EwE's catch pedigree), shown only for groups with catch.
    """
    ped = params.pedigree
    living = _non_fleet_groups(params)
    out = pd.DataFrame({"Group": living})
    if ped is None:
        for label, _, _ in PEDIGREE_INPUTS:
            out[label] = np.nan
        return out
    ped = ped.set_index("Group")
    fleets = [
        str(g)
        for g, t in zip(params.model["Group"], params.model["Type"])
        if t == 3 and str(g) in ped.columns
    ]
    types = dict(zip(params.model["Group"].astype(str), params.model["Type"]))
    catch = _group_catch(params)
    for label, cv_col, _ in PEDIGREE_INPUTS:
        col = cv_col if cv_col is not None else (fleets[0] if fleets else None)
        if col is None or col not in ped.columns:
            out[label] = np.nan
            continue
        out[label] = [
            _num(ped, g, col) if _sampled(label, float(types[g]), catch[g]) else np.nan
            for g in living
        ]
    return out


def _sampled(label: str, gtype: float, catch: float) -> bool:
    """Whether the CV of this input means anything for the group."""
    if label in ("P/B", "Q/B") and gtype == 2:
        return False
    if label == "Q/B" and gtype == 1:
        return False
    if label == "Diet" and gtype != 0:
        return False
    if label == "Catch" and not catch > 0:
        return False
    return True


def _group_catch(params) -> dict:
    model = params.model
    fleets = [str(g) for g, t in zip(model["Group"], model["Type"]) if t == 3]
    cols = [
        c for c in model.columns if c in fleets or c in {f + ".disc" for f in fleets}
    ]
    out = {}
    for _, row in model.iterrows():
        vals = pd.to_numeric(row[cols], errors="coerce").to_numpy() if cols else []
        out[str(row["Group"])] = float(np.nansum(vals)) if len(vals) else 0.0
    return out


def pedigree_summary(params) -> Optional[PedigreeIndex]:
    """EwE's model pedigree index and measure of fit (None without pedigree)."""
    return model_pedigree_index(params)


def _non_fleet_groups(params) -> list:
    model = params.model
    return [str(g) for g, t in zip(model["Group"], model["Type"]) if t != 3]


def _num(df: pd.DataFrame, row, col) -> float:
    if row not in df.index:
        return np.nan
    v = pd.to_numeric(df.loc[row, col], errors="coerce")
    return float(v) if pd.notna(v) else np.nan
