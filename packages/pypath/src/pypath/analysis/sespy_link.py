"""Link to SESPy: press interventions and loop strengths on an Ecopath model.

SESPy (https://github.com/razinkele/SESPy) is not a dependency of PyPath.
Every public function imports it when called and raises an ``ImportError``
with the install command when it is missing or too old. The network lives
in memory only: the Ecopath direct impact matrix becomes a SESPy
``IsaData`` and nothing is written to disk.

The numbers are impact indices, not predictions: a press on a source
scales the mixed trophic impacts, and an index is not a percentage change
in biomass.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
from typing import TYPE_CHECKING, Dict

import numpy as np
import pandas as pd

from pypath.core.analysis import direct_impact_matrix

if TYPE_CHECKING:  # pragma: no cover
    from pypath.core.ecopath import Rpath

logger = logging.getLogger(__name__)

SESPY_INSTALL = 'pip install "sespy @ git+https://github.com/razinkele/SESPy@v1.23.0"'

# 0 and 0.0 are exactly zero after the detritus fix; this absorbs the
# round-off of the matrix inverse
_SIGN_TOL = 1e-12


def sespy_available() -> bool:
    """True when SESPy is installed with ``press_intervention`` and ``loop_strengths``."""
    try:
        if importlib.util.find_spec("sespy") is None:
            return False
        dynamics = importlib.import_module("sespy.dynamics")
        network = importlib.import_module("sespy.network")
    except (ImportError, ValueError, AttributeError) as exc:
        logger.debug("SESPy not usable: %s", exc)
        return False
    return hasattr(dynamics, "press_intervention") and hasattr(
        network, "loop_strengths"
    )


def _require_sespy() -> None:
    if not sespy_available():
        raise ImportError(
            "SESPy 1.23.0 or newer is needed for this analysis. Install it "
            f"with: {SESPY_INSTALL}"
        )


def _names_and_types(rpath: Rpath) -> tuple[list[str], np.ndarray]:
    types = np.asarray(rpath.type, dtype=float)
    n = len(types)
    names = [str(g) for g in rpath.Group][:n]
    dup = sorted({x for x in names if names.count(x) > 1})
    if dup:
        raise ValueError(
            f"group names must be unique for the SESPy network: {', '.join(dup)}"
        )
    return names, types


def to_isa(rpath: Rpath):
    """The direct impact network of ``rpath`` as a SESPy ``IsaData``.

    One element (type ``"Drivers"``) per group and fleet in model order,
    one connection per non-zero direct impact (the diagonal included)
    with the absolute value as weight and the sign as polarity.
    """
    _require_sespy()
    from sespy.data_structure import Connection, Element, IsaData

    names, _ = _names_and_types(rpath)
    direct = direct_impact_matrix(rpath)
    elements = [Element(name, name, "Drivers") for name in names]
    connections = [
        Connection(
            names[i],
            names[j],
            polarity="+" if direct[i, j] > 0 else "-",
            weight=float(abs(direct[i, j])),
        )
        for i, j in zip(*np.nonzero(direct))
    ]
    return IsaData(elements=elements, connections=connections)


def press_intervention(rpath: Rpath, sources: Dict[str, float]) -> pd.DataFrame:
    """Press intervention on one or more groups or fleets.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model.
    sources : dict
        Name -> fractional change of the press (0.1 is +10 %).

    Returns
    -------
    pd.DataFrame
        Index: names in model order. ``direct``, ``indirect`` and ``total``
        are the unit-press sums over the sources; ``impact_index`` is the
        sum of ``change * total``, an index and not a % prediction. Each
        detritus group's own entry is 0 (the MTI rule).
    """
    _require_sespy()
    from sespy.dynamics import press_intervention as _press

    names, types = _names_and_types(rpath)
    isa = to_isa(rpath)
    result = _press(isa, dict(sources))
    rows = result["rows"]
    out = pd.DataFrame(
        {
            "direct": [float(r["direct"]) for r in rows],
            "indirect": [float(r["indirect"]) for r in rows],
            "total": [float(r["total"]) for r in rows],
            "impact_index": [float(r["scaled_effect"]) for r in rows],
            "is_source": [bool(r["is_source"]) for r in rows],
        },
        index=names,
    )
    # MTI rule: a detritus group has no impact on itself. Remove its own
    # unit-press entry, scaled by the change, from every column.
    for name, change in sources.items():
        pos = names.index(name)
        if types[pos] != 2:
            continue
        own = _press(isa, name)["rows"][pos]
        for col, key in (
            ("direct", "direct"),
            ("indirect", "indirect"),
            ("total", "total"),
        ):
            out.iloc[pos, out.columns.get_loc(col)] -= float(own[key])
        out.iloc[pos, out.columns.get_loc("impact_index")] -= float(change) * float(
            own["total"]
        )
    idx = out["impact_index"].to_numpy()
    out["sign"] = np.where(np.abs(idx) <= _SIGN_TOL, "0", np.where(idx > 0, "+", "-"))
    out["is_fleet"] = types == 3
    out["is_detritus"] = types == 2
    return out[
        [
            "direct",
            "indirect",
            "total",
            "impact_index",
            "sign",
            "is_source",
            "is_fleet",
            "is_detritus",
        ]
    ]


def _num(value) -> float:
    """A float, NaN for the missing reverse gain of a loop with none."""
    return float("nan") if value is None else float(value)


def loop_strengths(rpath: Rpath, max_length: int = 3) -> dict:
    """Feedback loops of the direct impact network (SESPy's loop strengths).

    Returns a dict with ``loops`` (DataFrame: ``members``, ``length``,
    ``gain_forward``, ``gain_reverse``, ``net``), ``self_loops``
    (DataFrame: ``group``, ``gain``), SESPy's ``diagnostics`` and
    ``n_loops``.
    """
    _require_sespy()
    from sespy.network import loop_strengths as _loops

    result = _loops(to_isa(rpath), max_length=max_length)
    loops = pd.DataFrame(
        [
            {
                "members": " → ".join(str(m) for m in r["members"]),
                "length": int(r["length"]),
                "gain_forward": float(r["gain_forward"]),
                "gain_reverse": _num(r["gain_reverse"]),
                "net": float(r["net"]),
            }
            for r in result["rows"]
        ],
        columns=["members", "length", "gain_forward", "gain_reverse", "net"],
    )
    self_loops = pd.DataFrame(
        [
            {"group": str(r["node"]), "gain": float(r["gain"])}
            for r in result["self_loops"]
        ],
        columns=["group", "gain"],
    )
    return {
        "loops": loops,
        "self_loops": self_loops,
        "diagnostics": result["diagnostics"],
        "n_loops": len(loops),
    }
