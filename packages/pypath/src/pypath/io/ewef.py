"""Import EwE-F models (Ecopath with Ecosim in Fortran) from their input files.

EwE-F (Akoğlu et al. 2015, doi:10.5194/gmd-8-2687-2015) reads a model from a
Fortran namelist, ``*_filenames.nml``, that names its CSV input files:

- Ecopath (``ecopath-f``): ``InputData_fname`` (groups and basic inputs),
  ``DietComp_fname``, ``DetFate_fname`` and ``GrowthParam_fname`` (multi-stanza
  growth). :func:`read_ewef` turns them into :class:`~pypath.core.params.RpathParams`.
- Ecosim (``ecosim-f``): ``GroupInfo_fname`` (per-group Ecosim settings) and
  ``Vulnerability_fname``. :func:`read_ewef_ecosim` turns them into
  ``scenario_overrides`` for :func:`pypath.core.ecosim.rsim_scenario`, and
  :func:`ecosim_scenario_from_ewef` builds the scenario.

EwE-F writes its Ecopath result to an HDF5 file; :func:`read_ewef_results`
reads it (needs ``h5py``) for comparisons.

The paths in a namelist are relative to EwE-F's run directory
(``testcases/<Model>/...``); a file that is not found there is looked up by
name next to the namelist. ``-999`` is EwE-F's missing-value marker.

Where the two programs differ, the importer says so in a warning rather than
guessing: EwE-F settings PyPath does not apply (an initial feeding time other
than 1, the predator effect on feeding time, density-dependent catchability,
a ``relax`` other than 0.5, more than one step per month, fishing forcing of
type 4 or 5) and diet links without a vulnerability (PyPath, like EwE 6,
keeps them at the default vulnerability). Handling time (QBmax/QBo), nutrient
limitation and rate forcing are applied.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from pypath.core.params import RpathParams, create_rpath_params

if TYPE_CHECKING:
    from pypath.core.ecosim import RsimScenario

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]
EWEF_MISSING = -999.0

# EwE-F organism type -> PyPath type (consumer, producer, detritus)
_TYPE_MAP = {2: 0, 1: 1, 0: 2}

# Ecopath input columns (EwE-F header label, lower-case) -> field
_ECOPATH_COLUMNS = {
    "b": "Biomass",
    "p/b": "PB",
    "q/b": "QB",
    "ee": "EE",
    "p/q": "ProdCons",
    "unass. q": "Unassim",
    "detritus import": "DetInput",
    "landings": "landings",
    "discards": "discards",
    "biomass accumulation": "BioAcc",
    "biomass accumulation rate": "BioAccRate",
    "immigration": "Immigration",
    "emigration": "Emigration",
    "emigration rate": "EmigRate",
    "organism type": "org_type",
    "split group?": "split",
    "stanza no": "stanza_no",
    "age start": "age_start",
    "leading stanza?": "leading",
}

# Ecosim group settings (EwE-F header label starts with) -> field
_ECOSIM_COLUMNS = [
    ("max rel. p/b", "pb_max"),
    ("feeding time adjust", "ftime_adjust"),
    ("max rel. feeding time", "ftime_max"),
    ("feeding time", "ftime"),
    ("fraction of other mortality", "mo_pred"),
    ("predator effect on feeding time", "pred_effect"),
    ("density-dep. catchability", "qmax_qo"),
    ("qbmax/qbo", "qbmax_qbo"),
    ("switching power", "switch_power"),
    ("advected", "advected"),
]


# --- files ----------------------------------------------------------------------


def _find_namelist(path: PathLike) -> Path:
    """The EwE-F namelist given directly or as the only one in a directory."""
    p = Path(path)
    if p.is_file():
        return p
    if p.is_dir():
        found = sorted(p.glob("*filenames.nml")) or sorted(p.glob("*.nml"))
        if len(found) == 1:
            return found[0]
        if found:
            raise FileNotFoundError(
                f"More than one EwE-F namelist in {p}: {[f.name for f in found]}"
            )
    raise FileNotFoundError(f"No EwE-F namelist (*_filenames.nml) at {p}")


def read_ewef_namelist(path: PathLike) -> Dict[str, Any]:
    """Settings of an EwE-F ``&filenames`` namelist as a dict.

    Strings are returned without quotes, ``.true.``/``.false.`` as bool and
    numbers as int or float.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = [line.split("!", 1)[0] for line in text.splitlines()]
    body = "\n".join(lines)
    match = re.search(r"&\w+(.*?)^\s*/\s*$", body, flags=re.S | re.M)
    if match:
        body = match.group(1)
    values: Dict[str, Any] = {}
    pattern = r"(\w+)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s,]+)"
    for key, raw in re.findall(pattern, body):
        if raw[:1] in "\"'":
            value: Any = raw[1:-1]
        elif raw.lower() in (".true.", ".t."):
            value = True
        elif raw.lower() in (".false.", ".f."):
            value = False
        else:
            try:
                value = int(raw)
            except ValueError:
                try:
                    value = float(raw.replace("d", "e").replace("D", "e"))
                except ValueError:
                    value = raw
        values[key] = value
    return values


def _resolve(nml_path: Path, name: Any) -> Optional[Path]:
    """A file a namelist names: as written, else by name next to the namelist."""
    if not name or not isinstance(name, str):
        return None
    for candidate in (
        nml_path.parent / name,
        nml_path.parent / Path(name).name,
        Path(name),
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"EwE-F file {name!r} named in {nml_path.name} not found next to it"
    )


def _read_table(
    path: Path, first_label: str, keep_unnamed: bool = False
) -> Tuple[List[str], List[List[str]]]:
    """Header and rows of an EwE-F CSV: the rows after the line whose first
    cell is ``first_label`` (the lines before it give counts). Rows without a
    name are dropped, unless ``keep_unnamed`` (rows read by position); blank
    lines are always dropped."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        rows = [r for r in csv.reader(fh)]
    for i, row in enumerate(rows):
        if row and row[0].strip().lower() == first_label.lower():
            header = [c.strip() for c in row]
            if keep_unnamed:
                data = [r for r in rows[i + 1 :] if any(c.strip() for c in r)]
            else:
                data = [r for r in rows[i + 1 :] if r and r[0].strip()]
            return header, data
    raise ValueError(f"{path.name}: no header row starting with {first_label!r}")


def _number(cell: Any) -> float:
    """A CSV cell as float; EwE-F's -999 marker and blanks become NaN."""
    try:
        value = float(str(cell).strip())
    except (TypeError, ValueError):
        return np.nan
    return np.nan if value <= EWEF_MISSING + 0.5 else value


def _read_growth(path: Optional[Path]) -> List[Tuple[str, Dict[str, float]]]:
    """The growth file's rows: (name, {lower-case label: value}), in order."""
    if path is None:
        return []
    header, rows = _read_table(path, "Groups", keep_unnamed=True)
    labels = [h.lower() for h in header]
    return [
        (
            row[0].strip(),
            {labels[j]: _number(row[j]) for j in range(1, min(len(row), len(labels)))},
        )
        for row in rows
    ]


def _stanza_group_name(
    stages: List[str], number: int, growth_name: str = "", groups: Sequence[str] = ()
) -> str:
    """A split group's name: its growth row's name (EwE's stanza set name),
    unless empty or a group's name; else the name its stages share
    ('Anchovy 0-0+', 'Anchovy 1-1+' -> 'Anchovy'); else 'Stanza <n>'."""
    if growth_name and growth_name not in groups:
        return growth_name
    prefix = stages[0]
    for name in stages[1:]:
        while not name.startswith(prefix):
            prefix = prefix[:-1]
    prefix = prefix.rstrip(" -_(")
    return prefix if prefix and prefix not in stages else f"Stanza {number}"


# --- Ecopath --------------------------------------------------------------------


def read_ewef(
    path: PathLike, compute_stanzas: bool = True, fleet_name: str = "Fishery"
) -> RpathParams:
    """Read an EwE-F Ecopath model into RpathParams.

    Parameters
    ----------
    path : str or Path
        The ``ecopath-f`` namelist (``*_filenames.nml``) or its directory.
    compute_stanzas : bool
        Fill in the biomass and Q/B of non-leading multi-stanza groups from
        the leading stanza (:func:`pypath.core.stanzas.rpath_stanzas`), as
        EwE-F's Ecopath does; EwE-F's inputs leave them at -999. Default True.
    fleet_name : str
        Name of the single fleet that carries the ``Landings`` and
        ``Discards`` columns (EwE-F has no fleets). Default "Fishery".

    Returns
    -------
    RpathParams
        Ready for :func:`pypath.core.ecopath.rpath`.

    Notes
    -----
    EwE-F organism types 2/1/0 become PyPath types 0/1/2 (consumer,
    producer, detritus); ``P/Q`` is ``ProdCons``, ``Unass. Q`` is
    ``Unassim``, ``Detritus Import`` is ``DetInput`` and ``Biomass
    Accumulation`` is ``BioAcc``; the optional ``Biomass Accumulation Rate``,
    ``Immigration``, ``Emigration`` and ``Emigration rate`` columns become
    ``BioAccRate``, ``Immigration``, ``Emigration`` and ``EmigRate``. Stanza
    ages are in months, as in EwE-F; each stage's total mortality is its P/B.
    Row i of the growth file holds split group i's parameters, as EwE-F reads
    it; the row's name, unless empty or a group's name, names the stanza set. EwE-F adds a group's discards to
    every detritus pool; here the fleet's discards go to the first detritus
    group (the test cases have none). An ``Export`` share of detritus fate is
    not routed to any detritus group.
    """
    nml_path = _find_namelist(path)
    nml = read_ewef_namelist(nml_path)
    input_path = _resolve(nml_path, nml.get("InputData_fname"))
    diet_path = _resolve(nml_path, nml.get("DietComp_fname"))
    fate_path = _resolve(nml_path, nml.get("DetFate_fname"))
    growth_path = _resolve(nml_path, nml.get("GrowthParam_fname"))
    if input_path is None or diet_path is None:
        raise ValueError(
            f"{nml_path.name} names no InputData_fname/DietComp_fname: "
            "is it an ecopath-f namelist?"
        )

    header, rows = _read_table(input_path, "Groups")
    fields = {}
    for j, label in enumerate(header[1:], start=1):
        key = _ECOPATH_COLUMNS.get(label.lower())
        if key:
            fields[key] = j
    names = [r[0].strip() for r in rows]
    data = {
        key: [_number(r[j]) if j < len(r) else np.nan for r in rows]
        for key, j in fields.items()
    }
    org = [int(v) if np.isfinite(v) else 2 for v in data["org_type"]]
    types = [_TYPE_MAP.get(t, 0) for t in org]
    landings = np.nan_to_num(np.asarray(data.get("landings", [0] * len(names))))
    discards = np.nan_to_num(np.asarray(data.get("discards", [0] * len(names))))
    has_fleet = bool(np.any(landings > 0) or np.any(discards > 0))

    # multi-stanza groups
    split = [
        bool(np.isfinite(v) and v > 0) for v in data.get("split", [0] * len(names))
    ]
    stanza_no = data.get("stanza_no", [np.nan] * len(names))
    split_numbers = sorted({int(stanza_no[i]) for i, s in enumerate(split) if s})
    split_stages = {
        n: [names[i] for i, s in enumerate(split) if s and int(stanza_no[i]) == n]
        for n in split_numbers
    }
    # EwE-F reads row i of the growth file for split group i, by position
    growth = _read_growth(growth_path)
    split_names = {
        n: _stanza_group_name(
            stages, n, growth[n - 1][0] if 1 <= n <= len(growth) else "", names
        )
        for n, stages in split_stages.items()
    }
    if len(set(split_names.values())) < len(split_names):
        split_names = {
            n: _stanza_group_name(stages, n, "", names)
            for n, stages in split_stages.items()
        }
    stgroups = [
        split_names[int(stanza_no[i])] if s else None for i, s in enumerate(split)
    ]

    groups = names + ([fleet_name] if has_fleet else [])
    all_types = types + ([3] if has_fleet else [])
    params = create_rpath_params(
        groups,
        all_types,
        stgroups=(stgroups + [None] * has_fleet) if split_numbers else None,
    )
    model = params.model
    n_bio = len(names)
    for col in ("Biomass", "PB", "QB", "EE", "ProdCons", "Unassim", "BioAcc"):
        if col in data:
            model.loc[: n_bio - 1, col] = data[col]
    if "DetInput" in data:
        det_input = [v if t == 2 else np.nan for v, t in zip(data["DetInput"], types)]
        model.loc[: n_bio - 1, "DetInput"] = det_input
    # EwE migration and the biomass accumulation rate (rpath reads them)
    for col in ("Immigration", "Emigration", "EmigRate", "BioAccRate"):
        if col in data:
            model[col] = 0.0
            model.loc[: n_bio - 1, col] = np.nan_to_num(np.asarray(data[col]))
    if has_fleet:
        model.loc[: n_bio - 1, fleet_name] = landings
        model.loc[: n_bio - 1, f"{fleet_name}.disc"] = discards

    _fill_diet(params, diet_path, names)
    det_groups = [g for g, t in zip(names, types) if t == 2]
    if fate_path is not None:
        _fill_detritus_fate(params, fate_path, names, det_groups)
    if has_fleet and det_groups:
        for det in det_groups:
            model.loc[n_bio, det] = 1.0 if det == det_groups[0] else 0.0

    if split_numbers:
        _fill_stanzas(params, data, names, split_stages, split_names, growth)
        if compute_stanzas:
            from pypath.core.stanzas import rpath_stanzas

            params = rpath_stanzas(params)
    params.compat = "ewe"  # an EwE model (roadmap decision D1)
    # EwE-F's Ecopath sets a rate-only group's emigration to EmigRate x B,
    # so its Ecosim loses EmigRate x B (EwE 6.7 drops it, deviation R4)
    params.emig_rate_in_ecosim = True
    return params


def _fill_diet(params: RpathParams, diet_path: Path, names: List[str]) -> None:
    header, rows = _read_table(diet_path, "Prey/Pred")
    predators = header[1:]
    diet = params.diet
    prey_index = {str(g).strip(): i for i, g in enumerate(diet["Group"])}
    for col in diet.columns[1:]:
        diet[col] = 0.0
    unknown = [p for p in predators if p and p not in diet.columns]
    if unknown:
        raise ValueError(f"{diet_path.name}: predators not in the model: {unknown}")
    for row in rows:
        prey = row[0].strip()
        if prey not in prey_index:
            raise ValueError(f"{diet_path.name}: prey {prey!r} not in the model")
        for j, pred in enumerate(predators, start=1):
            if pred and j < len(row):
                value = _number(row[j])
                diet.loc[prey_index[prey], pred] = (
                    0.0 if not np.isfinite(value) else value
                )


def _fill_detritus_fate(
    params: RpathParams, fate_path: Path, names: List[str], det_groups: List[str]
) -> None:
    header, rows = _read_table(fate_path, "Groups")
    model = params.model
    row_of = {g: i for i, g in enumerate(names)}
    export_col = next((j for j, c in enumerate(header) if c.lower() == "export"), None)
    exported = []
    for row in rows:
        group = row[0].strip()
        if group not in row_of:
            raise ValueError(f"{fate_path.name}: group {group!r} not in the model")
        for j, col in enumerate(header[1:], start=1):
            if col in det_groups and j < len(row):
                value = _number(row[j])
                model.loc[row_of[group], col] = 0.0 if not np.isfinite(value) else value
        if export_col is not None and export_col < len(row):
            if _number(row[export_col]) > 0:
                exported.append(group)
    if exported:
        warnings.warn(
            f"EwE-F detritus fate exports part of the flows of {exported}; "
            "that share is not routed to any detritus group",
            UserWarning,
            stacklevel=3,
        )


def _fill_stanzas(
    params: RpathParams,
    data: Dict[str, List[float]],
    names: List[str],
    split_stages: Dict[int, List[str]],
    split_names: Dict[int, str],
    growth: List[Tuple[str, Dict[str, float]]],
) -> None:
    def _growth(number: int, key_start: str, default: float) -> float:
        # row i is split group i, as EwE-F reads the file; its name is not used
        if 1 <= number <= len(growth):
            for label, value in growth[number - 1][1].items():
                if label.startswith(key_start) and np.isfinite(value):
                    return value
        return default

    st = params.stanzas
    row_of = {g: i for i, g in enumerate(names)}
    stgroups = st.stgroups.set_index("StanzaGroup")
    records = []
    for number, stages in split_stages.items():
        name = split_names[number]
        stgroups.loc[name, "VBGF_Ksp"] = _growth(number, "k", np.nan)
        stgroups.loc[name, "RecPower"] = _growth(number, "rec", 1.0)
        stgroups.loc[name, "BAB"] = _growth(number, "ba/b", 0.0)
        stgroups.loc[name, "Wmat"] = _growth(number, "wmat", np.nan)
        ordered = sorted(stages, key=lambda g: data["age_start"][row_of[g]])
        firsts = [int(data["age_start"][row_of[g]]) for g in ordered]
        for k, group in enumerate(ordered):
            i = row_of[group]
            records.append(
                {
                    "StGroupNum": int(stgroups.loc[name, "StGroupNum"]),
                    "StanzaGroup": name,
                    "StanzaNum": k + 1,
                    "GroupNum": i + 1,
                    "Group": group,
                    "First": firsts[k],
                    "Last": firsts[k + 1] - 1 if k + 1 < len(firsts) else 999,
                    # EwE takes a stage's total mortality from its P/B
                    "Z": data["PB"][i],
                    "Leading": bool(
                        np.isfinite(data["leading"][i]) and data["leading"][i] > 0
                    ),
                }
            )
    st.stgroups = stgroups.reset_index()[list(st.stgroups.columns)]
    st.stindiv = pd.DataFrame(records)


# --- Ecosim ---------------------------------------------------------------------


def read_ewef_ecosim(path: PathLike, params: RpathParams) -> Dict[str, Any]:
    """Read EwE-F Ecosim settings as ``scenario_overrides``.

    Parameters
    ----------
    path : str or Path
        The ``ecosim-f`` namelist (``*_filenames.nml``) or its directory.
    params : RpathParams
        The model (from :func:`read_ewef`); groups are matched by name.

    Returns
    -------
    dict
        ``vv_overrides`` {(prey, predator): vulnerability}, and per group
        ``pb_maxs`` (producers), ``ftime_max``, ``ftime_adjust``,
        ``mo_pred`` and ``switch_power`` {group: value}, with 0-based model
        indices, for :func:`pypath.core.ecosim.rsim_scenario`.
    """
    nml_path = _find_namelist(path)
    nml = read_ewef_namelist(nml_path)
    names = [str(g).strip() for g in params.model["Group"]]
    types = list(params.model["Type"])
    index = {g: i for i, g in enumerate(names)}
    overrides: Dict[str, Any] = {}
    unapplied: List[str] = []

    info_path = _resolve(nml_path, nml.get("GroupInfo_fname"))
    if info_path is not None:
        header, rows = _read_table(info_path, "Groups")
        fields = {}
        for j, label in enumerate(header[1:], start=1):
            low = label.lower()
            for start, key in _ECOSIM_COLUMNS:
                if low.startswith(start) and key not in fields:
                    fields[key] = j
                    break
        values: Dict[str, Dict[int, float]] = {k: {} for k in fields}
        for row in rows:
            group = row[0].strip()
            if group not in index:
                raise ValueError(f"{info_path.name}: group {group!r} not in the model")
            for key, j in fields.items():
                value = _number(row[j]) if j < len(row) else np.nan
                if np.isfinite(value):
                    values[key][index[group]] = value
        for key, target in (
            ("ftime_max", "ftime_max"),
            ("ftime_adjust", "ftime_adjust"),
            ("mo_pred", "mo_pred"),
            ("switch_power", "switch_power"),
        ):
            if values.get(key):
                overrides[target] = values[key]
        pb = {g: v for g, v in values.get("pb_max", {}).items() if types[g] == 1}
        if pb:
            overrides["pb_maxs"] = pb
        # QBmax/QBo is EwE's CmCo, the handling time of a consumer's intake
        cm_co = {g: v for g, v in values.get("qbmax_qbo", {}).items() if types[g] < 1}
        if cm_co:
            overrides["cm_co"] = cm_co

        def _differs(key, default, label):
            off = {
                names[g]: v
                for g, v in values.get(key, {}).items()
                if not np.isclose(v, default)
            }
            if off:
                unapplied.append(f"{label} {off}")

        _differs("ftime", 1.0, "initial feeding time")
        _differs("pred_effect", 0.0, "predator effect on feeding time")
        _differs("qmax_qo", 1.0, "density-dependent catchability Qmax/Qo")

    vul_path = _resolve(nml_path, nml.get("Vulnerability_fname"))
    if vul_path is not None:
        overrides["vv_overrides"] = _read_vulnerabilities(vul_path, params, index)

    # EwE-F limits primary production by the free nutrient as EwE6 does
    # (derivs.F90); NutPBmax is read there but never used
    base_free = nml.get("NutBaseFreeProp")
    if isinstance(base_free, (int, float)):
        overrides["nut_base_free_prop"] = float(base_free)
    nut_path = _resolve(nml_path, nml.get("NutrientForcing_fname"))
    if nut_path is not None:
        overrides["nut_forcing"] = _read_nutrient_forcing(nut_path)
    rate_path = _resolve(nml_path, nml.get("RateForcing_fname"))
    if rate_path is not None:
        overrides["rate_forcing"] = _read_rate_forcing(rate_path, names)
    relax = nml.get("relax")
    if isinstance(relax, (int, float)) and not np.isclose(relax, 0.5):
        unapplied.append(f"relax={relax} (PyPath relaxes fast groups with 0.5)")
    steps = nml.get("StepsPerMonth")
    if isinstance(steps, int) and steps != 1:
        unapplied.append(
            f"StepsPerMonth={steps} (PyPath takes one RK4 step per month under "
            "the EwE fast-group rule)"
        )
    forcing_path = _resolve(nml_path, nml.get("Forcing_fname"))
    if forcing_path is not None:
        types_line = _forcing_types(forcing_path)
        if any(t in (4, 5) for t in types_line):
            unapplied.append(
                f"fishing forcing of type 4/5 in {forcing_path.name} (forced F or "
                "Z); add it with RsimFishing.ForcedFRate"
            )
    if unapplied:
        warnings.warn(
            "EwE-F Ecosim settings PyPath does not apply: " + "; ".join(unapplied),
            UserWarning,
            stacklevel=2,
        )
    return overrides


def _read_vulnerabilities(
    vul_path: Path, params: RpathParams, index: Dict[str, int]
) -> Dict[Tuple[int, int], float]:
    header, rows = _read_table(vul_path, "Prey/Pred")
    predators = header[1:]
    diet = params.diet.set_index(params.diet["Group"].astype(str).str.strip())
    vv: Dict[Tuple[int, int], float] = {}
    missing = []
    for row in rows:
        prey = row[0].strip()
        if prey not in index:
            raise ValueError(f"{vul_path.name}: prey {prey!r} not in the model")
        for j, pred in enumerate(predators, start=1):
            if not pred or j >= len(row):
                continue
            if pred not in index:
                raise ValueError(f"{vul_path.name}: predator {pred!r} not in the model")
            value = _number(row[j])
            if np.isfinite(value):
                vv[(index[prey], index[pred])] = value
            elif (
                pred in diet.columns
                and prey in diet.index
                and float(np.nan_to_num(diet.loc[prey, pred])) > 0
            ):
                missing.append(f"{pred} eats {prey}")
    if missing:
        warnings.warn(
            f"EwE-F gives no vulnerability for diet links {missing}: PyPath keeps "
            "them at the default vulnerability, as EwE 6 does (Ecosim-F builds "
            "before 2026-12-01 drop such links)",
            UserWarning,
            stacklevel=3,
        )
    return vv


def _read_rate_forcing(
    path: Path, names: List[str]
) -> List[Tuple[int, int, int, np.ndarray]]:
    """An EwE-F rate forcing file (readRateForcing_io): ``"Number of
    months",M`` and ``"Number of applications",K``, a header and K lines
    ``k,prey,predator,type`` (1-based EwE-F groups, the model's order), a
    header and M lines ``label,multiplier_1..K``. Returns ``(type, prey,
    predator, multipliers)`` with Ecosim indices, which are EwE-F's (Ecosim
    puts "Outside" at 0). Header labels ``"Predator|Prey|type"`` are checked
    against the model's names."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
    try:
        n_months = int(float(rows[0][1]))
        n_app = int(float(rows[1][1]))
        apps = [
            (int(float(r[3])), int(float(r[1])), int(float(r[2])))
            for r in rows[3 : 3 + n_app]
        ]
        header = [c.strip() for c in rows[3 + n_app]]
        data = rows[4 + n_app : 4 + n_app + n_months]
        values = np.array([[float(v) for v in r[1 : 1 + n_app]] for r in data])
    except (IndexError, ValueError) as e:
        raise ValueError(f"{path.name}: not an EwE-F rate forcing file ({e})") from e
    if values.shape != (n_months, n_app):
        raise ValueError(
            f"{path.name}: expected {n_months} months of {n_app} multipliers, "
            f"found {values.shape}"
        )
    out = []
    for k, (code, prey, pred) in enumerate(apps):
        for g in (prey, pred):
            if not 1 <= g <= len(names):
                raise ValueError(f"{path.name}: application {k + 1} names group {g}")
        label = header[k + 1] if k + 1 < len(header) else ""
        parts = [s.strip() for s in label.split("|")]
        if len(parts) >= 2 and (parts[0], parts[1]) != (
            names[pred - 1],
            names[prey - 1],
        ):
            raise ValueError(
                f"{path.name}: application {k + 1} is {names[prey - 1]} -> "
                f"{names[pred - 1]} by index but labelled {label!r}"
            )
        out.append((code, prey, pred, values[:, k]))
    return out


def _forcing_types(path: Path) -> List[int]:
    """The forcing types of an EwE-F fishing forcing file.

    Current files have a ``"Forcing type",t1,t2,...`` row; older ones a
    space-separated ``types t1 t2 ...`` line.
    """
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            if row[0].strip().lower() == "forcing type":
                values = row[1:]
            else:
                cells = " ".join(row).split()
                if not cells or cells[0].lower() != "types":
                    continue
                values = cells[1:]
            out = []
            for c in values:
                try:
                    out.append(int(float(c)))
                except ValueError:
                    pass
            return out
    return []


def _read_nutrient_forcing(path: Path) -> np.ndarray:
    """An EwE-F nutrient forcing file: the monthly factor on total nutrient.

    Lines ``nrows N`` and ``ncols 1``, a names line, then ``N`` rows of a
    label and the month's value (readNutrientForcingFunction_io.F90).
    """
    lines = [
        line.replace(",", " ").split()
        for line in Path(path)
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
    ]
    lines = [cells for cells in lines if cells]
    try:
        n_rows = int(float(lines[0][1]))
        values = np.array([float(cells[1]) for cells in lines[3 : 3 + n_rows]])
    except (IndexError, ValueError) as e:
        raise ValueError(
            f"{Path(path).name}: expected 'nrows N', 'ncols 1', a names line, "
            f"then N rows of a label and a value ({e})"
        ) from e
    if len(values) != n_rows or not np.all(np.isfinite(values)):
        raise ValueError(
            f"{Path(path).name}: expected {n_rows} finite monthly values, "
            f"found {len(values)}"
        )
    return values


def ecosim_scenario_from_ewef(
    ecopath_path: PathLike,
    ecosim_path: PathLike,
    years: Optional[range] = None,
    fast_group_rule: Optional[str] = None,
) -> RsimScenario:
    """An Ecosim scenario from an EwE-F model's Ecopath and Ecosim inputs.

    ``years`` defaults to EwE-F's run length ``tf`` (years) from the Ecosim
    namelist. Fishing stays at the Ecopath rates, as in EwE-F for forcing of
    type 1. ``fast_group_rule`` is passed to
    :func:`pypath.core.ecosim.rsim_scenario`. Default: by the model's origin
    (``compat``): ``'ewe'`` for EwE imports, ``'rpath'`` otherwise, so
    ``'ewe'`` for an EwE-F model read here.
    """
    from pypath.core.ecopath import rpath
    from pypath.core.ecosim import rsim_scenario

    params = read_ewef(ecopath_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        balanced = rpath(params)
    overrides = read_ewef_ecosim(ecosim_path, params)
    if years is None:
        tf = read_ewef_namelist(_find_namelist(ecosim_path)).get("tf")
        n = int(tf) if isinstance(tf, (int, float)) and tf >= 1 else 10
        years = range(1, max(n, 2) + 1)
    return rsim_scenario(
        balanced,
        params,
        years=years,
        scenario_overrides=overrides,
        fast_group_rule=fast_group_rule,
    )


# --- results ----------------------------------------------------------------------


# --- Ecospace inputs -------------------------------------------------------------

# EwE's defaults for a group of a new Ecospace scenario
# (cDBDataSource.AddEcospaceGroup): the dispersal speed in km per year.
EWE_DISPERSAL_KMYR = 300.0
EWE_DETRITUS_DISPERSAL_KMYR = 10.0


def _read_ewef_map(path: Path) -> np.ndarray:
    """An EwE-F map file: two count lines, then one row of the grid per line.

    Rows run north to south and columns west to east, as EwE-F writes them.
    """
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
    try:
        n_lat, n_lon = int(float(rows[0][1])), int(float(rows[1][1]))
    except (IndexError, ValueError) as e:
        raise ValueError(
            f"{path.name}: the first two lines must give the numbers of "
            "latitude and longitude points"
        ) from e
    data = rows[2:]
    if len(data) != n_lat or any(len(r) != n_lon for r in data):
        raise ValueError(
            f"{path.name}: expected {n_lat} rows of {n_lon} values after the "
            f"two count lines, found {len(data)} rows"
        )
    try:
        values = np.array([[float(v) for v in r] for r in data])
    except ValueError as e:
        raise ValueError(f"{path.name}: a cell is not a number ({e})") from e
    # "nan" and "inf" parse as numbers: a sea cell without a depth would be
    # dropped from the grid, and one such value flattens a group's map
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{path.name}: {int(np.sum(~np.isfinite(values)))} cells are not "
            "finite numbers (nan or inf)"
        )
    return values


def _one_file(folder: Path, pattern: str) -> Path:
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(
            f"expected one file {pattern} in {folder}, found "
            f"{[f.name for f in found] or 'none'}"
        )
    return found[0]


def read_ewef_ecospace(
    path: PathLike,
    params: RpathParams,
    *,
    ecosim_path: Optional[PathLike] = None,
    cell_length_km: Optional[float] = None,
    dispersal_kmyr: Optional[Sequence[float]] = None,
    cell_placement: str = "ground",
    geometry: bool = False,
):
    """An Ecospace configuration from an EwE-F case's spatial inputs.

    Reads the case's grid, depth and habitat maps and makes of them what
    PyPath's Ecospace runs on: the grid's water cells as patches, each
    group's habitat capacity as EwE sets it from an input map, and a
    dispersal rate per group. It is PyPath's Ecospace (EwE 6's movement)
    on the case's grid and maps, not EwE-F's own movement: EwE-F moves
    biomass by fixed fractions and a direction field unless a run gives it
    a cell length, and the direction field (``*_Advection.csv``) has no
    counterpart here and is not read.

    Parameters
    ----------
    path : str or Path
        The folder with ``*_grid.csv`` (1 = sea, 0 = land), ``*_depth.csv``
        (metres; land -999), ``*_georef.json`` (``lon_west``, ``lat_north``,
        ``dlon``, ``dlat``) and ``*SpatialDistribution/Group_<k>.csv``, the
        habitat map of the k-th group of the model. Rows run north to south.
    params : RpathParams
        The model (from :func:`read_ewef`): its living and detritus groups,
        in order, are the maps' groups, and its P/B is what EwE's
        low-capacity gradient uses.
    ecosim_path : str or Path, optional
        The case's Ecosim inputs: the "Advected?" column of its group
        settings is kept in ``advection_enabled`` (it has no effect on a
        run here; ``pypath.io.ewemdb.read_ecospace`` keeps EwE's flag the
        same way).
    cell_length_km : float, optional
        The cells' side in km. Default: the georeference's latitude step,
        to two decimals (1 km for 0.009 degrees). EwE-F's files do not hold
        it.
    dispersal_kmyr : sequence of float, optional
        Dispersal speed of each living and detritus group, km per year.
        Default: EwE's for a new Ecospace group, 300, and 10 for detritus.
        EwE-F's files do not hold them.
    cell_placement : {"ground", "ewe"}
        Where the cells are put (``pypath.io.ewemdb.read_ecospace``). The
        default places them on the ground, which is what the case's own
        georeference describes (its longitude step is the latitude step
        over cos(latitude)); the run is the same either way.
    geometry : bool
        Keep the cells as polygons, for maps (needs geopandas and shapely).

    Returns
    -------
    EcospaceParams
        With a row for each living and detritus group; a run also needs
        the fleets' rows: ``.with_group_rows(scenario.params.NUM_GROUPS)``.
        The grid's ``cell_metadata`` holds each cell's row, column and
        depth.

    Raises
    ------
    FileNotFoundError, ValueError
        When a file is missing, the maps do not have the grid's shape, a
        sea cell has no depth, or a group has no map.
    """
    from pypath.io.ewemdb import (
        _EWE_NULL_VALUE,
        _build_fallback_grid,
        _ewe_habitat_capacity,
        _ewe_movement_rate,
    )
    from pypath.spatial.ecospace_params import EcospaceParams

    folder = Path(path)
    if not folder.is_dir():
        raise FileNotFoundError(f"No EwE-F Ecospace folder at {folder}")
    mask = _read_ewef_map(_one_file(folder, "*_grid.csv")) > 0
    depth = _read_ewef_map(_one_file(folder, "*_depth.csv"))
    with open(_one_file(folder, "*_georef.json"), encoding="utf-8") as fh:
        georef = json.load(fh)
    if depth.shape != mask.shape:
        raise ValueError(
            f"the depth map is {depth.shape}, the grid {mask.shape} (rows, columns)"
        )
    if np.any(depth[mask] <= 0):
        raise ValueError(
            f"{int(np.sum(depth[mask] <= 0))} sea cells of the grid have no depth"
        )
    depth = np.where(mask, depth, 0.0)

    names = [str(g).strip() for g in params.model["Group"]]
    types = np.asarray(params.model["Type"], dtype=float)
    groups = [i for i, t in enumerate(types) if t < 3]  # living and detritus
    n_groups = len(groups)
    maps_dir = _one_file(folder, "*SpatialDistribution")
    capacity_input = np.empty((n_groups,) + mask.shape)
    for k in range(n_groups):
        map_path = maps_dir / f"Group_{k + 1}.csv"
        if not map_path.is_file():
            raise FileNotFoundError(
                f"no habitat map {map_path.name} for group {names[groups[k]]!r} "
                f"in {maps_dir}"
            )
        habitat = _read_ewef_map(map_path)
        if habitat.shape != mask.shape:
            raise ValueError(
                f"{map_path.name} is {habitat.shape}, the grid {mask.shape}"
            )
        capacity_input[k] = habitat

    if cell_length_km is None:
        cell_length_km = round(float(georef["dlat"]) * 111.19, 2)
    detritus = types[groups] == 2
    if dispersal_kmyr is None:
        mvel = np.where(detritus, EWE_DETRITUS_DISPERSAL_KMYR, EWE_DISPERSAL_KMYR)
    else:
        mvel = np.asarray(dispersal_kmyr, dtype=float)
        if mvel.shape != (n_groups,):
            raise ValueError(
                f"dispersal_kmyr needs {n_groups} values, one per living and "
                f"detritus group, not {mvel.shape}"
            )
    pb = np.asarray(params.model["PB"], dtype=float)[groups]
    pb = np.where(np.isfinite(pb) & ~detritus, pb, _EWE_NULL_VALUE)

    grid = _build_fallback_grid(
        mask.shape[0],
        mask.shape[1],
        float(cell_length_km),
        min_lon=float(georef["lon_west"]),
        min_lat=float(georef["lat_north"]),
        depth=depth,
        corner="north_west",
        geometry=geometry,
        placement=cell_placement,
    )
    # the map is the capacity input, as EwE's CapacityCalType 0
    capacity = _ewe_habitat_capacity(
        depth,
        capacity_input,
        np.zeros(n_groups, dtype=int),
        np.ones((n_groups, 1)),
        np.ones((1,) + mask.shape),
        mvel,
        pb,
        float(cell_length_km),
        gradient=True,
        names=[names[i] for i in groups],
    )
    meta = grid.cell_metadata
    rows, cols = meta["row"].to_numpy(), meta["col"].to_numpy()

    advected = np.zeros(n_groups, dtype=bool)
    if ecosim_path is not None:
        nml_path = _find_namelist(ecosim_path)
        info_path = _resolve(
            nml_path, read_ewef_namelist(nml_path).get("GroupInfo_fname")
        )
        if info_path is not None:
            header, table = _read_table(info_path, "Groups")
            column = next(
                (
                    j
                    for j, label in enumerate(header)
                    if label.lower().startswith("advected")
                ),
                None,
            )
            if column is not None:
                where = {names[i]: k for k, i in enumerate(groups)}
                for row in table:
                    k = where.get(row[0].strip())
                    if k is not None and column < len(row):
                        advected[k] = _number(row[column]) == 1

    return EcospaceParams(
        grid=grid,
        habitat_preference=np.ones((n_groups, grid.n_patches)),
        habitat_capacity=capacity[:, rows, cols],
        dispersal_rate=np.array(
            [_ewe_movement_rate(v, float(cell_length_km), False) for v in mvel]
        ),
        advection_enabled=advected,
        gravity_strength=np.zeros(n_groups),
    )


def read_ewef_results(
    path: PathLike, groups: Optional[List[str]] = None
) -> pd.DataFrame:
    """EwE-F's Ecopath result (the ``ep_data`` table of its HDF5 file).

    Returns one row per group with ``Biomass``, ``PB``, ``QB``, ``EE``,
    ``ProdCons``, production, consumption, respiration and the other
    ``ep_data`` fields; -999 becomes NaN. ``groups`` names the rows (EwE-F
    stores none). Needs ``h5py``.
    """
    try:
        import h5py
    except ImportError as e:  # optional dependency
        raise ImportError("read_ewef_results needs h5py (conda install h5py)") from e
    with h5py.File(str(path), "r") as fh:
        table = fh["ep_data"][()]
    df = pd.DataFrame({name: table[name] for name in table.dtype.names})
    df = df.rename(
        columns={
            "biomass": "Biomass",
            "PoB": "PB",
            "QoB": "QB",
            "PoQ": "ProdCons",
            "unass_Q": "Unassim",
        }
    )
    for col in df.columns:
        if df[col].dtype.kind == "f":
            df[col] = df[col].astype(float).where(df[col] > EWEF_MISSING + 0.5)
    if groups is not None:
        if len(groups) != len(df):
            raise ValueError(f"{len(groups)} group names for {len(df)} EwE-F groups")
        df.index = list(groups)
    return df
