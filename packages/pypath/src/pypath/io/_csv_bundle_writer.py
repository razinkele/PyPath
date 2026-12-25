"""CSV bundle writer for EwE export (.ewecsv.zip).

Creates a zip archive containing one CSV per EwE table plus a manifest.json.
This is the cross-platform fallback writer (no Access/pyodbc dependency).
"""

import io
import json
import logging
import os
import tempfile
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from pypath.io._ewe_schema import EWE_TABLES

logger = logging.getLogger(__name__)


class CsvBundleWriter:
    """Write RpathParams to an .ewecsv.zip bundle.

    Parameters
    ----------
    params : RpathParams
        The model parameters to export.
    path : str
        Output file path (should end with .ewecsv.zip).
    scenario_id : int, optional
        Scenario ID for Ecosim/Ecospace tables (default 1).
    """

    def __init__(self, params, path: str, scenario_id: int = 1):
        self._params = params
        self._path = os.path.abspath(path)
        self._scenario_id = scenario_id
        self._tables: Dict[str, pd.DataFrame] = {}
        # Create temp file in same directory for atomic rename
        out_dir = os.path.dirname(self._path)
        fd, self._tmp_path = tempfile.mkstemp(
            suffix=".tmp", dir=out_dir if out_dir else "."
        )
        os.close(fd)

    def write_ecopath(self) -> None:
        """Convert RpathParams to EwE Ecopath table DataFrames."""
        model = self._params.model
        diet = self._params.diet

        # Separate biological groups from fleets
        bio_mask = model["Type"] != 3
        fleet_mask = model["Type"] == 3
        bio_groups = model[bio_mask].reset_index(drop=True)
        fleet_groups = model[fleet_mask].reset_index(drop=True)

        # EwE derives a stanza group's age structure from its life stages'
        # EcopathGroup.vbK (cEcoSimModel.InitStanza): give every stage group
        # its stanza group's K.
        stage_vbk = _stanza_stage_vbk(self._params.stanzas)

        # Diet import: EwE 6 keeps a consumer's imported share of its diet in
        # EcopathGroup.ImpVar, not in EcopathDietComp (cDBDataSource:
        # DC(i, 0) = ImpVar), as read_ewemdb reads it back.
        diet_import: Dict[str, float] = {}
        if "Import" in diet["Group"].tolist():
            imp_row = diet[diet["Group"] == "Import"].iloc[0]
            for col in diet.columns:
                if col != "Group":
                    v = imp_row[col]
                    if pd.notna(v) and float(v) != 0.0:
                        diet_import[str(col)] = float(v)

        # EwE writes -9999 (cCore.NULL_VALUE) for every basic input left for
        # Ecopath to estimate, and read_ewemdb reads it back as such. A NULL
        # would become 0 in the Access template (an input of 0, not unknown).
        def _input(value):
            v = _nan_to_none(value)
            return _EWE_NULL_VALUE if v is None else v

        # --- EcopathGroup ---
        group_rows: List[Dict[str, Any]] = []
        for i, (_, row) in enumerate(bio_groups.iterrows()):
            rpath_type = _group_type(row["Type"])
            group_rows.append(
                {
                    "GroupID": i + 1,
                    "GroupName": row["Group"],
                    "Sequence": i + 1,
                    "Type": rpath_type,
                    "Biomass": _input(row.get("Biomass")),
                    "Area": 1.0,
                    "ProdBiom": _input(row.get("PB")),
                    "ConsBiom": _input(row.get("QB")),
                    "EcoEfficiency": _input(row.get("EE")),
                    "ProdCons": _input(row.get("ProdCons")),
                    "BiomAcc": _nan_to_none(row.get("BioAcc")),
                    "BiomAccRate": _nan_to_none(row.get("BioAccRate")),
                    "Unassim": _nan_to_none(row.get("Unassim")),
                    "DtImports": _nan_to_none(row.get("DetInput")),
                    "Export": None,
                    "Catch": None,
                    "ImpVar": diet_import.get(str(row["Group"])),
                    "NonMarketValue": None,
                    "Respiration": None,
                    "PoolColor": "0",  # hex RGB: EwE parses it (cDBDataSource)
                    "Immigration": _nan_to_none(row.get("Immigration")),
                    "Emigration": _nan_to_none(row.get("Emigration")),
                    "EmigRate": _nan_to_none(row.get("EmigRate")),
                    "Production": None,
                    "vbK": stage_vbk.get(str(row["Group"]).strip()),
                    "OtherMort": None,
                }
            )
        self._tables["EcopathGroup"] = pd.DataFrame(group_rows)

        # --- EcopathFleet ---
        fleet_rows: List[Dict[str, Any]] = []
        for i, (_, row) in enumerate(fleet_groups.iterrows()):
            fleet_rows.append(
                {
                    "FleetID": i + 1,
                    "FleetName": row["Group"],
                    "Sequence": i + 1,
                    "FixedCost": None,
                    "VariableCost": None,
                    "SailingCost": None,
                    "PoolColor": "0",  # hex RGB: EwE parses it (cDBDataSource)
                    "NominalEffort": None,
                }
            )
        self._tables["EcopathFleet"] = pd.DataFrame(fleet_rows)

        # --- EcopathDietComp ---
        # Build group name -> 1-based bio ID mapping
        bio_names = bio_groups["Group"].tolist()
        name_to_id = {name: idx + 1 for idx, name in enumerate(bio_names)}

        # One row per (PredID, PreyID): the diet share and, for a detritus
        # PreyID, the share of PredID's detritus that goes to it
        # (EcopathDietComp.DetritusFate, PredID = source, PreyID = pool).
        diet_cells: Dict[tuple, Dict[str, float]] = {}
        prey_names = diet["Group"].tolist()

        # Predator columns are all columns except "Group"
        pred_cols = [c for c in diet.columns if c != "Group"]

        for pred_col in pred_cols:
            if pred_col not in name_to_id:
                continue  # skip non-bio predators
            pred_id = name_to_id[pred_col]
            for prey_idx, prey_name in enumerate(prey_names):
                val = diet.iloc[prey_idx][pred_col]
                if pd.notna(val) and val != 0:
                    if prey_name == "Import":
                        continue  # written as EcopathGroup.ImpVar above
                    elif prey_name in name_to_id:
                        prey_id = name_to_id[prey_name]
                    else:
                        continue
                    cell = diet_cells.setdefault(
                        (pred_id, prey_id), {"Diet": 0.0, "DetritusFate": 0.0}
                    )
                    cell["Diet"] = float(val)
        det_names = [
            str(g) for g, t in zip(bio_groups["Group"], bio_groups["Type"]) if t == 2
        ]
        for _, grow in bio_groups.iterrows():
            src_id = name_to_id[grow["Group"]]
            for det in det_names:
                if det not in bio_groups.columns:
                    continue
                v = grow.get(det)
                if pd.notna(v) and float(v) != 0.0:
                    cell = diet_cells.setdefault(
                        (src_id, name_to_id[det]), {"Diet": 0.0, "DetritusFate": 0.0}
                    )
                    cell["DetritusFate"] = float(v)
        self._tables["EcopathDietComp"] = pd.DataFrame(
            [
                {"PredID": k[0], "PreyID": k[1], **v}
                for k, v in sorted(diet_cells.items())
            ],
            columns=["PredID", "PreyID", "Diet", "DetritusFate"],
        )

        # --- EcopathDiscardFate: each fleet's discards by detritus pool ---
        discard_rows: List[Dict[str, Any]] = []
        for fi, (_, frow) in enumerate(fleet_groups.iterrows()):
            for det in det_names:
                v = frow.get(det)
                if det in fleet_groups.columns and pd.notna(v):
                    discard_rows.append(
                        {
                            "GroupID": name_to_id[det],
                            "FleetID": fi + 1,
                            "DiscardFate": float(v),
                        }
                    )
        if discard_rows:
            self._tables["EcopathDiscardFate"] = pd.DataFrame(discard_rows)

        # --- EcopathCatch ---
        catch_rows: List[Dict[str, Any]] = []
        for fi, (_, frow) in enumerate(fleet_groups.iterrows()):
            fleet_name = frow["Group"]
            # PyPath's own convention (Rpath's): landings in the fleet's
            # column, discards in "<fleet>.disc"; "Landings.<fleet>" and
            # "Discards.<fleet>" are read too.
            land_col = f"Landings.{fleet_name}"
            disc_col = f"Discards.{fleet_name}"
            if land_col not in model.columns and fleet_name in model.columns:
                land_col = fleet_name
            if disc_col not in model.columns and f"{fleet_name}.disc" in model.columns:
                disc_col = f"{fleet_name}.disc"
            has_land = land_col in model.columns
            has_disc = disc_col in model.columns
            if has_land or has_disc:
                for gi, (_, grow) in enumerate(bio_groups.iterrows()):
                    landing = 0.0
                    discard = 0.0
                    if has_land:
                        v = grow.get(land_col)
                        landing = float(v) if pd.notna(v) else 0.0
                    if has_disc:
                        v = grow.get(disc_col)
                        discard = float(v) if pd.notna(v) else 0.0
                    if landing > 0 or discard > 0:
                        catch_rows.append(
                            {
                                "FleetID": fi + 1,
                                "GroupID": gi + 1,
                                "Landing": landing,
                                "Discards": discard,
                                # PyPath's discards are the ones that die
                                # (read_ewemdb keeps Discards x mortality).
                                # Empty, the cell is 0 in a native database:
                                # every discard survives.
                                "DiscardMortality": 1.0,
                                "Price": None,
                            }
                        )
        if catch_rows:
            self._tables["EcopathCatch"] = pd.DataFrame(catch_rows)

        # --- Stanza / StanzaLifeStage ---
        stanza_rows, ls_rows = _stanza_tables(self._params.stanzas, name_to_id)
        if stanza_rows:
            self._tables["Stanza"] = pd.DataFrame(stanza_rows)
        if ls_rows:
            self._tables["StanzaLifeStage"] = pd.DataFrame(ls_rows)

        # --- EcopathModel ---
        self._tables["EcopathModel"] = pd.DataFrame(
            [
                {
                    "ModelID": self._scenario_id,
                    "Name": "PyPath Export",
                    "Description": f"Exported by PyPath on "
                    f"{datetime.now(tz=timezone.utc).strftime('%Y-%m-%d')}",
                    "Author": "",
                    "Contact": "",
                    "LastSaved": (
                        datetime.now(tz=timezone.utc)
                        - datetime(1899, 12, 30, tzinfo=timezone.utc)
                    ).total_seconds()
                    / 86400.0,
                    "NumDigits": 5,
                    "GroupDigits": 5,
                    "Area": 1.0,
                    "FirstYear": 1,
                    "NumYears": 1,
                    "StepsPerYear": 12,
                    "UnitCurrency": 0,  # 0=default metric (t/km^2)
                    "UnitTime": 0,  # 0=default (year)
                    "UnitMonetary": "",
                    "LastSavedVersion": "6.6",
                    "Country": "",
                    "EcosystemType": "",
                }
            ]
        )

    def write_ecosim(self, scenarios=None) -> None:
        """Convert RsimScenario objects to EwE Ecosim table DataFrames.

        Parameters
        ----------
        scenarios : list of RsimScenario, optional
            Ecosim scenarios to export. If None, no Ecosim tables written.
        """
        if not scenarios:
            return

        scen_rows = []
        group_info_rows = []
        fleet_info_rows = []
        fish_rate_rows = []
        shape_rows = []
        shape_time_rows = []
        forcing_matrix_rows = []
        shape_id_counter = 1

        for si, scen in enumerate(scenarios):
            scen_id = si + 1
            p = scen.params if hasattr(scen, "params") else None

            # Determine num_years from forcing shape
            num_months = 0
            if hasattr(scen, "forcing") and hasattr(scen.forcing, "ForcedBio"):
                num_months = scen.forcing.ForcedBio.shape[0]
            num_years = max(num_months // 12, 1)

            scen_rows.append(
                {
                    "ScenarioID": scen_id,
                    "ScenarioName": getattr(scen, "eco_name", "")
                    or f"Scenario {scen_id}",
                    "Description": "Exported from PyPath",
                    "Author": "",
                    "Contact": "",
                    # a date, as EcopathModel.LastSaved (the template's column
                    # is numeric; an empty string is a type mismatch)
                    "LastSaved": (
                        datetime.now(tz=timezone.utc)
                        - datetime(1899, 12, 30, tzinfo=timezone.utc)
                    ).total_seconds()
                    / 86400.0,
                    "TotalTime": float(num_years),
                    "StepSize": 1.0 / 12.0,
                    "EquilibriumStepSize": 1.0,
                    "SystemRecovery": 0.0,
                    "Discount": 0.0,
                    "ForagingTimeLowerLimit": float(
                        getattr(p, "ForagingTimeLowerLimit", 0.01)
                    )
                    if p is not None
                    else 0.01,
                }
            )

            if p is None:
                continue

            # --- EcosimScenarioGroup: group-level Ecosim settings ---
            # The living and detritus groups only: Ecosim's own arrays put the
            # fleets after them, and EcopathGroup has no rows for fleets.
            n_groups = getattr(p, "NUM_LIVING", 0) + getattr(p, "NUM_DEAD", 0) + 1

            def _group_value(attr, gi, default):
                arr = getattr(p, attr, None)
                if arr is None or gi >= len(arr) or not np.isfinite(arr[gi]):
                    return default
                return float(arr[gi])

            # Producers' maximum relative P/B is held as their link's
            # vulnerability VV = PBmaxs / (PBmaxs - 1) (rsim_scenario).
            pb_maxs = {}
            for lk in range(1, len(getattr(p, "PreyFrom", []))):
                if int(p.PreyFrom[lk]) == 0:
                    vv = float(p.VV[lk])
                    pb_maxs[int(p.PreyTo[lk])] = (
                        vv / (vv - 1.0) if 1.0 < vv < 1e9 else 1.0
                    )

            for gi in range(1, n_groups):  # skip Outside (0)
                group_info_rows.append(
                    {
                        "ScenarioID": scen_id,
                        "EcopathGroupID": gi,
                        "GroupID": gi,
                        "Pbmaxs": pb_maxs.get(gi, 2.0),
                        "FtimeMax": _group_value("FtimeMax", gi, 2.0),
                        "FtimeAdjust": _group_value("FtimeAdj", gi, 0.0),
                        "MoPred": _group_value("MoPred", gi, 0.0),
                        "SwitchPower": _group_value("SwitchPower", gi, 0.0),
                    }
                )

            # --- EcosimScenarioFleet: one row per fleet ---
            # EwE reads every fleet's row when it loads a scenario and fails
            # without it (cDBDataSource). FishRateShapeID 0: EwE creates the
            # fleet's effort shape itself, at 1. The other values are EwE's
            # defaults for a new fleet (ReadSafe defaults in cDBDataSource).
            first_fleet = n_groups  # in spname, after Outside and the groups
            for fi in range(1, int(getattr(p, "NUM_GEARS", 0) or 0) + 1):
                # --- Fishing effort (EcosimShapeFishRate) ---
                # A forced effort is a shape of its own: the monthly values
                # in zScale, a row of EcosimShape that says what it is, and
                # its id on the fleet's row (cDBDataSource.LoadEcosimFleets,
                # LoadFishingRateShape).
                effort_shape_id = 0
                series = _forced_effort(scen, fi)
                if series is not None:
                    effort_shape_id = shape_id_counter
                    shape_id_counter += 1
                    shape_rows.append(
                        {
                            "ShapeID": effort_shape_id,
                            "ShapeType": _SHAPE_FISHING_EFFORT,
                            "IsSeasonal": False,
                        }
                    )
                    names = getattr(p, "spname", [])
                    fish_rate_rows.append(
                        {
                            "ShapeID": effort_shape_id,
                            "zScale": " ".join(str(float(v)) for v in series),
                            "Title": (
                                str(names[first_fleet + fi - 1])
                                if first_fleet + fi - 1 < len(names)
                                else f"Fleet {fi}"
                            ),
                        }
                    )
                fleet_info_rows.append(
                    {
                        "ScenarioID": scen_id,
                        "EcopathFleetID": fi,
                        "FleetID": fi,
                        "FishRateShapeID": effort_shape_id,
                        "Epower": 3.0,
                        "PCapBase": 0.5,
                        "CapDepreciate": 0.06,
                        "CapBaseGrowth": 0.2,
                        "EffortConversionFactor": 1.0,
                        "MaxEffort": _EWE_NULL_VALUE,
                        "QuotaType": 0,
                    }
                )

            # --- EcosimScenarioForcingMatrix: per-link vulnerabilities ---
            if hasattr(p, "PreyFrom") and hasattr(p, "VV"):
                for link_idx in range(1, len(p.PreyFrom)):
                    # link 0 is a placeholder; links from group 0 are primary
                    # production and import, written as Pbmaxs above
                    if int(p.PreyFrom[link_idx]) < 1:
                        continue
                    forcing_matrix_rows.append(
                        {
                            "ScenarioID": scen_id,
                            "PredID": int(p.PreyTo[link_idx]),
                            "PreyID": int(p.PreyFrom[link_idx]),
                            "vulnerability": float(p.VV[link_idx]),
                        }
                    )

            # --- Environmental forcing (EcosimShape + EcosimShapeTime) ---
            forcing_stubs = 0
            if hasattr(scen, "forcing") and hasattr(scen.forcing, "ForcedBio"):
                # ForcedBio is (months, groups); a value > 0 forces the
                # group's biomass, anything else (-1, 0) leaves it free
                forced = np.asarray(scen.forcing.ForcedBio)
                for gi in range(1, forced.shape[1] if forced.ndim == 2 else 0):
                    col = forced[:, gi]
                    if np.any(col > 0):
                        sid = shape_id_counter
                        shape_id_counter += 1
                        forcing_stubs += 1
                        shape_rows.append(
                            {
                                "ShapeID": sid,
                                "ShapeType": 0,
                                "IsSeasonal": False,
                            }
                        )
                        shape_time_rows.append(
                            {
                                "ShapeID": sid,
                                "zScale": 1.0,
                                "Title": f"BioForcing_Group{gi}",
                                "zMaxScale": 1.0,
                                "FunctionType": 0,
                                "ApplicationType": 0,
                                "FunctionParams": "",
                            }
                        )
                if forcing_stubs:
                    logger.warning(
                        "Forcing time series values cannot be fully "
                        "serialized in EwE 6.6+ format (requires "
                        "EcosimTimeSeries* tables, not yet implemented). "
                        "Shape metadata exported; per-timestep values "
                        "are omitted."
                    )

            left_out = _forcing_not_exported(scen)
            if left_out:
                logger.warning(
                    "Scenario %d: %s not exported. Of a scenario's forcing "
                    "only the fishing effort is written with it: forced "
                    "fishing mortality and catch are time series in EwE "
                    "(pass them as timeseries=) and the others are forcing "
                    "functions. The exported scenario runs without them.",
                    scen_id,
                    ", ".join(left_out) + (" is" if len(left_out) == 1 else " are"),
                )

        self._tables["EcosimScenario"] = pd.DataFrame(scen_rows)
        if fleet_info_rows:
            self._tables["EcosimScenarioFleet"] = pd.DataFrame(fleet_info_rows)
        if group_info_rows:
            self._tables["EcosimScenarioGroup"] = pd.DataFrame(group_info_rows)
        if forcing_matrix_rows:
            self._tables["EcosimScenarioForcingMatrix"] = pd.DataFrame(
                forcing_matrix_rows
            )
        if fish_rate_rows:
            self._tables["EcosimShapeFishRate"] = pd.DataFrame(fish_rate_rows)
        if shape_rows:
            self._tables["EcosimShape"] = pd.DataFrame(shape_rows)
        if shape_time_rows:
            self._tables["EcosimShapeTime"] = pd.DataFrame(shape_time_rows)

        logger.info(
            "write_ecosim: %d scenarios, %d group info rows, %d link rows",
            len(scen_rows),
            len(group_info_rows),
            len(forcing_matrix_rows),
        )

    def write_ecospace(self, ecospace=None) -> None:
        """Convert EcospaceParams to EwE Ecospace table DataFrames.

        Parameters
        ----------
        ecospace : EcospaceParams, optional
            Ecospace spatial parameters to export.
        """
        if ecospace is None:
            return

        # Unwrap EcospaceReadResult -> EcospaceParams for base table logic
        eco = ecospace.ecospace if hasattr(ecospace, "ecospace") else ecospace
        sid = self._scenario_id
        grid = eco.grid if hasattr(eco, "grid") else None

        if grid is not None:
            self._tables["EcospaceScenario"] = pd.DataFrame(
                [
                    {
                        "ScenarioID": sid,
                        "ScenarioName": "PyPath Ecospace",
                        "Description": "",
                        "Inrow": getattr(grid, "n_rows", 0),
                        "Incol": getattr(grid, "n_cols", 0),
                        "CellLength": getattr(grid, "cell_size", 1.0),
                        "CellSize": getattr(grid, "cell_size", 1.0),
                        "MinLat": getattr(grid, "origin_lat", 0.0),
                        "MinLon": getattr(grid, "origin_lon", 0.0),
                        # EwE's stanza model: 2 NewMultiStanza, 0 the old one
                        "ModelType": (
                            2 if getattr(eco, "new_multi_stanza", True) else 0
                        ),
                    }
                ]
            )

        if hasattr(eco, "dispersal_rate"):
            from pypath.io.ewemdb import _ewe_mvel_from_rate

            # dispersal_rate is EwE's Mrate (read_ecospace): store the Mvel
            # that reads back as it with the CellLength written above (the
            # reader's default 1 without an EcospaceScenario row), not
            # migratory.
            cell_length = (
                float(getattr(grid, "cell_size", 1.0)) if grid is not None else 1.0
            )
            group_rows = []
            for gi in range(len(eco.dispersal_rate)):
                group_rows.append(
                    {
                        "ScenarioID": sid,
                        "GroupID": gi + 1,
                        "EcopathGroupID": gi + 1,
                        "Mvel": _ewe_mvel_from_rate(
                            float(eco.dispersal_rate[gi]), cell_length, False
                        ),
                        "RelMoveBad": 2.0,
                        "RelVulBad": 2.0,
                        "IsAdvected": bool(eco.advection_enabled[gi])
                        if hasattr(eco, "advection_enabled")
                        else False,
                        "IsMigratory": False,
                        "BarrierAvoidanceWeight": 0.0,
                    }
                )
            self._tables["EcospaceScenarioGroup"] = pd.DataFrame(group_rows)

        # Write habitat tables (structured conversion)
        habitat_types = getattr(ecospace, "habitat_types", None)
        if habitat_types:
            hab_rows = []
            for hid_0based, name in habitat_types.items():
                hab_rows.append(
                    {
                        "ScenarioID": sid,
                        "HabitatID": hid_0based + 1,  # 0-based -> 1-based
                        "HabitatName": name,
                        "Sequence": hid_0based + 1,
                        "HabitatMap": None,
                    }
                )
            self._tables["EcospaceScenarioHabitat"] = pd.DataFrame(hab_rows)

        # Write group-habitat preferences (structured conversion)
        if habitat_types and hasattr(eco, "habitat_preference"):
            gh_rows = []
            n_groups = eco.habitat_preference.shape[0]
            for gi in range(n_groups):
                for hid_0based in habitat_types:
                    gh_rows.append(
                        {
                            "ScenarioID": sid,
                            "GroupID": gi + 1,  # 0-based -> 1-based
                            "HabitatID": hid_0based + 1,  # 0-based -> 1-based
                            "Preference": 1.0,
                        }
                    )
            if gh_rows:
                self._tables["EcospaceScenarioGroupHabitat"] = pd.DataFrame(gh_rows)

        # Write DataFrame passthrough tables
        _df_fields = {
            "fleet_info": "EcospaceScenarioFleet",
            "capacity_drivers": "EcospaceScenarioCapacityDrivers",
            "driver_layers": "EcospaceScenarioDriverLayer",
            "migration_maps": "EcospaceScenarioGroupMigration",
            "monthly_maps": "EcospaceScenarioMonth",
            "weight_layers": "EcospaceScenarioWeightLayer",
            "data_connections": "EcospaceScenarioDataConnection",
            "disabled_connections": "EcospaceScenarioDataConnectionDisabled",
            "disabled_drivers": "EcospaceScenarioDriverDisabled",
            "habitat_fishery": "EcospaceScenarioHabitatFishery",
        }
        for attr_name, table_name in _df_fields.items():
            df = getattr(ecospace, attr_name, None)
            if df is not None and len(df) > 0:
                self._tables[table_name] = df

        logger.info("write_ecospace: spatial data written")

    def write_mpa(self, mpa_config=None) -> None:
        """Write protected-area zones, for ``read_mpa_config`` to read back.

        The tables have the names of EwE's and columns of PyPath's own: a
        zone is patches of a grid of PyPath's, which EwE's map of cells
        cannot hold. EwE does not read them.

        Parameters
        ----------
        mpa_config : MPAConfig, optional
            MPA zone configuration to export.
        """
        if mpa_config is None:
            return
        zones = getattr(mpa_config, "zones", [])
        if not zones:
            return

        sid = self._scenario_id

        mpa_rows = []
        fishery_rows = []
        for seq, zone in enumerate(zones, start=1):
            months = getattr(zone, "active_months", None)
            mpa_rows.append(
                {
                    "ScenarioID": sid,
                    "MPAID": zone.mpa_id,
                    "Sequence": seq,
                    "MPAname": zone.name,
                    "StartMonth": int(zone.start_month),
                    "EndMonth": zone.end_month,
                    # the months of the year the zone is in force: 1
                    "ActiveMonths": (
                        None
                        if months is None
                        else "".join("1" if flag else "0" for flag in months)
                    ),
                    "Patches": " ".join(str(int(p)) for p in zone.patches),
                    "CapacityBonus": float(zone.capacity_bonus),
                    # excluded_fleets None: closed to every fleet
                    "NoTake": zone.excluded_fleets is None,
                }
            )
            for fleet_idx in zone.excluded_fleets or []:
                fishery_rows.append(
                    {
                        "ScenarioID": sid,
                        "MPAID": zone.mpa_id,
                        "FleetID": fleet_idx + 1,  # 0-based -> 1-based
                        "Excluded": True,
                    }
                )

        self._tables["EcospaceScenarioMPA"] = pd.DataFrame(mpa_rows)
        if fishery_rows:
            self._tables["EcospaceScenarioMPAFishery"] = pd.DataFrame(fishery_rows)

        logger.info(
            "write_mpa: %d zones, %d fleet exclusions",
            len(mpa_rows),
            len(fishery_rows),
        )

    def write_timeseries(self, timeseries=None) -> None:
        """Write time series tables to the CSV bundle."""
        if timeseries is None or not timeseries.series:
            return

        meta_rows = []
        for s in timeseries.series:
            meta_rows.append(
                {
                    "TimeSeriesID": s.series_id,
                    "ScenarioID": self._scenario_id,
                    "Name": s.name,
                    "DatType": s.dat_type,
                    "GroupID": (s.group_idx + 1) if s.group_idx is not None else 0,
                    "FleetID": (s.fleet_idx + 1) if s.fleet_idx is not None else 0,
                    "DatasetID": s.dataset_id,
                    # The series' weight in EwE's sum of squares (Single)
                    "WtType": float(s.weight),
                    "PoolColor": 0,
                }
            )
        self._tables["EcosimTimeSeries"] = pd.DataFrame(meta_rows)

        val_rows = []
        for s in timeseries.series:
            for t, v in enumerate(s.values):
                if not np.isnan(v):
                    val_rows.append(
                        {
                            "TimeSeriesID": s.series_id,
                            "ScenarioID": self._scenario_id,
                            "TimeStep": t + 1,
                            "Value": v,
                        }
                    )
        if val_rows:
            self._tables["EcosimTimeSeriesValues"] = pd.DataFrame(val_rows)

        dataset_ids = {s.dataset_id for s in timeseries.series}
        ds_rows = [
            {
                "DatasetID": did,
                "ScenarioID": self._scenario_id,
                "DatasourceName": f"Dataset_{did}",
                "Enabled": True,
                # EwE eTSDataSetInterval: 0 annual, 1 time step
                "DataInterval": int(
                    getattr(timeseries, "interval", "annual") == "timestep"
                ),
            }
            for did in sorted(dataset_ids)
        ]
        self._tables["EcosimTimeSeriesDataset"] = pd.DataFrame(ds_rows)

        # Write empty season table so EwE 6 finds the expected table
        self._tables["EcosimTimeSeriesSeason"] = pd.DataFrame(
            columns=["TimeSeriesID", "ScenarioID", "Season", "Value"]
        )

    def write_mediation(self, collection) -> None:
        """Write a mediation collection, for ``read_mediation`` to read back.

        The tables have the names of EwE's mediation tables and columns of
        PyPath's own; EwE does not read them. A shape is written as up to
        nine values at even steps of the mediator's relative biomass from
        0 to 2 (the shapes ``make_positive_shape`` and its kin make); a
        group or a fleet is named by its place in the model, from 1.

        Parameters
        ----------
        collection : MediationCollection
            The mediation collection to write.

        Raises
        ------
        ValueError
            For a shape with more than nine points, or with points at other
            values of the relative biomass: the tables cannot hold it.
        """
        if collection is None:
            return

        # Write shapes table
        shape_rows = []
        for shape in collection.shapes:
            n_points = len(shape.y_points)
            x = np.asarray(shape.x_points, dtype=float)
            if n_points > 9 or not (
                len(x) == n_points and np.allclose(x, np.linspace(0.0, 2.0, n_points))
            ):
                raise ValueError(
                    f"Mediation shape {shape.shape_id} ({shape.name!r}) cannot "
                    "be exported: a shape is written as up to nine values at "
                    "even steps of the relative biomass from 0 to 2, and this "
                    f"one has {n_points} points"
                    + (f" from {x.min():g} to {x.max():g}" if len(x) else "")
                )
            row = {
                "ShapeID": shape.shape_id,
                "Title": shape.name,
                "nPoints": n_points,
            }
            # Fill the nine YY columns
            for i in range(9):
                if i < len(shape.y_points):
                    row[f"YY{i + 1}"] = float(shape.y_points[i])
                else:
                    row[f"YY{i + 1}"] = 1.0
            shape_rows.append(row)
        self._tables["EcosimShapeMediation"] = pd.DataFrame(shape_rows)

        # Write group links
        group_rows = []
        for link in collection.group_links:
            group_rows.append(
                {
                    "ScenarioID": 1,
                    "ShapeID": link.shape_id,
                    "GroupID": link.mediator_idx + 1,  # 0-based to 1-based
                    "PredID": link.pred_idx + 1,
                    "PreyID": link.prey_idx + 1,
                    "AppliedWeight": link.weight,
                }
            )
        self._tables["EcosimScenarioshapeMedWeightsGroup"] = pd.DataFrame(group_rows)

        # Write fleet links
        fleet_rows = []
        for link in collection.fleet_links:
            fleet_rows.append(
                {
                    "ScenarioID": 1,
                    "ShapeID": link.shape_id,
                    "GroupID": link.mediator_idx + 1,
                    "FleetID": link.fleet_idx + 1,
                    "AppliedWeight": link.weight,
                }
            )
        self._tables["EcosimScenarioShapeMedWeightsFleet"] = pd.DataFrame(fleet_rows)

        # Write landings links
        landing_rows = []
        for link in collection.landing_links:
            landing_rows.append(
                {
                    "ScenarioID": 1,
                    "ShapeID": link.shape_id,
                    "GroupID": link.mediator_idx + 1,
                    "LandedGroupID": link.landing_group_idx + 1,
                    "FleetID": link.landing_fleet_idx + 1,
                    "AppliedWeight": link.weight,
                }
            )
        self._tables["EcosimScenarioshapeMedWeightsLandings"] = pd.DataFrame(
            landing_rows
        )

    def write_taxonomy(self, taxonomy=None) -> None:
        """Write taxonomy tables to the CSV bundle."""
        if taxonomy is None:
            return

        from pypath.io.ewemdb import (
            _TAXON_EXTERNAL_KEYS,
            _TAXON_METADATA,
            _TAXON_TRAITS,
            _none_to_sentinel,
        )

        taxon_schema = EWE_TABLES["EcopathTaxon"]
        key_to_col = {v: k for k, v in _TAXON_EXTERNAL_KEYS.items()}
        trait_to_col = {v: k for k, v in _TAXON_TRAITS.items()}
        meta_to_col = {v: k for k, v in _TAXON_METADATA.items()}

        # Build EcopathTaxon rows
        taxon_rows = []
        for t in taxonomy.taxa:
            row = {
                "TaxonID": t.taxon_id,
                "GenusName": t.taxonomy.get("genus_name", ""),
                "SpeciesName": t.taxonomy.get("species_name", ""),
                "ClassName": t.taxonomy.get("class_name", ""),
                "OrderName": t.taxonomy.get("order_name", ""),
                "FamilyName": t.taxonomy.get("family_name", ""),
                "CommonName": t.common_name,
                "SourceName": t.source_name,
                "SourceKey": t.source_key,
            }
            for key, col in key_to_col.items():
                val = t.external_keys.get(key)
                sql_type = taxon_schema.get(col, "INTEGER")
                row[col] = _none_to_sentinel(val, sql_type)

            for key, col in trait_to_col.items():
                val = t.traits.get(key)
                row[col] = _none_to_sentinel(val, "DOUBLE")

            for key, col in meta_to_col.items():
                val = t.metadata.get(key)
                sql_type = taxon_schema.get(col, "INTEGER")
                row[col] = _none_to_sentinel(val, sql_type)

            taxon_rows.append(row)

        self._tables["EcopathTaxon"] = (
            pd.DataFrame(
                taxon_rows,
                columns=list(taxon_schema.keys()),
            )
            if taxon_rows
            else pd.DataFrame(columns=list(taxon_schema.keys()))
        )

        self._tables["EcopathGroupTaxon"] = taxonomy.group_assignments.copy()
        self._tables["EcopathStanzaTaxon"] = taxonomy.stanza_assignments.copy()

    def write_value_chain(self, value_chain=None) -> None:
        """Write value chain economics tables to the CSV bundle."""
        if value_chain is None:
            return

        from pypath.io.ewemdb import _VALUE_CHAIN_TABLES

        for attr_name, table_name in _VALUE_CHAIN_TABLES.items():
            df = getattr(value_chain, attr_name, None)
            if df is not None and len(df) > 0:
                self._tables[table_name] = df

    def close(self) -> None:
        """Write all tables to a zip file, then atomically rename to final path."""
        manifest = {
            "ewe_version": "6.6",
            "pypath_export": True,
            "tables": list(self._tables.keys()),
            "created": datetime.now(tz=timezone.utc).isoformat(),
        }

        try:
            with zipfile.ZipFile(
                self._tmp_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                # Write manifest
                zf.writestr("manifest.json", json.dumps(manifest, indent=2))

                # Write each table as CSV
                for table_name, df in self._tables.items():
                    buf = io.StringIO()
                    df.to_csv(buf, index=False)
                    zf.writestr(f"{table_name}.csv", buf.getvalue())

            # Atomic replace
            os.replace(self._tmp_path, self._path)
        except Exception:
            # Clean up temp file on error
            if os.path.exists(self._tmp_path):
                os.unlink(self._tmp_path)
            raise


_EWE_NULL_VALUE = -9999.0  # cCore.NULL_VALUE: an input left for Ecopath
_SHAPE_FISHING_EFFORT = 11  # eDataTypes.FishingEffort, as EcosimShape.ShapeType


# The scenario's forcing an export does not write, with the value that means
# "not forced" (ForcedBio has its own message above; the effort is written)
_FORCING_NOT_EXPORTED = (
    ("fishing", "ForcedFRate", 0.0),
    ("fishing", "ForcedCatch", 0.0),
    ("forcing", "ForcedPrey", 1.0),
    ("forcing", "ForcedMort", 1.0),
    ("forcing", "ForcedRecs", 1.0),
    ("forcing", "ForcedSearch", 1.0),
    ("forcing", "ForcedActresp", 1.0),
    ("forcing", "ForcedMigrate", 0.0),
    ("forcing", "ForcedSearchLink", 1.0),
    ("forcing", "ForcedVulLink", 1.0),
    ("forcing", "ForcedImmig", 1.0),
)


def _forcing_not_exported(scenario: Any) -> List[str]:
    """The names of the scenario's forcing arrays that force something."""
    names = []
    for holder, name, idle in _FORCING_NOT_EXPORTED:
        values = getattr(getattr(scenario, holder, None), name, None)
        if values is None:
            continue
        values = np.asarray(values, dtype=float)
        if values.size and not np.all(np.nan_to_num(values, nan=idle) == idle):
            names.append(name)
    return names


def _forced_effort(scenario: Any, fleet: int):
    """A fleet's monthly effort where the scenario forces it, else None.

    ``ForcedEffort`` has a row per month and, after the "Outside" column 0,
    a column per fleet. Effort that stays at 1 is no forcing: EwE makes that
    shape itself when it loads the scenario.
    """
    effort = getattr(getattr(scenario, "fishing", None), "ForcedEffort", None)
    if effort is None:
        return None
    effort = np.asarray(effort, dtype=float)
    if effort.ndim != 2 or fleet >= effort.shape[1]:
        return None
    series = effort[:, fleet]
    if np.all(np.abs(series - 1.0) <= 1e-9):
        return None
    return series


def _group_type(value) -> "int | float":
    """EcopathGroup.Type: 0, 1 or 2, or a mixotroph's share of primary
    production in between (a real number in EwE's own database)."""
    if pd.isna(value):
        return 0
    number = float(value)
    return int(number) if number.is_integer() else number


def _nan_to_none(value):
    """Convert NaN/None to None for clean CSV output."""
    if value is None:
        return None
    try:
        if np.isnan(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _first_of(row: Any, names: tuple, default: Any = None) -> Any:
    """The first of ``names`` present and not missing in ``row``."""
    for name in names:
        value = row.get(name) if hasattr(row, "get") else None
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            return value
    return default


def _stanza_frames(stanzas: Any):
    """(stgroups, stindiv) DataFrames of RpathParams.stanzas, or (None, None)."""
    stg = getattr(stanzas, "stgroups", None)
    sti = getattr(stanzas, "stindiv", None)
    if not isinstance(stg, pd.DataFrame) or len(stg) == 0:
        return None, None
    if not isinstance(sti, pd.DataFrame) or len(sti) == 0:
        return stg, None
    return stg, sti


def _stage_order(sti: pd.DataFrame) -> pd.DataFrame:
    """stindiv with a 1-based ``_seq`` within each stanza group."""
    sti = sti.copy()
    sti["_group"] = pd.to_numeric(sti.get("StGroupNum", 1), errors="coerce").fillna(1)
    if "StanzaNum" in sti.columns:
        sti["_seq"] = pd.to_numeric(sti["StanzaNum"], errors="coerce")
    else:
        sti["_seq"] = np.nan
    first = pd.to_numeric(sti.get("First", 0), errors="coerce").fillna(0)
    missing = sti["_seq"].isna() | (sti["_seq"] <= 0)
    if missing.any():
        rank = first.groupby(sti["_group"]).rank(method="first")
        sti.loc[missing, "_seq"] = rank[missing]
    sti["_seq"] = sti["_seq"].astype(int)
    return sti.sort_values(["_group", "_seq"])


def _stanza_stage_vbk(stanzas: Any) -> Dict[str, float]:
    """Life-stage group name -> its stanza group's VBGF K."""
    stg, sti = _stanza_frames(stanzas)
    if stg is None or sti is None:
        return {}
    k_of = {}
    for _, row in stg.iterrows():
        k = _first_of(row, ("VBGF_Ksp", "vbgf_ksp"))
        gid = _first_of(row, ("StGroupNum", "stanza_group_num"))
        if k is not None and gid is not None:
            k_of[int(gid)] = float(k)
    out = {}
    for _, row in sti.iterrows():
        gid = _first_of(row, ("StGroupNum", "stanza_group_num"))
        name = _first_of(row, ("Group", "group_name", "GroupName"))
        if gid is not None and name is not None and int(gid) in k_of:
            out[str(name).strip()] = k_of[int(gid)]
    return out


def _flagged_stage(stages: pd.DataFrame, column: str) -> int:
    """Sequence of the stage whose ``column`` is true, or 0 (EwE: unset)."""
    if column not in stages.columns:
        return 0
    flags = stages[column].map(
        lambda v: str(v).strip().lower() in ("true", "1", "1.0", "yes")
    )
    hits = stages.loc[flags, "_seq"]
    return int(hits.iloc[0]) if len(hits) else 0


def _stanza_tables(stanzas: Any, name_to_id: Dict[str, int]):
    """EwE Stanza and StanzaLifeStage rows from RpathParams.stanzas, so that
    the EwE reader gets the same stanza tables back: the stanza ID, name,
    leading life stages (biomass and consumption), maturity weight,
    recruitment power, BABsplit, fixed fecundity, linked recruitment, and
    each stage's sequence within its group, start age, Z, VBGF K and
    SpawnProp (EwE's default 1). EggAtSpawn is written as EwE's default
    (it has no effect on the model)."""
    stg, sti = _stanza_frames(stanzas)
    if stg is None:
        return [], []
    ids = {str(k).strip(): v for k, v in name_to_id.items()}
    stages = _stage_order(sti) if sti is not None else None
    stanza_rows, ls_rows = [], []
    for i, (_, row) in enumerate(stg.iterrows()):
        sid = int(_first_of(row, ("StGroupNum", "stanza_group_num"), i + 1))
        mine = stages[stages["_group"] == sid] if stages is not None else None
        leading = _flagged_stage(mine, "Leading") if mine is not None else 0
        leading_cb = (
            _flagged_stage(mine, "LeadingCB") if mine is not None else 0
        ) or leading
        stanza_rows.append(
            {
                "StanzaID": sid,
                "StanzaName": _first_of(
                    row,
                    ("StanzaGroup", "StGroupName", "StanzaName", "Name"),
                    f"Stanza{sid}",
                ),
                "HatchCode": 0,
                "BABsplit": float(_first_of(row, ("BAB", "BABsplit", "bab"), 0.0)),
                "WmatWinf": _nan_to_none(_first_of(row, ("Wmat", "WmatWinf", "wmat"))),
                "RecPower": _nan_to_none(_first_of(row, ("RecPower", "rec_power"))),
                "FixedFecundity": int(
                    str(_first_of(row, ("FixedFecundity",), 0)).strip().lower()
                    in ("true", "1", "1.0")
                ),
                "LeadingLifeStage": leading,
                "EggAtSpawn": 1,
                "LeadingCB": leading_cb,
                "RecStanza": int(float(_first_of(row, ("RecStanza",), 0))),
            }
        )
        if mine is None:
            continue
        k = _first_of(row, ("VBGF_Ksp", "vbgf_ksp"))
        for _, stage in mine.iterrows():
            name = str(_first_of(stage, ("Group", "GroupName"), "")).strip()
            ls_rows.append(
                {
                    "GroupID": ids.get(name, 0),
                    "StanzaID": sid,
                    "Sequence": int(stage["_seq"]),
                    "AgeStart": int(float(_first_of(stage, ("First", "AgeStart"), 0))),
                    "Mortality": float(_first_of(stage, ("Z", "Mortality"), 0.0)),
                    "vbK": float(k) if k is not None else 0.0,
                    "SpawnProp": float(_first_of(stage, ("SpawnProp",), 1.0)),
                }
            )
    return stanza_rows, ls_rows
