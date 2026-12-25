"""EwE time series data structures and driver application.

Provides data classes for observed and forced time series used in Ecosim
calibration and scenario forcing.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from pypath.core.ecosim import RsimScenario

# --- DatType constants (EwE 6 standard codes) ---
# EwE6 eTimeSeriesType (CoreEnumerators.vb)
DATTYPE_REL_BIOMASS = 0
DATTYPE_ABS_BIOMASS = 1
DATTYPE_FORCED_BIOMASS = -1
DATTYPE_TIME_FORCING = 2
DATTYPE_EFFORT = 3
DATTYPE_FISHING_MORTALITY = 4
DATTYPE_TOTAL_MORTALITY = 5
DATTYPE_CATCH = 6
DATTYPE_CATCH_FORCING = -6
DATTYPE_CATCH_REL = 61
DATTYPE_AVERAGE_WEIGHT = 7


@dataclass
class EweTimeSeries:
    """A single EwE time series.

    Parameters
    ----------
    series_id : int
        Unique identifier for this series.
    name : str
        Human-readable name (e.g. "Cod biomass").
    dat_type : int
        DatType constant indicating the series type.
    group_idx : int or None
        **0-based** group index, or None for fleet-level series.
        ``EcosimOptimizer`` numbers groups from 1: see
        ``EweTimeSeriesCollection.to_observed_dict(numbering="ecosim")``.
    fleet_idx : int or None
        **0-based** fleet index, or None for group-level series.
    values : np.ndarray
        Time series values, shape (n_timesteps,). NaN for missing.
    weight : float
        Weighting factor for SS objective (default 1.0).
    dataset_id : int
        Dataset grouping identifier (default 0).
    """

    series_id: int
    name: str
    dat_type: int
    group_idx: int | None
    fleet_idx: int | None
    values: np.ndarray
    weight: float = 1.0
    dataset_id: int = 0


@dataclass
class EweTimeSeriesCollection:
    """Container for multiple EwE time series with filtered views.

    On construction, all series are NaN-padded to the length of the longest
    series, and ``n_timesteps`` is set to that uniform length.

    Parameters
    ----------
    series : list[EweTimeSeries]
        List of time series to include.
    interval : str
        The dataset's data interval (``EcosimTimeSeriesDataset.DataInterval``,
        EwE6 ``eTSDataSetInterval``): ``"annual"`` (one value per year, the
        default) or ``"timestep"`` (one value per monthly time step).
    """

    series: list[EweTimeSeries] = field(default_factory=list)
    interval: str = "annual"
    n_timesteps: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if not self.series:
            self.n_timesteps = 0
            return
        max_len = max(len(s.values) for s in self.series)
        self.n_timesteps = max_len
        for s in self.series:
            if len(s.values) < max_len:
                padded = np.full(max_len, np.nan)
                padded[: len(s.values)] = s.values
                s.values = padded

    @property
    def observed_biomass(self) -> list[EweTimeSeries]:
        """Series with dat_type in {0 (relative), 1 (absolute)}."""
        return [
            s
            for s in self.series
            if s.dat_type in (DATTYPE_REL_BIOMASS, DATTYPE_ABS_BIOMASS)
        ]

    @property
    def observed_catch(self) -> list[EweTimeSeries]:
        """Series with dat_type == 6 (catch)."""
        return [s for s in self.series if s.dat_type == DATTYPE_CATCH]

    @property
    def forced_biomass(self) -> list[EweTimeSeries]:
        """Series with dat_type == -1 (forced biomass)."""
        return [s for s in self.series if s.dat_type == DATTYPE_FORCED_BIOMASS]

    @property
    def forced_effort(self) -> list[EweTimeSeries]:
        """Series with dat_type == 3 (effort)."""
        return [s for s in self.series if s.dat_type == DATTYPE_EFFORT]

    def to_observed_dict(
        self, n_timesteps: int, numbering: str = "position"
    ) -> dict[int, np.ndarray]:
        """Convert observed biomass series to a ``{group: array}`` dict.

        Arrays are padded with NaN or truncated to ``n_timesteps``.

        Parameters
        ----------
        n_timesteps : int
            Length of every array.
        numbering : {"position", "ecosim"}
            What a key is. ``"position"``, the default, is the group's
            0-based position in the model, as ``group_idx`` is.
            ``"ecosim"`` is its Ecosim number, one higher: what
            ``EcosimOptimizer`` takes as ``observed_data``, which with the
            default keys would fit every series to its neighbour.
        """
        offsets = {"position": 0, "ecosim": 1}
        if numbering not in offsets:
            raise ValueError(
                f"numbering must be 'position' or 'ecosim', got {numbering!r}"
            )
        offset = offsets[numbering]
        result: dict[int, np.ndarray] = {}
        for s in self.observed_biomass:
            if s.group_idx is None:
                continue
            vals = s.values
            if len(vals) >= n_timesteps:
                result[s.group_idx + offset] = vals[:n_timesteps].copy()
            else:
                padded = np.full(n_timesteps, np.nan)
                padded[: len(vals)] = vals
                result[s.group_idx + offset] = padded
        return result

    def to_dataframe(self) -> "pd.DataFrame":
        """Convert to a DataFrame in simple format (time, group, value, dat_type).

        Suitable for CSV export and round-tripping.
        """
        import pandas as pd

        rows = []
        for s in self.series:
            for t, v in enumerate(s.values):
                if not np.isnan(v):
                    rows.append(
                        {
                            "time": t + 1,
                            "group": s.group_idx
                            if s.group_idx is not None
                            else s.fleet_idx,
                            "value": v,
                            "dat_type": s.dat_type,
                        }
                    )
        return pd.DataFrame(rows)


def _interpolate_to_length(values: np.ndarray, target_len: int) -> np.ndarray:
    """Interpolate a time series to a target length, handling NaN values.

    NaN values are interpolated through (preserving temporal position)
    rather than stripped.
    """
    n = len(values)
    src_indices = np.arange(n)
    target_indices = np.linspace(0, n - 1, target_len)

    valid_mask = ~np.isnan(values)
    if not np.any(valid_mask):
        return np.full(target_len, np.nan)

    valid_idx = src_indices[valid_mask]
    valid_vals = values[valid_mask]

    return np.interp(target_indices, valid_idx, valid_vals)


def _yearly_steps(values: np.ndarray, n_months: int, fill: float) -> np.ndarray:
    """Expand yearly data to months the way EwE6 reads a loaded dataset.

    EwE6 maps a model month to its data year (``toForcingTimeStep``) and uses
    that year's value in every month of the year; a missing value (NaN or,
    for forced biomass, <= 0) leaves the month at ``fill`` (not forced), and
    so do the months beyond the data.
    """
    out = np.full(n_months, fill, dtype=float)
    values = np.asarray(values, dtype=float)
    for year, value in enumerate(values):
        if np.isnan(value):
            continue
        start = 12 * year
        if start >= n_months:
            break
        out[start : min(start + 12, n_months)] = value
    return out


def apply_timeseries_drivers(
    scenario: "RsimScenario",
    collection: EweTimeSeriesCollection,
) -> None:
    """Apply driver time series to an Ecosim scenario's forcing arrays.

    Modifies ``scenario`` in place, the way EwE6 applies the dataset loaded
    in Ecosim: forced biomass (type -1, absolute biomass that replaces the
    group's state in every month of the data year), fishing effort (3, the
    fleet's effort multiplier by year) and fishing mortality (4, by year).
    Observed series are ignored. Yearly values hold for their twelve months;
    a missing year, or a year beyond the data, leaves the driver untouched.

    Raises
    ------
    ValueError
        If any forced biomass values are negative (excluding NaN).
    """
    n_groups = scenario.params.NUM_GROUPS
    n_gears = scenario.params.NUM_GEARS

    driver_types = (
        DATTYPE_FORCED_BIOMASS,
        DATTYPE_EFFORT,
        DATTYPE_FISHING_MORTALITY,
        DATTYPE_CATCH_FORCING,
    )
    if getattr(collection, "interval", "annual") == "timestep" and any(
        s.dat_type in driver_types for s in collection.series
    ):
        warnings.warn(
            "The dataset has time-step (monthly) data, but its driver series "
            "are applied per year (value k holds for year k); monthly drivers "
            "are not supported yet",
            UserWarning,
            stacklevel=2,
        )

    for s in collection.forced_biomass:
        if s.group_idx is None:
            continue
        if s.group_idx >= n_groups:
            warnings.warn(
                f"Time series '{s.name}' references group index {s.group_idx} "
                f"but model only has {n_groups} groups. Skipping.",
                UserWarning,
                stacklevel=2,
            )
            continue
        valid_vals = s.values[~np.isnan(s.values)]
        if len(valid_vals) > 0 and np.any(valid_vals < 0):
            raise ValueError(
                f"Time series '{s.name}' contains negative forced biomass values."
            )
        col = s.group_idx + 1
        n_months = scenario.forcing.ForcedBio.shape[0]
        values = np.where(np.asarray(s.values, dtype=float) > 0, s.values, np.nan)
        steps = _yearly_steps(values, n_months, fill=np.nan)
        forced = ~np.isnan(steps)
        scenario.forcing.ForcedBio[forced, col] = steps[forced]

    for s in collection.forced_effort:
        if s.fleet_idx is None:
            continue
        if s.fleet_idx >= n_gears:
            warnings.warn(
                f"Time series '{s.name}' references fleet index {s.fleet_idx} "
                f"but model only has {n_gears} fleets. Skipping.",
                UserWarning,
                stacklevel=2,
            )
            continue
        col = s.fleet_idx + 1
        n_months = scenario.fishing.ForcedEffort.shape[0]
        steps = _yearly_steps(s.values, n_months, fill=np.nan)
        given = ~np.isnan(steps)
        scenario.fishing.ForcedEffort[given, col] = steps[given]

    def _mark_replace(col, given_years):
        fishing = scenario.fishing
        flags = getattr(fishing, "ForcedFReplace", None)
        if flags is None:
            flags = np.zeros(fishing.ForcedFRate.shape, dtype=bool)
        flags[given_years, col] = True
        fishing.ForcedFReplace = flags

    for s in collection.series:
        if s.dat_type != DATTYPE_CATCH_FORCING or s.group_idx is None:
            continue
        if s.group_idx >= n_groups:
            warnings.warn(
                f"Time series '{s.name}' references group index {s.group_idx} "
                f"but model only has {n_groups} groups. Skipping.",
                UserWarning,
                stacklevel=2,
            )
            continue
        col = s.group_idx + 1
        n_years = scenario.fishing.ForcedCatch.shape[0]
        values = np.asarray(s.values, dtype=float)
        n = min(n_years, len(values))
        given = np.where(~np.isnan(values[:n]))[0]
        scenario.fishing.ForcedCatch[given, col] = values[given]
        _mark_replace(col, given)

    fmort_series = [
        s for s in collection.series if s.dat_type == DATTYPE_FISHING_MORTALITY
    ]
    for s in fmort_series:
        if s.group_idx is None:
            continue
        if s.group_idx >= n_groups:
            warnings.warn(
                f"Time series '{s.name}' references group index {s.group_idx} "
                f"but model only has {n_groups} groups. Skipping.",
                UserWarning,
                stacklevel=2,
            )
            continue
        col = s.group_idx + 1
        n_years = scenario.fishing.ForcedFRate.shape[0]
        values = np.asarray(s.values, dtype=float)
        n = min(n_years, len(values))
        given = np.where(~np.isnan(values[:n]))[0]
        scenario.fishing.ForcedFRate[given, col] = values[given]
        _mark_replace(col, given)


def load_timeseries(path: str | Path) -> EweTimeSeriesCollection:
    """Load time series from a file, dispatching by extension.

    Supported extensions:
    - ``.csv`` -> CSV loader (simple format)
    - ``.eweaccdb``, ``.ewemdb``, ``.accdb`` -> EwE database reader

    Parameters
    ----------
    path : str or Path
        Path to the time series file.

    Returns
    -------
    EweTimeSeriesCollection

    Raises
    ------
    ValueError
        If the file extension is not recognized.
    """
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".csv":
        from pypath.io.timeseries_csv import load_timeseries_csv

        return load_timeseries_csv(path, format="simple")
    elif ext in (".eweaccdb", ".ewemdb", ".accdb", ".sqlite"):
        from pypath.io.ewemdb import read_timeseries

        return read_timeseries(str(path))
    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Use .csv, .eweaccdb, .ewemdb, .accdb, or .sqlite."
        )
