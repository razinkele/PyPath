"""
Advanced forcing mechanisms for Ecosim simulations.

This module provides:
1. State-variable forcing (biomass, catch, etc.)
2. Dynamic diet rewiring based on prey availability
3. Flexible forcing modes (replace, add, multiply)
4. Temporal interpolation for sub-annual time steps
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ForcingMode(Enum):
    """Mode for applying forced values."""

    REPLACE = "replace"  # Replace state variable with forced value
    ADD = "add"  # Add forced value to computed value
    MULTIPLY = "multiply"  # Multiply computed value by forced value
    RESCALE = "rescale"  # Rescale to match forced value


class StateVariable(Enum):
    """State variables that can be forced."""

    BIOMASS = "biomass"
    CATCH = "catch"
    FISHING_MORTALITY = "fishing_mortality"
    RECRUITMENT = "recruitment"
    MORTALITY = "mortality"
    MIGRATION = "migration"
    PRIMARY_PRODUCTION = "primary_production"


@dataclass
class ForcingFunction:
    """Single forcing function for a state variable.

    Attributes
    ----------
    group_idx : int
        Index of group to force (-1 for all groups)
    variable : StateVariable
        Which state variable to force
    mode : ForcingMode
        How to apply the forcing
    time_series : np.ndarray
        Time series of forced values (years)
    years : np.ndarray
        Year indices corresponding to time_series
    interpolate : bool
        Whether to interpolate between annual values
    active : bool
        Whether this forcing is currently active
    """

    group_idx: int
    variable: StateVariable
    mode: ForcingMode
    time_series: np.ndarray
    years: np.ndarray
    interpolate: bool = True
    active: bool = True

    def get_value(self, year: float) -> float:
        """Get forced value at given year (with interpolation).

        Parameters
        ----------
        year : float
            Simulation year (can be fractional for monthly time steps)

        Returns
        -------
        float
            Forced value at this time
        """
        if not self.active:
            return np.nan

        # Check if year is in range
        if year < self.years[0] or year > self.years[-1]:
            # Outside range - return NaN (no forcing)
            return np.nan

        if self.interpolate:
            # Linear interpolation
            return np.interp(year, self.years, self.time_series)
        else:
            # Use nearest year
            idx = np.argmin(np.abs(self.years - year))
            return self.time_series[idx]


@dataclass
class StateForcing:
    """Collection of forcing functions for state variables.

    Attributes
    ----------
    functions : list[ForcingFunction]
        List of individual forcing functions
    """

    functions: List[ForcingFunction] = field(default_factory=list)

    def add_forcing(
        self,
        group_idx: int,
        variable: Union[str, StateVariable],
        time_series: Union[np.ndarray, pd.Series, Dict[int, float]],
        years: Optional[np.ndarray] = None,
        mode: Union[str, ForcingMode] = ForcingMode.REPLACE,
        interpolate: bool = True,
    ):
        """Add a forcing function.

        Parameters
        ----------
        group_idx : int
            Index of group to force
        variable : str or StateVariable
            Which state variable to force
        time_series : array-like or dict
            Time series of forced values
            If dict, keys are years and values are forced values
        years : array-like, optional
            Year indices (required if time_series is array)
        mode : str or ForcingMode
            How to apply forcing ("replace", "add", "multiply", "rescale")
        interpolate : bool
            Whether to interpolate between annual values

        Examples
        --------
        >>> forcing = StateForcing()
        >>> # Force phytoplankton biomass to observed series
        >>> forcing.add_forcing(
        ...     group_idx=0,
        ...     variable='biomass',
        ...     time_series={2000: 15.0, 2001: 18.0, 2002: 16.0},
        ...     mode='replace'
        ... )
        >>>
        >>> # Add recruitment pulse for herring in 2005
        >>> forcing.add_forcing(
        ...     group_idx=3,
        ...     variable='recruitment',
        ...     time_series={2005: 2.5},  # 2.5x normal recruitment
        ...     mode='multiply'
        ... )
        """
        # Convert variable to enum
        if isinstance(variable, str):
            variable = StateVariable(variable.lower())

        # Convert mode to enum
        if isinstance(mode, str):
            mode = ForcingMode(mode.lower())

        # Handle dict input
        if isinstance(time_series, dict):
            years = np.array(list(time_series.keys()))
            time_series = np.array(list(time_series.values()))
        elif isinstance(time_series, pd.Series):
            years = time_series.index.values
            time_series = time_series.values
        else:
            time_series = np.asarray(time_series)

        if years is None:
            raise ValueError("years must be provided if time_series is not a dict")

        years = np.asarray(years)

        # Create forcing function
        func = ForcingFunction(
            group_idx=group_idx,
            variable=variable,
            mode=mode,
            time_series=time_series,
            years=years,
            interpolate=interpolate,
            active=True,
        )

        self.functions.append(func)

    def get_forcing(
        self, year: float, variable: StateVariable, group_idx: Optional[int] = None
    ) -> List[Tuple[ForcingFunction, float]]:
        """Get all active forcing values for a variable at given time.

        Parameters
        ----------
        year : float
            Current simulation year
        variable : StateVariable
            Which state variable to query
        group_idx : int, optional
            Specific group index (None = all groups)

        Returns
        -------
        list of (ForcingFunction, float)
            List of (forcing function, forced value) tuples
        """
        results = []

        for func in self.functions:
            if not func.active or func.variable != variable:
                continue

            # Check if this forcing applies to the group
            if group_idx is not None:
                if func.group_idx != -1 and func.group_idx != group_idx:
                    continue

            value = func.get_value(year)
            if not np.isnan(value):
                results.append((func, value))

        return results

    def remove_forcing(self, group_idx: int, variable: Union[str, StateVariable]):
        """Remove forcing for a specific group and variable.

        Parameters
        ----------
        group_idx : int
            Index of group
        variable : str or StateVariable
            Which state variable
        """
        if isinstance(variable, str):
            variable = StateVariable(variable.lower())

        self.functions = [
            f
            for f in self.functions
            if not (f.group_idx == group_idx and f.variable == variable)
        ]


_DIET_REWIRING_DEPRECATION = (
    "DietRewiring is deprecated: it never integrated. Use prey switching "
    "instead: scenario.params.SwitchPower (EwE's switching power, 0 to 2), "
    "or the Ecosim page's Prey Switching control."
)


@dataclass
class DietRewiring:
    """Dynamic diet matrix rewiring based on prey availability.

    Allows predator diet preferences to change over time in response to
    changing prey abundance (prey switching, adaptive foraging).

    Attributes
    ----------
    enabled : bool
        Whether diet rewiring is active
    switching_power : float
        Prey switching exponent (higher = more switching)
    min_proportion : float
        Minimum diet proportion to maintain (prevents division by zero)
    update_interval : int
        How often to update diet (in months)
    base_diet : np.ndarray
        Original diet matrix (n_prey x n_pred)
    current_diet : np.ndarray
        Current diet matrix (updated each interval)
    """

    enabled: bool = False
    switching_power: float = 2.0
    min_proportion: float = 0.001
    update_interval: int = 12  # Monthly
    base_diet: Optional[np.ndarray] = None
    current_diet: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.enabled:
            # stacklevel=3: __post_init__ -> __init__ -> the caller
            warnings.warn(_DIET_REWIRING_DEPRECATION, DeprecationWarning, stacklevel=3)

    def initialize(self, diet_matrix: np.ndarray):
        """Initialize with base diet matrix.

        Parameters
        ----------
        diet_matrix : np.ndarray
            Base diet proportions (n_prey x n_pred)
        """
        self.base_diet = diet_matrix.copy()
        self.current_diet = diet_matrix.copy()

    def update_diet(
        self, prey_biomass: np.ndarray, predator_idx: Optional[int] = None
    ) -> "np.ndarray | None":
        """Update diet preferences based on prey availability.

        Uses a prey switching model where diet preferences shift toward
        more abundant prey species.

        Parameters
        ----------
        prey_biomass : np.ndarray
            Current biomass of all prey groups
        predator_idx : int, optional
            Update only this predator (None = update all)

        Returns
        -------
        np.ndarray
            Updated diet matrix

        Notes
        -----
        The prey switching model:

        new_diet[prey, pred] = base_diet[prey, pred] * (biomass[prey] / B_ref[prey])^power

        Then normalize so sum of diet = 1 for each predator.

        Higher switching_power = stronger response to biomass changes.
        """
        if not self.enabled:
            return None

        if self.base_diet is None:
            return self.current_diet

        n_prey, n_pred = self.base_diet.shape
        new_diet = self.current_diet.copy()

        # Calculate relative prey availability
        # Only use first n_prey entries (matching diet matrix)
        prey_biomass_subset = prey_biomass[:n_prey]
        prey_availability = np.maximum(prey_biomass_subset, self.min_proportion)

        # Update diet for specified predator(s)
        pred_range = range(n_pred) if predator_idx is None else [predator_idx]

        for pred in pred_range:
            # Get base diet for this predator
            base_prefs = self.base_diet[:, pred]

            # Only update where there's a base preference
            active_prey = base_prefs > self.min_proportion

            if not np.any(active_prey):
                continue

            # Apply prey switching model
            # new_pref = base_pref * (availability)^power
            new_prefs = base_prefs.copy()
            new_prefs[active_prey] = base_prefs[active_prey] * np.power(
                prey_availability[active_prey]
                / np.mean(prey_availability[active_prey]),
                self.switching_power,
            )

            # Ensure minimum proportions
            new_prefs = np.maximum(new_prefs, self.min_proportion)

            # Normalize to sum to 1
            total = np.sum(new_prefs)
            if total > 0:
                new_diet[:, pred] = new_prefs / total

        self.current_diet = new_diet
        return new_diet

    def reset(self):
        """Reset diet to base values."""
        if self.base_diet is not None:
            self.current_diet = self.base_diet.copy()


def create_biomass_forcing(
    group_idx: int,
    observed_biomass: Union[np.ndarray, pd.Series, Dict[int, float]],
    years: Optional[np.ndarray] = None,
    mode: str = "replace",
    interpolate: bool = True,
) -> StateForcing:
    """Convenience function to create biomass forcing.

    Parameters
    ----------
    group_idx : int
        Index of group to force
    observed_biomass : array-like or dict
        Observed biomass time series
    years : array-like, optional
        Year indices
    mode : str
        Forcing mode ("replace", "add", "multiply")
    interpolate : bool
        Whether to interpolate monthly values

    Returns
    -------
    StateForcing
        Forcing object ready to use

    Examples
    --------
    >>> # Force phytoplankton to observed biomass
    >>> forcing = create_biomass_forcing(
    ...     group_idx=0,
    ...     observed_biomass={2000: 15.0, 2005: 18.0, 2010: 16.0},
    ...     mode='replace'
    ... )
    """
    forcing = StateForcing()
    forcing.add_forcing(
        group_idx=group_idx,
        variable=StateVariable.BIOMASS,
        time_series=observed_biomass,
        years=years,
        mode=mode,
        interpolate=interpolate,
    )
    return forcing


def create_recruitment_forcing(
    group_idx: int,
    recruitment_multiplier: Union[np.ndarray, Dict[int, float]],
    years: Optional[np.ndarray] = None,
    interpolate: bool = False,
) -> StateForcing:
    """Convenience function to create recruitment forcing.

    Parameters
    ----------
    group_idx : int
        Index of group to force
    recruitment_multiplier : array-like or dict
        Recruitment multiplier (1.0 = normal, 2.0 = double, etc.)
    years : array-like, optional
        Year indices
    interpolate : bool
        Whether to interpolate (usually False for recruitment pulses)

    Returns
    -------
    StateForcing
        Forcing object ready to use

    Examples
    --------
    >>> # Strong recruitment in 2005, weak in 2010
    >>> forcing = create_recruitment_forcing(
    ...     group_idx=3,
    ...     recruitment_multiplier={2005: 3.0, 2010: 0.5}
    ... )
    """
    forcing = StateForcing()
    forcing.add_forcing(
        group_idx=group_idx,
        variable=StateVariable.RECRUITMENT,
        time_series=recruitment_multiplier,
        years=years,
        mode=ForcingMode.MULTIPLY,
        interpolate=interpolate,
    )
    return forcing


def create_diet_rewiring(
    switching_power: float = 2.0,
    min_proportion: float = 0.001,
    update_interval: int = 12,
) -> DietRewiring:
    """Convenience function to create diet rewiring configuration.

    Parameters
    ----------
    switching_power : float
        Prey switching exponent (1.0 = proportional, >1 = switching)
    min_proportion : float
        Minimum diet proportion to maintain
    update_interval : int
        How often to update diet (months)

    Returns
    -------
    DietRewiring
        Diet rewiring object ready to use

    Examples
    --------
    >>> # Enable strong prey switching
    >>> rewiring = create_diet_rewiring(switching_power=3.0)
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        rewiring = DietRewiring(
            enabled=True,
            switching_power=switching_power,
            min_proportion=min_proportion,
            update_interval=update_interval,
        )
    warnings.warn(_DIET_REWIRING_DEPRECATION, DeprecationWarning, stacklevel=2)
    return rewiring


# Export main classes and functions
__all__ = [
    "ForcingMode",
    "StateVariable",
    "ForcingFunction",
    "StateForcing",
    "DietRewiring",
    "create_biomass_forcing",
    "create_recruitment_forcing",
    "create_diet_rewiring",
    "apply_rate_forcing",
    "set_link_forcing",
    "set_immigration_forcing",
]


# --- link and rate forcing ------------------------------------------------------

#: EwE application codes of a rate forcing (ApplyAVmodifiers; EwE-F
#: applyRateMultiplier): 1 search rate, 2 vulnerability, 3 arena area,
#: 4 vulnerability and area, 6 a producer's production, 7 a detritus
#: group's import, 8 other mortality, 9 a living group's immigration (EwE-F).
RATE_SEARCH, RATE_VUL, RATE_AREA, RATE_VUL_AREA = 1, 2, 3, 4
RATE_PRODUCTION, RATE_IMPORT, RATE_MORT, RATE_IMMIGRATION = 6, 7, 8, 9


def _monthly(values, n_months: int) -> np.ndarray:
    """``values`` per month, the last value held past the series' end."""
    v = np.asarray(values, dtype=float).reshape(-1)
    if v.size == 0:
        raise ValueError("a rate forcing needs at least one monthly value")
    if not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError("rate forcing multipliers must be finite and >= 0")
    if v.size >= n_months:
        return v[:n_months].copy()
    return np.concatenate([v, np.full(n_months - v.size, v[-1])])


def _ones_array(forcing, name: str, shape) -> np.ndarray:
    arr = getattr(forcing, name, None)
    if arr is None:
        arr = np.ones(shape)
        setattr(forcing, name, arr)
    return arr


def apply_rate_forcing(scenario, applications) -> None:
    """Apply EwE rate-forcing applications to a scenario's forcing, in place.

    Each application is ``(code, prey, predator, values)``: an EwE
    application code (``RATE_*``), Ecosim group indices (1-based, as
    ``scenario.params.spname``) and the multiplier for each month of the run
    (the last value holds past the series' end, as in EwE-F). Several
    applications on one link or group multiply.

    - 1 search rate: the link's search rate (``ForcedSearchLink``), under
      either fast-group rule.
    - 2 vulnerability: the link's vulnerability (``ForcedVulLink``); it acts
      only under the EwE rule's foraging arena (a warning otherwise).
    - 3 arena area divides the link's search rate; 4 does that and multiplies
      its vulnerability (EwE-F applyRateMultiplier).
    - 6 production of producer ``predator`` (``ForcedSearch``).
    - 8 other mortality of ``predator`` (``ForcedMort``); a 0 is ignored.
    - 9 immigration flow of living group ``predator`` (``ForcedImmig``).
    - 7 detritus import is not supported (``ValueError``).
    """
    forcing = scenario.forcing
    n_months, n = np.asarray(forcing.ForcedSearch).shape
    params = scenario.params
    ewe_arena = bool(getattr(params, "PREY_FTIME_ARENA", False))
    n_living = int(params.NUM_LIVING)
    warned_vul = False
    for code, prey, pred, values in applications:
        code, prey, pred = int(code), int(prey), int(pred)
        if not (1 <= prey < n and 1 <= pred < n):
            raise ValueError(f"rate forcing on groups {prey} -> {pred}: no such group")
        x = _monthly(values, n_months)
        if code in (RATE_SEARCH, RATE_AREA, RATE_VUL_AREA, RATE_VUL):
            if code == RATE_SEARCH:
                _ones_array(forcing, "ForcedSearchLink", (n_months, n, n))[
                    :, prey, pred
                ] *= x
            if code in (RATE_AREA, RATE_VUL_AREA):
                _ones_array(forcing, "ForcedSearchLink", (n_months, n, n))[
                    :, prey, pred
                ] /= x + 1e-10
            if code in (RATE_VUL, RATE_VUL_AREA):
                _ones_array(forcing, "ForcedVulLink", (n_months, n, n))[
                    :, prey, pred
                ] *= x
                if not ewe_arena and not warned_vul:
                    warned_vul = True
                    warnings.warn(
                        "link vulnerability forcing acts only under the EwE "
                        "fast-group rule; this scenario runs the Rpath rule",
                        UserWarning,
                        stacklevel=2,
                    )
        elif code == RATE_PRODUCTION:
            forcing.ForcedSearch[:, pred] *= x
        elif code == RATE_MORT:
            forcing.ForcedMort[:, pred] *= np.where(x != 0, x, 1.0)
        elif code == RATE_IMMIGRATION:
            if pred > n_living:
                raise ValueError(
                    f"immigration forcing on group {pred}: not a living group"
                )
            _ones_array(forcing, "ForcedImmig", (n_months, n))[:, pred] *= x
        elif code == RATE_IMPORT:
            raise ValueError("rate forcing code 7 (detritus import) is not supported")
        else:
            raise ValueError(f"unknown rate forcing code {code}")


def _group_index(scenario, name) -> int:
    if isinstance(name, (int, np.integer)):
        return int(name)
    names = [str(s).strip() for s in scenario.params.spname]
    try:
        return names.index(str(name).strip())
    except ValueError:
        raise ValueError(f"no group named {name!r}") from None


def set_link_forcing(scenario, prey, predator, values, kind: str = "search") -> None:
    """Force one predator-prey link's search rate or vulnerability by month.

    ``prey`` and ``predator`` are group names or Ecosim indices (1-based);
    ``values`` holds one multiplier per month (the last held to the run's
    end). ``kind`` is ``"search"`` (either fast-group rule) or
    ``"vulnerability"`` (EwE rule only). It multiplies into any forcing the
    link already has.

    Examples
    --------
    >>> import numpy as np
    >>> winter = np.tile([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1], 10) * 2.4
    >>> set_link_forcing(scenario, "Smelt", "Pikeperch 3y", winter)  # doctest: +SKIP
    """
    codes = {"search": RATE_SEARCH, "vulnerability": RATE_VUL}
    if kind not in codes:
        raise ValueError("kind must be 'search' or 'vulnerability'")
    apply_rate_forcing(
        scenario,
        [
            (
                codes[kind],
                _group_index(scenario, prey),
                _group_index(scenario, predator),
                values,
            )
        ],
    )


def set_immigration_forcing(scenario, group, values) -> None:
    """Multiply a living group's Ecopath immigration flow by month.

    ``values`` holds one multiplier per month (the last held to the run's
    end); EwE-F's rate forcing code 9.
    """
    g = _group_index(scenario, group)
    apply_rate_forcing(scenario, [(RATE_IMMIGRATION, g, g, values)])
