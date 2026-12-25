"""
Adjustment functions for Ecosim scenarios.

This module provides functions to modify fishing rates,
forcing functions, and other scenario parameters over time.

Based on Rpath's adjust.fishing(), adjust.forcing(), and adjust.scenario() functions.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, List, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from pypath.core.ecosim import RsimScenario


def adjust_fishing(
    scenario: RsimScenario,
    parameter: str,
    group: Union[str, int, List[Union[str, int]]],
    sim_year: Union[int, range, List[int]],
    value: Union[float, np.ndarray],
    sim_month: Optional[Union[int, range, List[int]]] = None,
) -> RsimScenario:
    """Adjust fishing parameters in an Ecosim scenario.

    Modifies fishing-related forcing matrices (ForcedEffort, ForcedFRate,
    or ForcedCatch) for specified groups and time periods.

    Parameters
    ----------
    scenario : RsimScenario
        RsimScenario object to modify
    parameter : str
        One of 'ForcedEffort', 'ForcedFRate', or 'ForcedCatch'
    group : Union[str, int, List[Union[str, int]]]
        Group name(s) or index(es) to modify. Can be:
        - Single group name (str) or index (int)
        - List of group names or indices
    sim_year : Union[int, range, List[int]]
        Year(s) to modify, counted from the scenario's first year
        (``scenario.start_year``, 1 by default). Can be:
        - Single year (int)
        - Range of years (range object)
        - List of years
    value : Union[float, np.ndarray]
        New value(s) to set. Can be:
        - Single value applied to all specified cells
        - Array matching the shape of selected cells
        - For ForcedEffort, one value per year, held through that year's
          selected months
    sim_month : Optional[Union[int, range, List[int]]]
        Optional month(s) to modify (1-12). Only used for
        ForcedEffort which is monthly. If None, modifies all months.

    Returns
    -------
    RsimScenario
        Modified scenario object

    Raises
    ------
    ValueError
        If a year lies outside the scenario or a month outside 1 to 12.

    Examples
    --------
        >>> # Double fishing mortality for 'Fish' group in years 10-20
        >>> scenario = adjust_fishing(
        ...     scenario,
        ...     parameter='ForcedFRate',
        ...     group='Fish',
        ...     sim_year=range(10, 21),
        ...     value=0.5
        ... )

        >>> # Set catch quota
        >>> scenario = adjust_fishing(
        ...     scenario,
        ...     parameter='ForcedCatch',
        ...     group=['Cod', 'Haddock'],
        ...     sim_year=2025,
        ...     value=100.0
        ... )
    """
    valid_params = ["ForcedEffort", "ForcedFRate", "ForcedCatch"]
    if parameter not in valid_params:
        raise ValueError(f"parameter must be one of {valid_params}")

    # Get the fishing matrix
    fishing_matrix = getattr(scenario.fishing, parameter)

    # Convert group to indices
    group_indices = _resolve_group_indices(scenario, group, parameter)

    # ForcedEffort has a row per month; the other two a row per year.
    monthly = parameter == "ForcedEffort"
    n_years = fishing_matrix.shape[0] // 12 if monthly else fishing_matrix.shape[0]
    year_indices = _resolve_year_indices(scenario, sim_year, n_years)

    if monthly:
        # No sim_month means every month of each year.
        row_indices = _resolve_month_indices(
            year_indices, sim_month, fishing_matrix.shape[0]
        )
        months_per_year = len(row_indices) // max(len(year_indices), 1)
        if (
            not np.isscalar(value)
            and months_per_year > 1
            and np.shape(value)[:1] == (len(year_indices),)
        ):
            # One value per year: hold it through that year's months.
            value = np.repeat(np.asarray(value), months_per_year, axis=0)
    else:
        row_indices = year_indices

    # Set values
    if np.isscalar(value):
        for gi in group_indices:
            for ri in row_indices:
                fishing_matrix[ri, gi] = value
    else:
        # Value is an array - must match shape
        value = np.asarray(value)
        if value.shape == (len(row_indices), len(group_indices)):
            for i, ri in enumerate(row_indices):
                for j, gi in enumerate(group_indices):
                    fishing_matrix[ri, gi] = value[i, j]
        elif value.shape == (len(row_indices),):
            # Broadcast across groups
            for gi in group_indices:
                for i, ri in enumerate(row_indices):
                    fishing_matrix[ri, gi] = value[i]
        else:
            raise ValueError(f"value shape {value.shape} doesn't match selection")

    return scenario


def adjust_forcing(
    scenario: RsimScenario,
    parameter: str,
    group: Union[str, int, List[Union[str, int]]],
    sim_year: Union[int, range, List[int]],
    sim_month: Union[int, range, List[int]],
    value: Union[float, np.ndarray],
) -> RsimScenario:
    """Adjust forcing parameters in an Ecosim scenario.

    Modifies environmental forcing matrices (ForcedPrey, ForcedMort,
    ForcedRecs, ForcedSearch, ForcedActresp, ForcedMigrate, ForcedBio)
    for specified groups and time periods.

    Parameters
    ----------
    scenario : RsimScenario
        RsimScenario object to modify
    parameter : str
        One of:
        - 'ForcedPrey': Prey availability multiplier
        - 'ForcedMort': Additional mortality multiplier
        - 'ForcedRecs': Recruitment multiplier
        - 'ForcedSearch': Search rate multiplier
        - 'ForcedActresp': Active respiration multiplier
        - 'ForcedMigrate': Migration rate (additive)
        - 'ForcedBio': Biomass forcing (-1 = off)
    group : Union[str, int, List[Union[str, int]]]
        Group name(s) or index(es) to modify
    sim_year : Union[int, range, List[int]]
        Year(s) to modify
    sim_month : Union[int, range, List[int]]
        Month(s) to modify (1-12)
    value : Union[float, np.ndarray]
        New value(s) to set

    Returns
    -------
    RsimScenario
        Modified scenario object

    Examples
    --------
        >>> # Reduce prey availability in summer
        >>> scenario = adjust_forcing(
        ...     scenario,
        ...     parameter='ForcedPrey',
        ...     group='Zooplankton',
        ...     sim_year=range(1, 51),
        ...     sim_month=[6, 7, 8],
        ...     value=0.8
        ... )

        >>> # Add pulse recruitment
        >>> scenario = adjust_forcing(
        ...     scenario,
        ...     parameter='ForcedRecs',
        ...     group='Fish',
        ...     sim_year=15,
        ...     sim_month=3,
        ...     value=2.0
        ... )
    """
    valid_params = [
        "ForcedPrey",
        "ForcedMort",
        "ForcedRecs",
        "ForcedSearch",
        "ForcedActresp",
        "ForcedMigrate",
        "ForcedBio",
    ]
    if parameter not in valid_params:
        raise ValueError(f"parameter must be one of {valid_params}")

    # Get the forcing matrix
    forcing_matrix = getattr(scenario.forcing, parameter)

    # Convert group to indices
    group_indices = _resolve_group_indices(scenario, group, parameter, is_forcing=True)

    # Convert years to row indices
    year_indices = _resolve_year_indices(
        scenario, sim_year, forcing_matrix.shape[0] // 12
    )

    # Convert to monthly row indices
    row_indices = _resolve_month_indices(
        year_indices, sim_month, forcing_matrix.shape[0]
    )

    # Set values
    if np.isscalar(value):
        for gi in group_indices:
            for ri in row_indices:
                forcing_matrix[ri, gi] = value
    else:
        value = np.asarray(value)
        if value.shape == (len(row_indices), len(group_indices)):
            for i, ri in enumerate(row_indices):
                for j, gi in enumerate(group_indices):
                    forcing_matrix[ri, gi] = value[i, j]
        elif value.shape == (len(row_indices),):
            for gi in group_indices:
                for i, ri in enumerate(row_indices):
                    forcing_matrix[ri, gi] = value[i]
        else:
            raise ValueError(f"value shape {value.shape} doesn't match selection")

    return scenario


def adjust_scenario(
    scenario: RsimScenario, parameter: str, value: Union[float, int, np.ndarray]
) -> RsimScenario:
    """Adjust global scenario parameters.

    Modifies simulation-wide parameters in the scenario's params object.

    Parameters
    ----------
    scenario : RsimScenario
        RsimScenario object to modify
    parameter : str
        Parameter name to modify. A run reads:
        - 'RK4_STEPS': Integration steps per month

        Three more of Rpath's options are stored under their names and read
        by no run here, so setting one changes no result:
        - 'BURN_YEARS': Number of burn-in years (-1 = off)
        - 'COUPLED': Coupling flag (0 = uncoupled, 1 = coupled)
        - 'SENSE_LIMIT': Sensitivity limits [min, max]
    value : Union[float, int, np.ndarray]
        New value to set

    Returns
    -------
    RsimScenario
        Modified scenario object

    Examples
    --------
        >>> # Change integration precision
        >>> scenario = adjust_scenario(scenario, 'RK4_STEPS', 8)
    """
    if hasattr(scenario.params, parameter):
        setattr(scenario.params, parameter, value)
    else:
        raise AttributeError(f"Parameter '{parameter}' not found in scenario.params")

    return scenario


def set_vulnerability(
    scenario: RsimScenario,
    predator: Union[str, int],
    prey: Union[str, int],
    value: float,
) -> RsimScenario:
    """Set vulnerability (v) for a predator-prey link.

    Vulnerability controls the functional response shape:
    - v = 1: Linear (Type I)
    - v = 2: Holling Type II (default)
    - v > 2: Approaches Type III

    Parameters
    ----------
    scenario : RsimScenario
        RsimScenario object to modify
    predator : Union[str, int]
        The predator: its group name, or its 0-based position in the model
    prey : Union[str, int]
        The prey: its group name, or its 0-based position in the model
    value : float
        New vulnerability value

    Returns
    -------
    RsimScenario
        Modified scenario object

    Raises
    ------
    ValueError
        If a group is not in the model, or the predator does not eat the prey
    """
    scenario.params.VV[_find_link(scenario, predator, prey)] = value
    return scenario


def set_handling_time(
    scenario: RsimScenario,
    predator: Union[str, int],
    prey: Union[str, int],
    value: float,
) -> RsimScenario:
    """Set handling time (d) for a predator-prey link.

    A run under the Rpath rule set multiplies the link's intake by
    ``d / (d - 1 + prey)``, ``prey`` being the prey's biomass relative to
    its base:

    - d = 1000 (the default): the term stays at 1, no satiation
    - toward 1 the intake follows the prey less and less
    - d = 1: the intake no longer follows the prey at all, the strongest
      satiation there is
    - below 1 the term has no meaning (at 0 the link stops feeding, and
      between 0 and 1 its denominator reaches 0 as the prey declines), so
      such a value is refused

    A run under the EwE rule set (``fast_group_rule="ewe"``, the default for
    models from EwE, EwE-F and EcoBase) has no per-link term and does not
    read the value: the setter stores it and warns. There handling time
    acts on a predator's whole intake, through its QBmax/QBo (the
    ``cm_co`` entry of ``rsim_scenario``'s ``scenario_overrides``).

    Parameters
    ----------
    scenario : RsimScenario
        RsimScenario object to modify
    predator : Union[str, int]
        The predator: its group name, or its 0-based position in the model
    prey : Union[str, int]
        The prey: its group name, or its 0-based position in the model
    value : float
        New handling time value, 1 or more

    Returns
    -------
    RsimScenario
        Modified scenario object

    Raises
    ------
    ValueError
        If a group is not in the model, the predator does not eat the prey,
        or the value is below 1 or not a finite number
    """
    value = float(value)
    if not np.isfinite(value) or value < 1.0:
        raise ValueError(
            f"handling time must be 1 or more, got {value}: 1000 is no "
            "satiation, 1 the strongest (the intake no longer follows the prey)"
        )
    link = _find_link(scenario, predator, prey)
    scenario.params.DD[link] = value
    if not getattr(scenario.params, "LINK_HANDLING_TERM", True):
        warnings.warn(
            "set_handling_time: this scenario follows the EwE rule set, whose "
            "runs have no per-link handling term, so the value changes "
            "nothing in a run. Build the scenario with "
            'fast_group_rule="rpath" to use it, or set the predator\'s '
            "QBmax/QBo (scenario_overrides={'cm_co': ...}), which is handling "
            "time under the EwE rule set.",
            UserWarning,
            stacklevel=2,
        )
    return scenario


def adjust_group_parameter(
    scenario: RsimScenario, group: Union[str, int], parameter: str, value: float
) -> RsimScenario:
    """Adjust a parameter for a specific group.

    Modifies group-level parameters in the scenario's params object.

    Parameters
    ----------
    scenario : RsimScenario
        RsimScenario object to modify
    group : Union[str, int]
        The group's name, or its 0-based position in the model
    parameter : str
        Parameter name. Options include:
        - 'MzeroMort': Background mortality
        - 'UnassimRespFrac': Unassimilated fraction
        - 'ActiveRespFrac': Active respiration fraction (stored only: no
          run reads it, so setting it changes no result)
        - 'FtimeAdj': Feeding time adjustment
        - 'PBopt': Optimal P/B
    value : float
        New value to set

    Returns
    -------
    RsimScenario
        Modified scenario object
    """
    group_idx = _ecosim_number(scenario, group)

    if hasattr(scenario.params, parameter):
        param_array = getattr(scenario.params, parameter)
        if isinstance(param_array, np.ndarray) and len(param_array) > group_idx:
            param_array[group_idx] = value
        else:
            raise ValueError(
                f"Parameter '{parameter}' not accessible at index {group_idx}"
            )
    else:
        raise AttributeError(f"Parameter '{parameter}' not found in scenario.params")

    return scenario


# Helper functions


def _group_position(scenario, group: Union[str, int]) -> int:
    """A group's 0-based position in the model, from its name or position.

    The one reading of ``group`` in this module: a name as the model has
    it, or an integer counted from 0 for the model's first group, as the
    balanced model's arrays are. The Ecosim arrays number the same group
    one higher (``_ecosim_number``), because their number 0 is "Outside",
    which is not a group and cannot be asked for.
    """
    names = getattr(scenario.params, "spname", None)
    if isinstance(group, (int, np.integer)) and not isinstance(group, bool):
        position = int(group)
        n_groups = None if names is None else len(names) - 1
        if position < 0 or (n_groups is not None and position >= n_groups):
            last = "" if n_groups is None else f" (0 to {n_groups - 1})"
            raise ValueError(
                f"Group position {position} is outside the model's positions{last}"
            )
        return position

    if names is not None:
        for number, name in enumerate(names):
            if number > 0 and name == group:
                return number - 1

    raise ValueError(f"Group '{group}' not found in scenario")


def _ecosim_number(scenario, group: Union[str, int]) -> int:
    """A group's number in the Ecosim arrays: its position plus one.

    ``scenario.params``, the forcing matrices and the link arrays
    (``PreyFrom``, ``PreyTo``) keep "Outside" at 0, so the model's first
    group is number 1.
    """
    return _group_position(scenario, group) + 1


def _find_link(scenario, predator: Union[str, int], prey: Union[str, int]) -> int:
    """The number of the link by which ``predator`` eats ``prey``."""
    predator_number = _ecosim_number(scenario, predator)
    prey_number = _ecosim_number(scenario, prey)
    params = scenario.params
    for link in range(1, params.NumPredPreyLinks + 1):
        if (
            params.PreyTo[link] == predator_number
            and params.PreyFrom[link] == prey_number
        ):
            return link
    raise ValueError(f"No predator-prey link found between {predator} and {prey}")


def _resolve_group_indices(
    scenario, group: Union[str, int, List], parameter: str, is_forcing: bool = False
) -> List[int]:
    """Resolve group specification to list of column indices."""
    if isinstance(group, (str, int)):
        groups = [group]
    else:
        groups = list(group)

    indices = []
    for g in groups:
        idx = _group_position(scenario, g)
        # Adjust for matrix structure
        if is_forcing:
            indices.append(idx + 1)  # Forcing matrices include "Outside"
        elif parameter == "ForcedEffort":
            # Effort is indexed by gear, starts after biomass groups
            if isinstance(g, str):
                # Find gear index
                spname = scenario.params.spname
                gear_start = scenario.params.NUM_LIVING + scenario.params.NUM_DEAD + 1
                for i, name in enumerate(spname[gear_start:], gear_start):
                    if name == g:
                        indices.append(i - gear_start + 1)
                        break
                else:
                    raise ValueError(f"Gear '{g}' not found")
            else:
                indices.append(g + 1)
        else:
            indices.append(idx + 1)

    return indices


def _resolve_year_indices(
    scenario, sim_year: Union[int, range, List[int]], n_years: int
) -> List[int]:
    """Resolve years to 0-based year indices, counted from the first year.

    The scenario's first year is ``scenario.start_year`` (1 if unset).
    """
    if isinstance(sim_year, (int, np.integer)):
        years = [int(sim_year)]
    else:
        years = [int(y) for y in sim_year]

    first = int(getattr(scenario, "start_year", 1))
    last = first + n_years - 1
    outside = [y for y in years if not first <= y <= last]
    if outside:
        raise ValueError(
            f"sim_year {outside} lies outside the scenario, which covers "
            f"years {first} to {last}."
        )
    return [y - first for y in years]


def _resolve_month_indices(
    year_indices: List[int], sim_month: Union[int, range, List[int], None], n_rows: int
) -> List[int]:
    """Convert year and month to row indices for monthly matrices."""
    if sim_month is None:
        # All months
        months = list(range(1, 13))
    elif isinstance(sim_month, (int, np.integer)):
        months = [int(sim_month)]
    else:
        months = [int(m) for m in sim_month]

    outside = [m for m in months if not 1 <= m <= 12]
    if outside:
        raise ValueError(f"sim_month {outside} is not in the range 1 to 12.")

    row_indices = []
    for y in year_indices:
        for m in months:
            row_idx = y * 12 + (m - 1)  # Convert to 0-based month
            if 0 <= row_idx < n_rows:
                row_indices.append(row_idx)

    return row_indices


def create_fishing_ramp(
    scenario: RsimScenario,
    group: Union[str, int],
    start_year: int,
    end_year: int,
    start_value: float,
    end_value: float,
    parameter: str = "ForcedFRate",
) -> RsimScenario:
    """Create a linear ramp in fishing pressure.

    Convenience function to linearly interpolate fishing between
    two values over a range of years.

    Parameters
    ----------
    scenario : RsimScenario
        RsimScenario object to modify
    group : Union[str, int]
        Group to modify
    start_year : int
        First year of ramp
    end_year : int
        Last year of ramp
    start_value : float
        Value at start_year
    end_value : float
        Value at end_year
    parameter : str
        Fishing parameter to modify

    Returns
    -------
    RsimScenario
        Modified scenario object
    """
    years = list(range(start_year, end_year + 1))
    values = np.linspace(start_value, end_value, len(years))

    return adjust_fishing(
        scenario, parameter=parameter, group=group, sim_year=years, value=values
    )


def create_pulse_forcing(
    scenario: RsimScenario,
    group: Union[str, int],
    pulse_years: List[int],
    pulse_months: Union[int, List[int]],
    magnitude: float,
    parameter: str = "ForcedRecs",
) -> RsimScenario:
    """Create pulse forcing events.

    Convenience function to add periodic pulse events
    (e.g., recruitment pulses, mortality events).

    Parameters
    ----------
    scenario : RsimScenario
        RsimScenario object to modify
    group : Union[str, int]
        Group to modify
    pulse_years : List[int]
        List of years with pulse events
    pulse_months : Union[int, List[int]]
        Month(s) when pulse occurs
    magnitude : float
        Multiplier for pulse (>1 = increase, <1 = decrease)
    parameter : str
        Forcing parameter to modify

    Returns
    -------
    RsimScenario
        Modified scenario object
    """
    for year in pulse_years:
        scenario = adjust_forcing(
            scenario,
            parameter=parameter,
            group=group,
            sim_year=year,
            sim_month=pulse_months,
            value=magnitude,
        )

    return scenario


def create_seasonal_forcing(
    scenario: RsimScenario,
    group: Union[str, int],
    years: Union[range, List[int]],
    monthly_values: List[float],
    parameter: str = "ForcedPrey",
) -> RsimScenario:
    """Create seasonal forcing pattern.

    Applies a repeating 12-month pattern of forcing values
    across multiple years.

    Parameters
    ----------
    scenario : RsimScenario
        RsimScenario object to modify
    group : Union[str, int]
        Group to modify
    years : Union[range, List[int]]
        Years to apply pattern
    monthly_values : List[float]
        List of 12 values, one per month
    parameter : str
        Forcing parameter to modify

    Returns
    -------
    RsimScenario
        Modified scenario object

    Examples
    --------
        >>> # Higher prey availability in summer
        >>> seasonal = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3,
        ...             1.3, 1.2, 1.1, 1.0, 0.9, 0.8]
        >>> scenario = create_seasonal_forcing(
        ...     scenario, 'Zooplankton', range(1, 51), seasonal
        ... )
    """
    if len(monthly_values) != 12:
        raise ValueError("monthly_values must have exactly 12 elements")

    if isinstance(years, range):
        years = list(years)

    for month in range(1, 13):
        scenario = adjust_forcing(
            scenario,
            parameter=parameter,
            group=group,
            sim_year=years,
            sim_month=month,
            value=monthly_values[month - 1],
        )

    return scenario
