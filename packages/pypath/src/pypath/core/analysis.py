"""
Analysis and diagnostics module for PyPath.

This module provides functions for analyzing Ecopath models and
Ecosim simulation results, including:
- Mixed Trophic Impacts (MTI)
- Network indices (connectance, omnivory index, etc.)
- Ecosim output summary statistics
- Model diagnostics and validation

Based on Rpath's analysis functions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from pypath.core.ecopath import Rpath
from pypath.core.ecosim import RsimOutput, RsimScenario

logger = logging.getLogger(__name__)


def _annual_biomass(output: RsimOutput) -> np.ndarray:
    """Return annual biomass array from output (new or legacy attribute names)."""
    if hasattr(output, "annual_Biomass") and output.annual_Biomass is not None:
        return output.annual_Biomass
    if hasattr(output, "out_Biomass_annual") and output.out_Biomass_annual is not None:
        return output.out_Biomass_annual
    raise AttributeError("RsimOutput has no annual biomass array")


def _annual_catch(output: RsimOutput) -> np.ndarray:
    """Return annual catch array from output (new or legacy attribute names)."""
    if hasattr(output, "annual_Catch") and output.annual_Catch is not None:
        return output.annual_Catch
    if hasattr(output, "out_Catch_annual") and output.out_Catch_annual is not None:
        return output.out_Catch_annual
    raise AttributeError("RsimOutput has no annual catch array")


# =============================================================================
# MIXED TROPHIC IMPACTS (MTI)
# =============================================================================


def _living_and_bio_groups(rpath: Rpath) -> tuple[np.ndarray, np.ndarray]:
    """0-based indices of the living groups and of the living and detritus
    groups, in model order.

    Ecopath keeps the model's group order, so these are picked by type, not
    as the first ``NUM_LIVING`` (+ ``NUM_DEAD``) positions. ``rpath.DC`` has
    a row per group (and a last row for imports) and a column per living
    group, in the same order.
    """
    types = np.asarray(rpath.type, dtype=float)
    return np.flatnonzero(types < 2), np.flatnonzero(types < 3)


def direct_impact_matrix(rpath: Rpath) -> np.ndarray:
    """Direct impacts between groups, as EwE and Rpath 1.2.0 define them.

    The direct impact of group i on group j is ``DC[i, j] - FC[j, i]``:
    the share of j's diet that is i (a fleet's "diet" is its landings)
    less the share of j's outflow that i takes (consumption, and landings
    plus discards for a fleet). Detritus is not a predator.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model

    Returns
    -------
    np.ndarray
        Direct impact matrix [impacting, impacted] over every group,
        fleets included, in model order.
    """
    types = np.asarray(rpath.type, dtype=float)
    n = len(types)
    living, bio = _living_and_bio_groups(rpath)
    dead = np.flatnonzero(types == 2)
    fleets = np.flatnonzero(types == 3)
    biomass = np.asarray(rpath.Biomass, dtype=float)
    qb = np.asarray(rpath.QB, dtype=float)
    landings = np.asarray(rpath.Landings, dtype=float)[:n]
    discards = np.asarray(rpath.Discards, dtype=float)[:n]

    # Diet composition [prey, predator] over every group: the living
    # predators' diets without the import row, the fleets' landings;
    # each column then sums to 1
    dcc = np.zeros((n, n))
    diet = np.nan_to_num(np.asarray(rpath.DC, dtype=float))
    for col, pred in enumerate(living[: diet.shape[1]]):
        dcc[bio, pred] = diet[bio, col]
    for k, fleet in enumerate(fleets[: landings.shape[1]]):
        dcc[:, fleet] = landings[:, k]
    with np.errstate(divide="ignore", invalid="ignore"):
        dcc = dcc / dcc.sum(axis=0)
    dcc[~np.isfinite(dcc)] = 0.0

    # Flows [prey, predator]: consumption by the living groups, landings
    # plus discards by the fleets; none to detritus
    flows = np.zeros((n, n))
    for pred in living:
        flows[bio, pred] = biomass[pred] * qb[pred] * dcc[bio, pred]
    for k, fleet in enumerate(fleets[: landings.shape[1]]):
        flows[:, fleet] = landings[:, k] + discards[:, k]
    flows[:, dead] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        fc = flows / flows.sum(axis=1, keepdims=True)
    fc[~np.isfinite(fc)] = 0.0

    return dcc - fc.T


def mixed_trophic_impacts(rpath: Rpath) -> np.ndarray:
    """Mixed trophic impacts, as EwE and Rpath 1.2.0 compute them.

    The direct impact of group i on group j is ``DC[i, j] - FC[j, i]``:
    the share of j's diet that is i (a fleet's "diet" is its landings)
    less the share of j's outflow that i takes (consumption, and landings
    plus discards for a fleet). Detritus is not a predator. The total
    impact is ``pinv(I - direct) - I``, with the detritus groups' own
    impact set to 0 (Ulanowicz and Puccia 1990; Rpath's ``MTI()``).

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model

    Returns
    -------
    np.ndarray
        MTI matrix [impacting, impacted] over every group, fleets
        included, in model order.

    Example
    -------
    >>> mti = mixed_trophic_impacts(rpath)
    >>> impact = mti[1, 2]  # of the second group on the third
    """
    types = np.asarray(rpath.type, dtype=float)
    n = len(types)
    dead = np.flatnonzero(types == 2)
    direct = direct_impact_matrix(rpath)
    eye = np.eye(n)
    # MASS::ginv's tolerance, as Rpath
    mti = np.linalg.pinv(eye - direct, rcond=np.sqrt(np.finfo(float).eps)) - eye
    mti[dead, dead] = 0.0
    return mti


def keystoneness_index(rpath: Rpath, mti: Optional[np.ndarray] = None) -> np.ndarray:
    """Keystoneness of each living group (Libralato et al. 2006; EwE's KS1).

    ``KS_i = log10(eps_i * (1 - p_i))``, where ``eps_i`` is the overall
    effect of group i, the square root of the sum of its squared mixed
    trophic impacts on the other living groups (its impact on itself, on
    detritus and on fleets left out), and ``p_i`` is its share of the total
    biomass of the living groups. A high value marks a group whose effect
    is large for its biomass. The paper's logarithm base was not checked;
    the base changes the scale only, not the ranking or the sign.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model
    mti : np.ndarray, optional
        Pre-computed MTI matrix (from :func:`mixed_trophic_impacts`). If
        None, it is calculated.

    Returns
    -------
    np.ndarray
        One value per group, in model order (the order of the MTI matrix):
        NaN for detritus and fleets, and for a living group with no
        overall effect (its logarithm is undefined).

    References
    ----------
    Valls, A., Coll, M., & Christensen, V. (2015). Keystone species: toward
    an operational concept for marine biodiversity conservation. Ecological
    Monographs, 85(1), 29-47. https://doi.org/10.1890/14-0306.1

    Libralato, S., Christensen, V., & Pauly, D. (2006). A method for
    identifying keystone species in food web models. Ecological
    Modelling, 195(3-4), 153-171. https://doi.org/10.1016/j.ecolmodel.2005.11.029
    """
    if mti is None:
        mti = mixed_trophic_impacts(rpath)

    mti = np.asarray(mti, dtype=float)
    n_groups = mti.shape[0]
    types = np.asarray(rpath.type, dtype=float)[:n_groups]
    living = types < 2
    impacted = living  # the other living groups (Valls et al. 2015, eq. 1)
    biomass = np.where(living, np.asarray(rpath.Biomass, dtype=float)[:n_groups], 0)
    total = biomass.sum()

    keystoneness = np.full(n_groups, np.nan)
    for i in np.flatnonzero(living):
        others = impacted.copy()
        others[i] = False
        eps = np.sqrt(np.sum(mti[i, others] ** 2))
        p = biomass[i] / total if total > 0 else 0.0
        value = eps * (1.0 - p)
        if value > 0:
            keystoneness[i] = np.log10(value)
    return keystoneness


# =============================================================================
# NETWORK INDICES
# =============================================================================


@dataclass
class NetworkIndices:
    """Container for food web network indices.

    Attributes
    ----------
    n_groups : int
        Number of groups
    n_living : int
        Number of living groups
    n_links : int
        Number of trophic links (non-zero diet entries)
    connectance : float
        Links / (living groups)^2
    linkage_density : float
        Links / living groups
    omnivory_index : float
        Mean variance of prey trophic levels
    system_omnivory : float
        Total system omnivory
    mean_trophic_level : float
        Biomass-weighted mean trophic level
    max_trophic_level : float
        Maximum trophic level
    total_biomass : float
        Biomass of the living and detritus groups
    total_throughput : float
        Consumption + production of the living groups, ``sum(QB B + PB B)``.
        Not a throughput any reference defines: the flow matrix's totals are
        in :class:`pypath.core.indicators.FlowAnalysis` and EwE's TST is
        :attr:`pypath.core.indicators.SystemMaturityIndices.total_system_throughput`.
    transfer_efficiency : float
        Mean of the non-zero per-trophic-level transfer efficiencies
        (:func:`pypath.core.indicators.transfer_efficiency`); 0.0 if there
        are none. Any group order.
    finn_cycling_index : float
        Finn's cycling index, the fraction of the total throughflow that is
        recycled (:func:`pypath.core.indicators.finn_cycling_index`), in
        any group order; 0.0, with a warning logged, if it cannot be
        computed
    """

    n_groups: int = 0
    n_living: int = 0
    n_links: int = 0
    connectance: float = 0.0
    linkage_density: float = 0.0
    omnivory_index: float = 0.0
    system_omnivory: float = 0.0
    mean_trophic_level: float = 0.0
    max_trophic_level: float = 0.0
    total_biomass: float = 0.0
    total_throughput: float = 0.0
    transfer_efficiency: float = 0.0
    finn_cycling_index: float = 0.0


def calculate_network_indices(rpath: Rpath) -> NetworkIndices:
    """Calculate food web network indices.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model

    Returns
    -------
    NetworkIndices
        Container with all calculated indices
    """
    # Living and detritus groups by type; DC's columns are the living groups
    living, bio = _living_and_bio_groups(rpath)
    n_living = len(living)
    n_total = len(bio)

    # Count trophic links
    n_links = 0
    for pred in range(n_living):
        for prey in bio:
            if rpath.DC[prey, pred] > 0:
                n_links += 1

    # Connectance (living groups only)
    connectance = n_links / (n_living**2) if n_living > 0 else 0

    # Linkage density
    linkage_density = n_links / n_living if n_living > 0 else 0

    # Omnivory index: variance of prey trophic levels per consumer
    omnivory_sum = 0.0
    n_consumers = 0

    for pred in range(n_living):
        prey_tls = []
        prey_fracs = []

        for prey in bio:
            if rpath.DC[prey, pred] > 0:
                prey_tls.append(rpath.TL[prey])
                prey_fracs.append(rpath.DC[prey, pred])

        if len(prey_tls) > 1:
            # Weighted mean TL
            mean_tl = np.average(prey_tls, weights=prey_fracs)
            # Weighted variance
            var_tl = np.average((np.array(prey_tls) - mean_tl) ** 2, weights=prey_fracs)
            omnivory_sum += var_tl
            n_consumers += 1

    omnivory_index = omnivory_sum / n_consumers if n_consumers > 0 else 0

    # System omnivory: weighted by consumption
    system_omni = 0.0
    total_consump = 0.0

    for pred, group in enumerate(living):
        if rpath.QB[group] > 0:
            consump = rpath.QB[group] * rpath.Biomass[group]
            total_consump += consump

            prey_tls = []
            prey_fracs = []
            for prey in bio:
                if rpath.DC[prey, pred] > 0:
                    prey_tls.append(rpath.TL[prey])
                    prey_fracs.append(rpath.DC[prey, pred])

            if len(prey_tls) > 1:
                mean_tl = np.average(prey_tls, weights=prey_fracs)
                var_tl = np.average(
                    (np.array(prey_tls) - mean_tl) ** 2, weights=prey_fracs
                )
                system_omni += var_tl * consump

    system_omnivory = system_omni / total_consump if total_consump > 0 else 0

    # Mean and max trophic level
    biomass = rpath.Biomass[living]
    tl = rpath.TL[living]

    mean_trophic_level = np.average(tl, weights=biomass) if np.sum(biomass) > 0 else 0
    max_trophic_level = np.max(tl) if len(tl) > 0 else 0

    # Total biomass and throughput
    total_biomass = np.sum(rpath.Biomass[bio])

    # Consumption + production of the living groups
    total_throughput = 0.0
    for grp in living:
        if rpath.QB[grp] > 0:
            total_throughput += rpath.QB[grp] * rpath.Biomass[grp]
        total_throughput += rpath.PB[grp] * rpath.Biomass[grp]

    # Transfer efficiency (between adjacent trophic levels)
    from pypath.core.indicators import finn_cycling_index as _finn_cycling_index
    from pypath.core.indicators import transfer_efficiency as _transfer_efficiency

    try:
        _te_array = _transfer_efficiency(rpath)
        transfer_efficiency = (
            float(np.mean(_te_array[_te_array > 0])) if np.any(_te_array > 0) else 0.0
        )
    except (AttributeError, TypeError, IndexError, ValueError) as e:
        # pypath.core.indicators still assumes 1-indexed Rpath arrays
        logger.warning("transfer_efficiency unavailable: %s", e)
        transfer_efficiency = 0.0

    # Finn Cycling Index
    try:
        finn_cycling_index = _finn_cycling_index(rpath)
    except (AttributeError, TypeError, IndexError, ValueError) as e:
        # pypath.core.indicators still assumes 1-indexed Rpath arrays
        logger.warning("finn_cycling_index unavailable: %s", e)
        finn_cycling_index = 0.0

    return NetworkIndices(
        n_groups=n_total,
        n_living=n_living,
        n_links=n_links,
        connectance=connectance,
        linkage_density=linkage_density,
        omnivory_index=omnivory_index,
        system_omnivory=system_omnivory,
        mean_trophic_level=mean_trophic_level,
        max_trophic_level=max_trophic_level,
        total_biomass=total_biomass,
        total_throughput=total_throughput,
        transfer_efficiency=transfer_efficiency,
        finn_cycling_index=finn_cycling_index,
    )


# =============================================================================
# ECOSIM OUTPUT ANALYSIS
# =============================================================================


@dataclass
class EcosimSummary:
    """Summary statistics for Ecosim simulation results.

    Attributes
    ----------
    group_names : list
        Names of groups
    years : int
        Number of years simulated

    Biomass statistics
    ------------------
    biomass_start : np.ndarray
        Initial biomass
    biomass_end : np.ndarray
        Final biomass
    biomass_min : np.ndarray
        Minimum biomass over simulation
    biomass_max : np.ndarray
        Maximum biomass over simulation
    biomass_mean : np.ndarray
        Mean biomass over simulation
    biomass_cv : np.ndarray
        Coefficient of variation of biomass
    biomass_change : np.ndarray
        Relative change (end/start - 1)

    Catch statistics
    ----------------
    total_catch : np.ndarray
        Total catch over simulation
    mean_annual_catch : np.ndarray
        Mean annual catch
    catch_cv : np.ndarray
        Coefficient of variation of catch
    """

    group_names: List[str] = field(default_factory=list)
    years: int = 0

    # Biomass
    biomass_start: np.ndarray = field(default_factory=lambda: np.array([]))
    biomass_end: np.ndarray = field(default_factory=lambda: np.array([]))
    biomass_min: np.ndarray = field(default_factory=lambda: np.array([]))
    biomass_max: np.ndarray = field(default_factory=lambda: np.array([]))
    biomass_mean: np.ndarray = field(default_factory=lambda: np.array([]))
    biomass_cv: np.ndarray = field(default_factory=lambda: np.array([]))
    biomass_change: np.ndarray = field(default_factory=lambda: np.array([]))

    # Catch
    total_catch: np.ndarray = field(default_factory=lambda: np.array([]))
    mean_annual_catch: np.ndarray = field(default_factory=lambda: np.array([]))
    catch_cv: np.ndarray = field(default_factory=lambda: np.array([]))


def summarize_ecosim_output(
    output: RsimOutput, scenario: Optional[RsimScenario] = None
) -> EcosimSummary:
    """Calculate summary statistics for Ecosim output.

    Parameters
    ----------
    output : RsimOutput
        Simulation results
    scenario : RsimScenario, optional
        Original scenario (for group names)

    Returns
    -------
    EcosimSummary
        Summary statistics. Every array, and ``group_names``, is numbered
        as the output's columns are: entry 0 is "Outside", entry ``i`` the
        group with Ecosim number ``i`` (fleets come last and have no
        biomass).
    """
    biomass = _annual_biomass(output)
    catch = _annual_catch(output)

    n_years, n_groups = biomass.shape

    # A name for every column, "Outside" (column 0) included
    if scenario is not None:
        group_names = scenario.params.spname[:n_groups]
    else:
        group_names = ["Outside"] + [f"Group_{i}" for i in range(1, n_groups)]

    # Biomass statistics
    biomass_start = biomass[0, :]
    biomass_end = biomass[-1, :]
    biomass_min = np.min(biomass, axis=0)
    biomass_max = np.max(biomass, axis=0)
    biomass_mean = np.mean(biomass, axis=0)
    biomass_std = np.std(biomass, axis=0)

    # Coefficient of variation — safe division to avoid RuntimeWarning on zeros
    biomass_cv = np.divide(
        biomass_std,
        biomass_mean,
        out=np.zeros_like(biomass_std),
        where=biomass_mean > 0,
    )

    # Relative change — safe division
    biomass_change = np.divide(
        biomass_end,
        biomass_start,
        out=np.zeros_like(biomass_end),
        where=biomass_start > 0,
    )
    biomass_change = np.where(biomass_start > 0, biomass_change - 1, 0)

    # Catch statistics
    total_catch = np.sum(catch, axis=0)
    mean_annual_catch = np.mean(catch, axis=0)
    catch_std = np.std(catch, axis=0)
    catch_cv = np.divide(
        catch_std,
        mean_annual_catch,
        out=np.zeros_like(catch_std),
        where=mean_annual_catch > 0,
    )

    return EcosimSummary(
        group_names=list(group_names),
        years=n_years,
        biomass_start=biomass_start,
        biomass_end=biomass_end,
        biomass_min=biomass_min,
        biomass_max=biomass_max,
        biomass_mean=biomass_mean,
        biomass_cv=biomass_cv,
        biomass_change=biomass_change,
        total_catch=total_catch,
        mean_annual_catch=mean_annual_catch,
        catch_cv=catch_cv,
    )


def compare_scenarios(
    outputs: List[RsimOutput], names: List[str], groups: Optional[List[int]] = None
) -> pd.DataFrame:
    """Compare multiple Ecosim scenarios.

    Parameters
    ----------
    outputs : list of RsimOutput
        Simulation results to compare
    names : list of str
        Names for each scenario
    groups : list of int, optional
        Group indices to compare (default: all living groups)

    Returns
    -------
    pd.DataFrame
        Comparison table with biomass changes per scenario
    """
    if len(outputs) != len(names):
        raise ValueError("Number of outputs must match number of names")

    n_groups = _annual_biomass(outputs[0]).shape[1]

    if groups is None:
        groups = list(range(1, n_groups))

    # Build comparison DataFrame
    data = {"Group": [f"Group_{g}" for g in groups]}

    for output, name in zip(outputs, names):
        annual = _annual_biomass(output)
        start = annual[0, groups]
        end = annual[-1, groups]
        change = np.where(start > 0, (end / start - 1) * 100, 0)
        data[f"{name}_pct_change"] = change
        data[f"{name}_final_bio"] = end

    return pd.DataFrame(data)


# =============================================================================
# MODEL DIAGNOSTICS
# =============================================================================


def check_ecopath_balance(
    rpath: Rpath, tolerance: float = 0.01, allow_partial_diet: bool = False
) -> Dict[str, Any]:
    """Check Ecopath model balance.

    Verifies that the model satisfies mass-balance constraints:
    - EE <= 1 for all groups
    - Consumption = Production + Respiration + Unassimilated for consumers,
      with a respiration of zero or more
    - Diet compositions sum to 1

    Parameters
    ----------
    rpath : Rpath
        Balanced model to check
    tolerance : float
        Acceptable deviation from balance
    allow_partial_diet : bool
        If True, allow consumer diet columns to sum below 1.0 and treat
        the remainder as unresolved/other food instead of a hard issue.

    Returns
    -------
    dict
        Diagnostics including:
        - is_balanced: bool
        - ee_issues: list of groups with EE > 1
        - diet_issues: list of groups with diet sum != 1
        - balance_issues: list of consumers with P/Q outside 0 to 1
        - respiration_issues: list of consumers with a negative respiration,
          Q/B x (1 - Unassim) - (1 - producer share) x P/B per unit biomass.
          Like balance_issues, they do not change is_balanced.
        - messages: list of diagnostic messages
    """
    results = {
        "is_balanced": True,
        "ee_issues": [],
        "diet_issues": [],
        "diet_warnings": [],
        "balance_issues": [],
        "respiration_issues": [],
        "messages": [],
    }

    def _name(i: int) -> str:
        try:
            return str(rpath.Group[i])
        except (AttributeError, IndexError, TypeError):
            return f"Group {i}"

    # Living groups by type, in model order; DC's columns follow them
    living = _living_and_bio_groups(rpath)[0]

    # Check EE (Rpath arrays are 0-indexed)
    for i in living:
        if rpath.EE[i] > 1.0 + tolerance:
            results["ee_issues"].append(i)
            results["is_balanced"] = False
            results["messages"].append(f"{_name(i)}: EE = {rpath.EE[i]:.4f} > 1")

    # Check diet sums (all prey rows incl. import for each living predator)
    for col, pred in enumerate(living):
        if rpath.QB[pred] > 0:  # Is a consumer
            diet_sum = np.sum(rpath.DC[:, col])
            if abs(diet_sum - 1.0) > tolerance:
                if allow_partial_diet and 0 <= diet_sum <= 1.0 + tolerance:
                    results["diet_warnings"].append(pred)
                    results["messages"].append(
                        f"{_name(pred)}: Diet sum = {diet_sum:.4f} < 1 (partial diet allowed)"
                    )
                else:
                    results["diet_issues"].append(pred)
                    results["is_balanced"] = False
                    results["messages"].append(
                        f"{_name(pred)}: Diet sum = {diet_sum:.4f} != 1"
                    )

    # Check production/consumption balance
    unassim = np.nan_to_num(np.asarray(rpath.Unassim, dtype=float))
    producer_share = np.clip(np.asarray(rpath.type, dtype=float), 0.0, 1.0)
    for i in living:
        if rpath.QB[i] > 0:
            _consumption = rpath.QB[i] * rpath.Biomass[i]
            _production = rpath.PB[i] * rpath.Biomass[i]

            # GE = P/Q should be reasonable (0 < GE < 1)
            ge = rpath.PB[i] / rpath.QB[i] if rpath.QB[i] > 0 else 0
            if ge > 1.0 + tolerance or ge < 0:
                results["balance_issues"].append(i)
                results["messages"].append(f"{_name(i)}: GE = {ge:.4f} (should be 0-1)")

            # Respiration is what is left of the assimilated food after the
            # production it pays for. A mixotroph's producer share of the
            # production needs no food.
            respiration = (
                rpath.QB[i] * (1.0 - unassim[i])
                - (1.0 - producer_share[i]) * rpath.PB[i]
            )
            if respiration < -tolerance:
                results["respiration_issues"].append(i)
                results["messages"].append(
                    f"{_name(i)}: respiration = {respiration:.4f} per unit "
                    "biomass is negative: production exceeds assimilated food"
                )

    if not results["messages"]:
        results["messages"].append("Model is properly balanced")

    return results


def check_ecosim_stability(
    scenario: RsimScenario, burn_years: int = 10
) -> Dict[str, Any]:
    """Check Ecosim scenario stability.

    Runs the scenario's first ``burn_years`` years, with the forcing and
    fishing it has, and compares each group's biomass in the last of them
    with the first.

    Parameters
    ----------
    scenario : RsimScenario
        Scenario to check; it is not changed
    burn_years : int
        Years to run for the check, at least 1. A scenario that covers
        fewer years is checked over all of them, and a message says so.

    Returns
    -------
    dict
        Stability diagnostics including:
        - is_stable: bool, False when a group crashed
        - crashed_groups: Ecosim numbers of the groups that crashed
        - unstable_groups: Ecosim numbers of the groups with > 50% change
        - years_run: the number of years the check ran
        - messages: list of diagnostic messages

        Only groups with a biomass are checked (living groups and
        detritus), not fleets. An Ecosim number is the group's column in
        the run's output: 1 for the model's first group.

    Raises
    ------
    ValueError
        If ``burn_years`` is less than 1.
    """
    import copy

    from pypath.core.ecosim import rsim_run

    if int(burn_years) < 1:
        raise ValueError(f"burn_years must be at least 1, got {burn_years}")

    first_year = int(getattr(scenario, "start_year", 1))
    scenario_years = int(scenario.forcing.ForcedPrey.shape[0]) // 12
    years_run = min(int(burn_years), scenario_years)

    output = rsim_run(
        copy.deepcopy(scenario),
        method="RK4",
        years=range(first_year, first_year + years_run),
    )

    results = {
        "is_stable": True,
        "crashed_groups": [],
        "unstable_groups": [],
        "years_run": years_run,
        "messages": [],
    }

    biomass = _annual_biomass(output)
    params = scenario.params
    names = list(params.spname)
    n_bio = int(params.NUM_LIVING) + int(params.NUM_DEAD)

    for i in range(1, n_bio + 1):
        start_bio = biomass[0, i]
        end_bio = biomass[-1, i]
        group = f"Group {i} ({names[i]})"

        if start_bio > 0:
            # Check for crash
            if end_bio < 1e-6:
                results["crashed_groups"].append(i)
                results["is_stable"] = False
                results["messages"].append(f"{group}: Crashed to near zero")

            # Check for instability (> 50% change)
            change = abs(end_bio / start_bio - 1)
            if change > 0.5:
                results["unstable_groups"].append(i)
                results["messages"].append(
                    f"{group}: {change * 100:.1f}% change during burn-in"
                )

    if not results["messages"]:
        results["messages"].append("Model is stable at equilibrium")
    if years_run < int(burn_years):
        results["messages"].append(
            f"The scenario covers {scenario_years} years: checked over "
            f"{years_run}, not {int(burn_years)}"
        )

    return results


# =============================================================================
# DATA EXPORT
# =============================================================================


def export_ecopath_to_dataframe(rpath: Rpath) -> Dict[str, pd.DataFrame]:
    """Export Ecopath model to DataFrames.

    Parameters
    ----------
    rpath : Rpath
        Balanced model

    Returns
    -------
    dict
        Dictionary of DataFrames:
        - 'groups': Group parameters
        - 'diet': Diet composition matrix
        - 'flows': Flow matrix
    """
    # Living and detritus groups by type, in model order
    living, bio = _living_and_bio_groups(rpath)
    types = np.asarray(rpath.type, dtype=float)

    # Groups DataFrame
    names = [str(g) for g in rpath.Group[bio]]
    living_names = [str(g) for g in rpath.Group[living]]
    groups_data = {
        "Group": names,
        "Type": ["Living" if t < 2 else "Detritus" for t in types[bio]],
        "TL": rpath.TL[bio],
        "Biomass": rpath.Biomass[bio],
        "PB": rpath.PB[bio],
        "QB": rpath.QB[bio],
        "EE": rpath.EE[bio],
    }
    groups_df = pd.DataFrame(groups_data)

    # Diet matrix (rows = prey, columns = living predators)
    diet_df = pd.DataFrame(
        rpath.DC[bio, : len(living)],
        index=names,
        columns=living_names,
    )

    # Simplified flows
    flows_data = []
    for col, pred in enumerate(living):
        for row, prey in enumerate(bio):
            if rpath.DC[prey, col] > 0:
                flow = rpath.DC[prey, col] * rpath.QB[pred] * rpath.Biomass[pred]
                flows_data.append(
                    {
                        "From": names[row],
                        "To": living_names[col],
                        "Diet_Fraction": rpath.DC[prey, col],
                        "Flow": flow,
                    }
                )

    flows_df = pd.DataFrame(flows_data)

    return {"groups": groups_df, "diet": diet_df, "flows": flows_df}


def export_ecosim_to_dataframe(
    output: RsimOutput, scenario: Optional[RsimScenario] = None
) -> Dict[str, pd.DataFrame]:
    """Export Ecosim results to DataFrames.

    Parameters
    ----------
    output : RsimOutput
        Simulation results
    scenario : RsimScenario, optional
        Original scenario for metadata

    Returns
    -------
    dict
        Dictionary of DataFrames:
        - 'biomass_annual': Annual biomass
        - 'catch_annual': Annual catch
        - 'biomass_monthly': Monthly biomass (if available)
    """
    annual_biomass = _annual_biomass(output)
    annual_catch = _annual_catch(output)
    n_years, n_groups = annual_biomass.shape

    # Get group names
    if scenario is not None:
        names = scenario.params.spname[1:n_groups]
    else:
        names = [f"Group_{i}" for i in range(1, n_groups)]

    # Annual biomass
    biomass_df = pd.DataFrame(
        annual_biomass[:, 1:], columns=names, index=range(1, n_years + 1)
    )
    biomass_df.index.name = "Year"

    # Annual catch
    catch_df = pd.DataFrame(
        annual_catch[:, 1:], columns=names, index=range(1, n_years + 1)
    )
    catch_df.index.name = "Year"

    results = {"biomass_annual": biomass_df, "catch_annual": catch_df}

    # Monthly data if available
    if hasattr(output, "out_Biomass") and output.out_Biomass is not None:
        n_months = output.out_Biomass.shape[0]
        biomass_monthly = pd.DataFrame(
            output.out_Biomass[:, 1:], columns=names, index=range(n_months)
        )
        biomass_monthly.index.name = "Month"
        results["biomass_monthly"] = biomass_monthly

    return results
