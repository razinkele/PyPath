"""Ensemble modeling with Ecopath Monte Carlo sampling.

This module implements ensemble runs of the Ecopath mass-balance model
using bootstrapped parameter samples, enabling uncertainty quantification
and confidence interval estimation.

**Phase 1A.6 Task:** rpath() Ensemble Integration

Provides:
- Ensemble Monte Carlo runs with sampled Ecopath parameters
- Confidence interval calculation (95% CI) for outputs
- Batch processing of multiple replicates
- Summary statistics and visualization-ready output
"""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from pypath.core.constants import EWE_MISSING
from pypath.core.ecopath import Rpath, rpath
from pypath.core.params import RpathParams
from pypath.core.sampling import SampleContainer

logger = logging.getLogger(__name__)

__all__ = [
    "EnsembleResult",
    "run_ensemble_rpath",
    "get_ensemble_confidence_intervals",
    "ensemble_statistics",
]


@dataclass
class EnsembleResult:
    """Results from an ensemble Ecopath run.

    Container for ensemble Monte Carlo results, holding all replicate
    models and providing methods to extract confidence intervals,
    percentiles, and summary statistics. Used downstream for uncertainty
    analysis and visualization of parameter uncertainty.

    Attributes
    ----------
    n_replicates : int
        Number of bootstrap replicates run (not including base model).
    base_model : Rpath
        The base balanced model computed from base parameters.
    replicate_models : List[Rpath]
        List of balanced Rpath models for each replicate.
        Length = n_replicates + 1 (includes base model at index 0).
    replicate_params : List[RpathParams]
        Parameter sets (RpathParams) used to generate each replicate model.
        Parallel to replicate_models; useful for tracing model sources.
    random_seed : Optional[int]
        Random seed used for reproducible sampling (if provided to
        run_ensemble_rpath). None if non-deterministic.
    sampling_info : Dict[str, Any]
        Metadata dictionary with keys like 'n_groups', 'n_diet_pairs',
        'n_catch_pairs', describing the samples applied.

    Methods
    -------
    biomass_percentiles : Get percentiles of biomass across replicates
    pb_percentiles : Get percentiles of P/B ratio across replicates
    trophic_level_percentiles : Get percentiles of trophic level
    confidence_interval : Get (lower, upper) CI bounds for a parameter
    summary_table : Generate full summary statistics table

    Examples
    --------
    >>> from pypath.core.ensemble import run_ensemble_rpath
    >>> # params: the model's RpathParams; container: a SampleContainer
    >>> # holding 100 replicates (see run_ensemble_rpath)
    >>> result = run_ensemble_rpath(params, container, random_seed=42)
    >>> result.n_replicates
    100
    >>> bio_ci = result.confidence_interval("Cod", "biomass", alpha=0.05)
    >>> print(f"Cod biomass 95%% CI: {bio_ci[0]:.3f} - {bio_ci[1]:.3f}")

    See Also
    --------
    run_ensemble_rpath : Create ensemble result
    get_ensemble_confidence_intervals : Extract all CIs as DataFrame
    """

    n_replicates: int
    base_model: Rpath
    replicate_models: List[Rpath] = field(default_factory=list)
    replicate_params: List[RpathParams] = field(default_factory=list)
    random_seed: Optional[int] = None
    sampling_info: Dict[str, Any] = field(default_factory=dict)

    def biomass_percentiles(
        self, group: str, percentiles: Tuple[float, ...] = (2.5, 50.0, 97.5)
    ) -> Dict[float, float]:
        """Get percentiles of biomass for a group across replicates.

        Parameters
        ----------
        group : str
            Name of the group.
        percentiles : tuple of float
            Percentiles to compute (default: 2.5, 50, 97.5 for 95% CI).

        Returns
        -------
        dict[float, float]
            Mapping of percentile to biomass value.
        """
        group_idx = self._find_group_index(group)
        if group_idx is None:
            raise ValueError(f"Group '{group}' not found in model")

        biomasses = np.array(
            [model.Biomass[group_idx] for model in self.replicate_models]
        )
        return {p: float(np.percentile(biomasses, p)) for p in percentiles}

    def pb_percentiles(
        self, group: str, percentiles: Tuple[float, ...] = (2.5, 50.0, 97.5)
    ) -> Dict[float, float]:
        """Get percentiles of P/B ratio for a group across replicates.

        Computes requested percentiles of Production/Biomass (P/B) ratio.
        This parameter is key for understanding group productivity and
        is often subject to large uncertainty.

        Parameters
        ----------
        group : str
            Name of the functional group.
        percentiles : tuple of float, optional
            Percentile values to compute (0-100). Default: (2.5, 50, 97.5).

        Returns
        -------
        dict[float, float]
            Dictionary mapping each percentile to its P/B value (1/year).

        Raises
        ------
        ValueError
            If group not found.

        See Also
        --------
        biomass_percentiles : Percentiles for biomass
        trophic_level_percentiles : Percentiles for trophic level
        """
        group_idx = self._find_group_index(group)
        if group_idx is None:
            raise ValueError(f"Group '{group}' not found in model")

        pbs = np.array([model.PB[group_idx] for model in self.replicate_models])
        return {p: float(np.percentile(pbs, p)) for p in percentiles}

    def trophic_level_percentiles(
        self, group: str, percentiles: Tuple[float, ...] = (2.5, 50.0, 97.5)
    ) -> Dict[float, float]:
        """Get percentiles of trophic level for a group across replicates.

        Computes percentiles of trophic level (TL), which may vary
        across replicates due to changes in diet composition or
        relative biomass of prey groups.

        Parameters
        ----------
        group : str
            Name of the functional group.
        percentiles : tuple of float, optional
            Percentile values (0-100). Default: (2.5, 50, 97.5).

        Returns
        -------
        dict[float, float]
            Dictionary mapping percentile to trophic level value.

        Raises
        ------
        ValueError
            If group not found.

        See Also
        --------
        biomass_percentiles : Percentiles for biomass
        confidence_interval : Get specific CI for any parameter
        """
        group_idx = self._find_group_index(group)
        if group_idx is None:
            raise ValueError(f"Group '{group}' not found in model")

        tls = np.array([model.TL[group_idx] for model in self.replicate_models])
        return {p: float(np.percentile(tls, p)) for p in percentiles}

    def confidence_interval(
        self, group: str, param: str, alpha: float = 0.05
    ) -> Tuple[float, float]:
        """Get (lower, upper) confidence bounds for a parameter.

        Computes a confidence interval at significance level alpha
        (default 95%) for any group parameter across replicates.

        Parameters
        ----------
        group : str
            Name of the functional group.
        param : str
            Parameter name (case-insensitive). Options:
            'biomass', 'pb' (P/B), 'qb' (Q/B), 'ee' (Ecotrophic
            Efficiency), 'tl' (Trophic Level), 'ge' (Gross Efficiency),
            'm0' (Natural Mortality).
        alpha : float, optional
            Significance level (default: 0.05 for 95% CI).
            Common values: 0.05 (95%), 0.10 (90%), 0.01 (99%).

        Returns
        -------
        tuple[float, float]
            (lower_bound, upper_bound) of the confidence interval.

        Raises
        ------
        ValueError
            If group not found or param is invalid.

        Examples
        --------
        >>> result = run_ensemble_rpath(params, samples)
        >>> ci_95 = result.confidence_interval("Cod", "biomass")
        >>> print(f"95%% CI: {ci_95[0]:.3f} - {ci_95[1]:.3f} t/km²")
        >>> ci_90 = result.confidence_interval("Cod", "pb", alpha=0.10)
        >>> print(f"90%% CI for P/B: {ci_90[0]:.3f} - {ci_90[1]:.3f}")

        See Also
        --------
        biomass_percentiles : Get full distribution percentiles
        summary_table : Get all CIs for all groups
        """
        lower_p = (alpha / 2) * 100
        upper_p = (1 - alpha / 2) * 100

        percs = self._get_percentiles_for_param(group, param)
        return (
            float(np.percentile(percs, lower_p)),
            float(np.percentile(percs, upper_p)),
        )

    def summary_table(self) -> pd.DataFrame:
        """Generate summary statistics table for all groups.

        Creates a comprehensive summary table with mean, standard deviation,
        and 95% confidence interval bounds for Biomass, P/B, and Trophic
        Level across all groups.

        Returns
        -------
        pd.DataFrame
            DataFrame with one row per group and columns:
            - Group : Group name
            - Biomass_Mean, Biomass_Std, Biomass_LCI_95, Biomass_UCI_95
            - PB_Mean, PB_Std, PB_LCI_95, PB_UCI_95
            - TL_Mean, TL_Std, TL_LCI_95, TL_UCI_95

        Examples
        --------
        >>> result = run_ensemble_rpath(params, samples)
        >>> summary = result.summary_table()
        >>> print(summary[["Group", "Biomass_Mean", "Biomass_LCI_95", "Biomass_UCI_95"]])
        >>> summary.to_csv("ensemble_summary.csv", index=False)

        Notes
        -----
        The table uses 95% confidence intervals (alpha=0.05) by default.
        Values are sorted by group name as they appear in base_model.

        See Also
        --------
        confidence_interval : Get CI for specific parameter
        get_ensemble_confidence_intervals : Export as multi-row format
        """
        records = []

        for group_idx, group_name in enumerate(self.base_model.Group):
            biomasses = np.array(
                [model.Biomass[group_idx] for model in self.replicate_models]
            )
            pbs = np.array([model.PB[group_idx] for model in self.replicate_models])
            tls = np.array([model.TL[group_idx] for model in self.replicate_models])

            bio_ci = (
                float(np.percentile(biomasses, 2.5)),
                float(np.percentile(biomasses, 97.5)),
            )
            pb_ci = (
                float(np.percentile(pbs, 2.5)),
                float(np.percentile(pbs, 97.5)),
            )
            tl_ci = (
                float(np.percentile(tls, 2.5)),
                float(np.percentile(tls, 97.5)),
            )

            records.append(
                {
                    "Group": group_name,
                    "Biomass_Mean": float(biomasses.mean()),
                    "Biomass_Std": float(biomasses.std()),
                    "Biomass_LCI_95": bio_ci[0],
                    "Biomass_UCI_95": bio_ci[1],
                    "PB_Mean": float(pbs.mean()),
                    "PB_Std": float(pbs.std()),
                    "PB_LCI_95": pb_ci[0],
                    "PB_UCI_95": pb_ci[1],
                    "TL_Mean": float(tls.mean()),
                    "TL_Std": float(tls.std()),
                    "TL_LCI_95": tl_ci[0],
                    "TL_UCI_95": tl_ci[1],
                }
            )

        return pd.DataFrame(records)

    def _find_group_index(self, group_name: str) -> Optional[int]:
        """Find index of group by name.

        Helper method to locate a group in the model.

        Parameters
        ----------
        group_name : str
            Name of the group to find.

        Returns
        -------
        int or None
            Index of the group, or None if not found.
        """
        try:
            return list(self.base_model.Group).index(group_name)
        except ValueError:
            return None

    def _get_percentiles_for_param(self, group: str, param: str) -> np.ndarray:
        """Extract parameter values across replicates.

        Helper method that retrieves the distribution of a specific
        parameter for a group across all replicate models.

        Parameters
        ----------
        group : str
            Name of the group.
        param : str
            Parameter name (case-insensitive).

        Returns
        -------
        np.ndarray
            Array of parameter values (length = n_replicates + 1).

        Raises
        ------
        ValueError
            If group or param not found.
        """
        group_idx = self._find_group_index(group)
        if group_idx is None:
            raise ValueError(f"Group '{group}' not found in model")

        param_map = {
            "biomass": "Biomass",
            "pb": "PB",
            "qb": "QB",
            "ee": "EE",
            "ge": "GE",
            "tl": "TL",
            "m0": "M0",
        }

        attr_name = param_map.get(param.lower())
        if attr_name is None:
            raise ValueError(f"Unknown parameter: {param}")

        return np.array(
            [getattr(model, attr_name)[group_idx] for model in self.replicate_models]
        )


def run_ensemble_rpath(
    base_params: RpathParams,
    sample_container: SampleContainer,
    eco_name: str = "",
    eco_area: float = 1.0,
    random_seed: Optional[int] = None,
    verbose: bool = False,
) -> EnsembleResult:
    """Run ensemble of Ecopath models with sampled parameters.

    Executes rpath() once for each replicate in the sample container,
    each time overwriting specific parameters with samples from the
    sampling data. Returns results from all replicates plus the base model.

    Parameters
    ----------
    base_params : RpathParams
        Base parameter set to use as template.
    sample_container : SampleContainer
        Container with bootstrap samples for groups and optionally diet.
    eco_name : str, optional
        Name of ecosystem (default: empty string).
    eco_area : float, optional
        Area of ecosystem in km² (default: 1.0).
    random_seed : int, optional
        The seed the samples were drawn with, to keep with the result. It
        is recorded only: nothing is drawn here.
    verbose : bool, optional
        If True, print progress for each replicate (default: False).

    Returns
    -------
    EnsembleResult
        Object containing all replicate models and convenience methods
        for confidence intervals and summary statistics.

    Raises
    ------
    ValueError
        If sample_container has inconsistent replicate counts or
        if any replicate fails to balance.

    Notes
    -----
    The ensemble is run sequentially. Each replicate applies its samples
    to a deep copy of base_params before calling rpath():

    - a group sample gives the group's Biomass, PB, QB and EE, except where
      it holds NaN or EwE's -9999 ("not an input"): that parameter stays
      the model's own, the unknown the balance finds;
    - a diet sample gives a predator's fraction of one prey. A predator
      that imports part of its diet then imports what its prey leave of
      the total its diet had (1 for a whole diet);
    - a catch sample gives a group's landings by a fleet, and its discards
      where the sample has them (``discard_samples``);
    - a group sample with an accumulation rate (``ba_rate_samples``) gives
      the group's ``BioAccRate``, except for a group whose accumulation is
      entered as an amount (``BioAcc``, which outranks a rate in the
      balance) and for a stage of a multi-stanza group.

    What has no sample keeps its base_params value. Samples that name a
    group or fleet the model does not have are left out and reported once
    in the log. Nothing is drawn here (the samples are drawn beforehand),
    so NumPy's random state is not touched; ``random_seed`` is recorded
    with the result.

    Example
    -------
    >>> import numpy as np
    >>> from pypath.core.sampling import EcopathGroupSample, SampleContainer
    >>> sample_container = SampleContainer(n_replicates=3)
    >>> sample_container.add_group_sample(
    ...     EcopathGroupSample(
    ...         group_name="Cod",
    ...         biomass_samples=np.array([1.8, 2.0, 2.3]),
    ...         pb_samples=np.array([0.9, 1.0, 1.1]),
    ...         qb_samples=np.array([4.6, 5.0, 5.2]),
    ...         ee_samples=np.full(3, np.nan),  # left for the balance
    ...     )
    ... )
    >>> ensemble_result = run_ensemble_rpath(
    ...     params, sample_container, eco_name="Baltic Sea"
    ... )
    >>> ci = ensemble_result.confidence_interval("Cod", "biomass")
    >>> print(f"95% CI for Cod biomass: {ci[0]:.3f} - {ci[1]:.3f} t/km²")

    The parameter sets EwE's Ecosampler recorded in a database are read by
    ``pypath.io.ewemdb.read_ewe_samples``.
    """
    if not sample_container.group_samples:
        raise ValueError("sample_container has no group samples")

    unknown = _names_not_in_the_model(base_params, sample_container)
    if unknown:
        logger.warning(
            "Samples name what the model does not have; they are left out: %s",
            ", ".join(unknown),
        )

    replicate_models: List[Rpath] = []
    replicate_params_list: List[RpathParams] = []

    # First, run base model (replicate 0 with base parameters)
    base_model = rpath(base_params, eco_name=eco_name, eco_area=eco_area)
    replicate_models.append(base_model)
    replicate_params_list.append(base_params)

    if verbose:
        logger.info(f"Running ensemble with {sample_container.n_replicates} replicates")

    # Run each replicate by applying samples
    for rep_idx in range(sample_container.n_replicates):
        # Deep copy base params for this replicate
        params_copy = deepcopy(base_params)

        # Apply samples to this replicate
        _apply_replicate_to_params(params_copy, sample_container, rep_idx)

        # Run rpath with sampled parameters
        try:
            model = rpath(params_copy, eco_name=eco_name, eco_area=eco_area)
            replicate_models.append(model)
            replicate_params_list.append(params_copy)

            if verbose:
                logger.debug(
                    f"Completed replicate {rep_idx + 1}/{sample_container.n_replicates}"
                )

        except Exception as e:
            logger.error(f"Replicate {rep_idx} failed: {e}")
            raise ValueError(f"Replicate {rep_idx} failed to balance: {e}") from e

    info = sample_container.summary_stats()
    info["n_models_run"] = len(replicate_models)

    result = EnsembleResult(
        n_replicates=sample_container.n_replicates,
        base_model=base_model,
        replicate_models=replicate_models,
        replicate_params=replicate_params_list,
        random_seed=random_seed,
        sampling_info=info,
    )

    if verbose:
        logger.info(f"Ensemble complete: {result.n_replicates} replicates + base model")

    return result


def get_ensemble_confidence_intervals(
    ensemble_result: EnsembleResult, alpha: float = 0.05
) -> pd.DataFrame:
    """Extract (alpha)-level confidence intervals for all groups and parameters.

    Creates a long-format DataFrame with confidence interval estimates for
    all key parameters (Biomass, P/B, Trophic Level) across all groups.
    Useful for exporting results to spreadsheets or visualization tools.

    Parameters
    ----------
    ensemble_result : EnsembleResult
        Result object from run_ensemble_rpath().
    alpha : float, optional
        Significance level (default: 0.05 for 95% CI).
        Common values: 0.05 (95%), 0.10 (90%), 0.01 (99%).

    Returns
    -------
    pd.DataFrame
        Long-format table with rows for each (Group, Parameter) pair:

        Columns:
        - Group : Group name
        - Parameter : "Biomass", "PB", or "TL"
        - LCI : Lower confidence interval bound
        - Mean : Mean value across replicates
        - UCI : Upper confidence interval bound

    Examples
    --------
    >>> result = run_ensemble_rpath(params, samples)
    >>> ci_df = get_ensemble_confidence_intervals(result, alpha=0.05)
    >>> print(ci_df)
    >>> ci_df.to_csv("ensemble_ci.csv", index=False)
    >>>
    >>> # Filter to specific parameter
    >>> biomass_ci = ci_df[ci_df["Parameter"] == "Biomass"]

    Notes
    -----
    The returned DataFrame is in long format (multiple rows per group).
    For a wide format with all parameters per group, use
    EnsembleResult.summary_table() instead.

    See Also
    --------
    EnsembleResult.summary_table : Wide-format summary table
    EnsembleResult.confidence_interval : Single parameter CI
    """
    records = []
    lower_p = (alpha / 2) * 100
    upper_p = (1 - alpha / 2) * 100

    for group_idx, group_name in enumerate(ensemble_result.base_model.Group):
        biomasses = np.array(
            [model.Biomass[group_idx] for model in ensemble_result.replicate_models]
        )
        pbs = np.array(
            [model.PB[group_idx] for model in ensemble_result.replicate_models]
        )
        tls = np.array(
            [model.TL[group_idx] for model in ensemble_result.replicate_models]
        )

        for param, values in [
            ("Biomass", biomasses),
            ("PB", pbs),
            ("TL", tls),
        ]:
            records.append(
                {
                    "Group": group_name,
                    "Parameter": param,
                    "LCI": float(np.percentile(values, lower_p)),
                    "Mean": float(values.mean()),
                    "UCI": float(np.percentile(values, upper_p)),
                }
            )

    return pd.DataFrame(records)


def ensemble_statistics(ensemble_result: EnsembleResult) -> Dict[str, Any]:
    """Compute summary statistics for ensemble run at system level.

    Calculates ecosystem-wide statistics (total biomass, mean trophic level)
    across all replicates. Useful for characterizing overall uncertainty
    in system properties.

    Parameters
    ----------
    ensemble_result : EnsembleResult
        Result object from run_ensemble_rpath().

    Returns
    -------
    dict[str, Any]
        Dictionary with keys:

        - n_groups : Number of groups in model
        - n_replicates : Number of replicates
        - groups : List of group names
        - total_system_biomass_mean : Mean total biomass (t/km²)
        - total_system_biomass_std : Std dev of total biomass
        - total_system_biomass_cv : Coefficient of variation
        - mean_trophic_level_mean : Mean of weighted TL
        - mean_trophic_level_std : Std dev of weighted TL

    Examples
    --------
    >>> result = run_ensemble_rpath(params, samples)
    >>> stats = ensemble_statistics(result)
    >>> print(f"Total system biomass: {stats['total_system_biomass_mean']:.2f} +/- "
    ...       f"{stats['total_system_biomass_std']:.2f} t/km²")
    >>> print(f"System CV: {stats['total_system_biomass_cv']:.3f}")
    >>> print(f"Mean TL: {stats['mean_trophic_level_mean']:.2f}")

    Notes
    -----
    Trophic level is weighted by biomass in each replicate to give
    a single scalar value per replicate.

    CV (Coefficient of Variation) = std / mean, dimensionless and useful
    for comparing uncertainty across systems of different scale.

    See Also
    --------
    EnsembleResult.summary_table : Group-level statistics
    """
    groups = ensemble_result.base_model.Group
    n_groups = len(groups)
    n_replicates = ensemble_result.n_replicates

    # Total system biomass
    total_biomasses = np.array(
        [model.Biomass.sum() for model in ensemble_result.replicate_models]
    )

    # Mean trophic level (weighted by biomass)
    mean_tls = []
    for model in ensemble_result.replicate_models:
        wt_tl = np.sum(model.Biomass * model.TL) / np.sum(model.Biomass)
        mean_tls.append(wt_tl)
    mean_tls = np.array(mean_tls)

    return {
        "n_groups": n_groups,
        "n_replicates": n_replicates,
        "groups": list(groups),
        "total_system_biomass_mean": float(total_biomasses.mean()),
        "total_system_biomass_std": float(total_biomasses.std()),
        "total_system_biomass_cv": float(
            total_biomasses.std() / total_biomasses.mean()
        ),
        "mean_trophic_level_mean": float(mean_tls.mean()),
        "mean_trophic_level_std": float(mean_tls.std()),
    }


_GROUP_PARAMETERS = (
    ("Biomass", "biomass_samples"),
    ("PB", "pb_samples"),
    ("QB", "qb_samples"),
    ("EE", "ee_samples"),
)


def _held(value) -> Optional[float]:
    """A sampled value, or None where the sample holds none.

    None for NaN and for EwE's placeholder (-9999): in a recorded sample it
    marks a parameter that is not an input of the model, the one the
    balance finds.
    """
    value = float(value)
    if np.isnan(value) or value == EWE_MISSING:
        return None
    return value


def _stanza_stage_groups(params: RpathParams) -> set:
    """The names of the groups that are stages of a multi-stanza group."""
    stindiv = getattr(getattr(params, "stanzas", None), "stindiv", None)
    if stindiv is None or "Group" not in stindiv.columns:
        return set()
    return {str(group) for group in stindiv["Group"]}


def _has_no_amount_of_accumulation(model: pd.DataFrame, idx) -> bool:
    """Whether the group's ``BioAcc`` is 0 or not given, so that a rate counts."""
    if "BioAcc" not in model.columns:
        return True
    amount = pd.to_numeric(model.loc[idx, "BioAcc"], errors="coerce")
    return bool(pd.isna(amount) or amount == 0)


def _names_not_in_the_model(
    params: RpathParams, sample_container: SampleContainer
) -> List[str]:
    """What the container's samples name and the model does not have."""
    groups = set(params.model["Group"])
    predators = set(params.diet.columns) - {"Group"}
    prey = set(params.diet["Group"])
    columns = set(params.model.columns)
    unknown = [
        f"group '{name}'"
        for name in sample_container.group_samples
        if name not in groups
    ]
    for predator, prey_name in sample_container.diet_samples:
        if predator not in predators:
            unknown.append(f"predator '{predator}'")
        if prey_name not in prey:
            unknown.append(f"prey '{prey_name}'")
    for group, fleet in sample_container.catch_samples:
        if group not in groups:
            unknown.append(f"group '{group}'")
        if fleet not in columns:
            unknown.append(f"fleet '{fleet}'")
    return list(dict.fromkeys(unknown))


def _apply_replicate_to_params(
    params: RpathParams, sample_container: SampleContainer, rep_idx: int
) -> None:
    """Apply samples from a specific replicate to RpathParams in-place.

    Internal helper, called once per replicate during an ensemble run.

    Parameters
    ----------
    params : RpathParams
        Parameter object to modify in-place. Typically a deep copy of
        the base_params that will be passed to rpath().
    sample_container : SampleContainer
        Container with all replicate samples.
    rep_idx : int
        Index of replicate (0 to n_replicates-1).

    Notes
    -----
    Written into ``params``:

    - a group's Biomass, PB, QB and EE, where the sample holds a value. NaN
      and EwE's -9999 ("not an input") leave the model's own entry, which
      for such a parameter is the unknown the balance finds;
    - a diet link's fraction, for each (predator, prey) sample. The other
      links of the predator stay. A predator that imports part of its diet
      then imports what its prey leave of the total its diet had (1 for a
      whole diet), since a recorded sample lists the prey and not the
      import; a predator without import gets none;
    - a group's landings by a fleet, for each (group, fleet) sample, and
      its discards where the sample has them;
    - a group's biomass accumulation rate (``BioAccRate``), where the sample
      has one, 0 included, as EwE takes it. Two kinds of group keep what
      they have. One whose accumulation is entered as an amount
      (``BioAcc``): the amount is what counts, in EwE's balance and in
      ``rpath()``; EwE stores both for a group of known biomass and varies
      only the rate between samples, so the sampled rate changes nothing
      there either. And a stage of a multi-stanza group, whose accumulation
      EwE leaves out of its balance and the database reader drops.

    A sample that names a group or fleet the model does not have is left
    out; ``run_ensemble_rpath`` reports those names once.

    Warning
    -------
    This is an internal utility; users should call run_ensemble_rpath()
    instead of using this directly.
    """
    model, diet = params.model, params.diet
    stages = _stanza_stage_groups(params)

    for group_name, sample in sample_container.group_samples.items():
        mask = model["Group"] == group_name
        if not mask.any():
            continue
        idx = model.index[mask][0]
        for column, samples_of in _GROUP_PARAMETERS:
            value = _held(getattr(sample, samples_of)[rep_idx])
            if value is not None:
                model.loc[idx, column] = value
        if sample.ba_rate_samples is not None and group_name not in stages:
            value = _held(sample.ba_rate_samples[rep_idx])
            if value is not None and _has_no_amount_of_accumulation(model, idx):
                if "BioAccRate" not in model.columns:
                    model["BioAccRate"] = 0.0
                model.loc[idx, "BioAccRate"] = value

    # What each predator's diet summed to, import included, before sampling
    totals: Dict[str, float] = {}
    for (predator, prey), sample in sample_container.diet_samples.items():
        rows = diet.index[diet["Group"] == prey]
        if predator not in diet.columns or predator == "Group" or len(rows) == 0:
            continue
        value = _held(sample.diet_fraction_samples[rep_idx])
        if value is None:
            continue
        if predator not in totals:
            totals[predator] = float(np.nansum(diet[predator].to_numpy(dtype=float)))
        diet.loc[rows[0], predator] = value
    import_rows = diet.index[diet["Group"] == "Import"]
    if len(import_rows) > 0:
        import_row = import_rows[0]
        for predator, total in totals.items():
            imported = diet.loc[import_row, predator]
            if pd.isna(imported) or float(imported) <= 0:
                continue
            eaten = diet.loc[diet.index != import_row, predator]
            eaten = float(np.nansum(eaten.to_numpy(dtype=float)))
            diet.loc[import_row, predator] = max(0.0, total - eaten)

    for (group_name, fleet), sample in sample_container.catch_samples.items():
        mask = model["Group"] == group_name
        if fleet not in model.columns or not mask.any():
            continue
        row = model.index[mask][0]
        value = _held(sample.catch_samples[rep_idx])
        if value is not None:
            model.loc[row, fleet] = value
        discards = f"{fleet}.disc"
        if sample.discard_samples is not None and discards in model.columns:
            value = _held(sample.discard_samples[rep_idx])
            if value is not None:
                model.loc[row, discards] = value
