"""Pedigree-based parameter distributions and sampling.

Pedigree values (coefficients of variation) define parameter uncertainty.
This module converts pedigree CVs to statistical distributions and generates
parameter samples for Monte Carlo analysis.
"""

from __future__ import annotations

import copy
import logging
import math
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pypath.core.params import RpathParams

logger = logging.getLogger(__name__)


@dataclass
class ScalarDistribution:
    """A single scalar parameter's sampling distribution (log-normal).

    Parameters
    ----------
    param_name : str
        Parameter name (e.g. "Biomass", "PB", "QB").
    group_idx : int
        0-based group index.
    base_value : float
        Current Ecopath value.
    cv : float
        Coefficient of variation from pedigree.
    bounds : tuple[float, float] | None
        Optional hard bounds (lower, upper). Samples are drawn from the
        part of the lognormal distribution between them, which is what
        rejecting the draws outside would leave.
    """

    param_name: str
    group_idx: int
    base_value: float
    cv: float
    bounds: tuple[float, float] | None = None


@dataclass
class DietDistribution:
    """A predator's diet composition distribution (Dirichlet).

    Parameters
    ----------
    pred_idx : int
        0-based predator group index.
    base_proportions : np.ndarray
        Current diet column (prey proportions, sum=1).
    cv : float
        Controls Dirichlet concentration (higher CV = more spread).
    """

    pred_idx: int
    base_proportions: np.ndarray
    cv: float


ParameterDistribution = Union[ScalarDistribution, DietDistribution]


@dataclass
class PedigreeConfig:
    """Configuration for pedigree-to-CV mapping.

    EwE 6 stores pedigree as (VarName, LevelID) pairs in the Pedigree table,
    where each VarName has its own set of levels with IndexValue (the CV).

    In the Python API, params.pedigree values are treated as CVs directly.
    PedigreeConfig is only needed when importing from EwE databases.
    """

    level_to_cv: dict[str, dict[int, float]] = field(default_factory=dict)
    #: (VarName, LevelID) -> the level's pedigree index value [0, 1]
    level_to_index: dict[str, dict[int, float]] = field(default_factory=dict)


@dataclass
class PedigreeIndex:
    """A model's overall pedigree index and measure of fit (EwE's Ecopath
    statistics "Pedigree index" and "Measure of fit, t*").

    Attributes
    ----------
    index : float
        The pedigree index as EwE 6.7.144 reports it: the included inputs'
        index values are added into an integer total, which rounds the
        running sum at every step, and divided by their number.
    t_star : float or None
        EwE's measure of fit from ``index``:
        ``index * sqrt(n_living - 2) / sqrt(1 - index**2)``; None when it is
        undefined (index 1, or fewer than three living groups).
    mean_index : float
        The plain mean of the included inputs' index values (what the
        formula intends; EwE's rounding makes ``index`` differ from it).
    mean_t_star : float or None
        The measure of fit from ``mean_index``.
    n_inputs : int
        Number of inputs averaged (unassigned inputs count as 0).
    n_unassigned : int
        How many of those had no pedigree level.
    n_living : int
        Number of living groups (consumers and producers).
    """

    index: float
    t_star: float | None
    mean_index: float
    mean_t_star: float | None
    n_inputs: int
    n_unassigned: int
    n_living: int


#: Pedigree inputs, in EwE's order (cEcopathDataStructures.PedigreeVariables).
_PEDIGREE_INDEX_COLUMNS = ("Biomass", "PB", "QB", "Diet", "Catch")


def model_pedigree_index(params: "RpathParams") -> PedigreeIndex | None:
    """Overall pedigree index and measure of fit of a model, as EwE computes
    them (``cEcopathDataStructures.ComputePedigree``, EwE 6.7).

    The index is the mean pedigree index value over every input of every
    living group, skipping detritus groups, P/B and Q/B of producers, and
    the catch of groups without catch.  An input with no level assigned
    counts as 0.  The measure of fit is
    ``t* = P * sqrt(n_living - 2) / sqrt(1 - P**2)``.

    EwE 6.7.144 adds the index values into an ``Integer`` total (under
    ``Option Strict Off``), so the running sum is rounded (half to even) at
    every step; ``index`` and ``t_star`` reproduce that, which is what EwE
    displays (checked on the Windows oracle: LT2022 0.8627 / 7.819).
    ``mean_index`` and ``mean_t_star`` give the plain mean (0.701 / 4.50 for
    LT2022).  See deviations.md (Ped-index).

    Parameters
    ----------
    params : RpathParams
        Parameters with ``pedigree_index_values`` (set by ``read_ewemdb``
        from a database with pedigree).

    Returns
    -------
    PedigreeIndex or None
        None when the model has no pedigree index values (not read from an
        EwE database with pedigree) or no input to average.
    """
    values = params.pedigree_index_values
    if values is None or len(values) == 0:
        return None
    model = params.model
    vals_by_group = values.set_index("Group")

    fleets = [str(g) for g, t in zip(model["Group"], model["Type"]) if t == 3]
    catch_cols = [
        c for c in model.columns if c in fleets or c in {f"{f}.disc" for f in fleets}
    ]

    total = 0.0
    ewe_total = 0  # EwE's Integer accumulator (rounded at every step)
    n_inputs = 0
    n_unassigned = 0
    n_living = 0
    for _, row in model.iterrows():
        gtype = float(row["Type"])
        if gtype >= 2:  # detritus (2) and fleets (3)
            continue
        n_living += 1
        group = row["Group"]
        catch = (
            float(np.nansum(pd.to_numeric(row[catch_cols], errors="coerce").to_numpy()))
            if catch_cols
            else 0.0
        )
        for col in _PEDIGREE_INDEX_COLUMNS:
            if gtype == 1 and col in ("PB", "QB"):
                continue
            if col == "Catch" and catch == 0:
                continue
            v = np.nan
            if group in vals_by_group.index and col in vals_by_group.columns:
                v = vals_by_group.loc[group, col]
            if pd.isna(v):
                n_unassigned += 1
                v = 0.0
            total += float(v)
            # Integer + Single in VB: Single arithmetic, then CInt (half to
            # even, as Python's round).
            ewe_total = int(round(float(np.float32(ewe_total) + np.float32(v))))
            n_inputs += 1

    if n_inputs == 0:
        return None

    def _t_star(p: float) -> float | None:
        if n_living > 2 and p < 1.0:
            return p * math.sqrt(n_living - 2) / math.sqrt(1.0 - p**2)
        return None

    index = ewe_total / n_inputs
    mean_index = total / n_inputs
    return PedigreeIndex(
        index=index,
        t_star=_t_star(index),
        mean_index=mean_index,
        mean_t_star=_t_star(mean_index),
        n_inputs=n_inputs,
        n_unassigned=n_unassigned,
        n_living=n_living,
    )


def build_distributions(
    params: "RpathParams",
    config: PedigreeConfig | None = None,
) -> list[ParameterDistribution]:
    """Build parameter distributions from pedigree CVs.

    Parameters
    ----------
    params : RpathParams
        Ecopath parameters with pedigree DataFrame.
    config : PedigreeConfig, optional
        Not used, and the result is the same with or without it:
        ``params.pedigree`` holds CVs already (the EwE database reader
        converts the levels when it reads them). Kept so that calls that
        pass the reader's configuration keep working.

    Returns
    -------
    list[ParameterDistribution]
        Distributions for all parameters with CV > 0.
    """

    pedigree = params.pedigree
    if pedigree is None:
        return []

    # Warn if all pedigree values are default 1.0
    numeric_cols = [c for c in pedigree.columns if c != "Group"]
    all_vals = pedigree[numeric_cols].values.flatten()
    all_vals = all_vals[~np.isnan(all_vals.astype(float))]
    if len(all_vals) > 0 and np.allclose(all_vals, 1.0):
        warnings.warn(
            "All pedigree values are 1.0 (default = 100% CV). "
            "Consider setting pedigree values before MC analysis.",
            UserWarning,
            stacklevel=2,
        )

    model = params.model
    distributions: list[ParameterDistribution] = []

    # Scalar parameters: Biomass, PB, QB
    scalar_params = ["Biomass", "PB", "QB"]
    for param_name in scalar_params:
        if param_name not in pedigree.columns:
            continue
        for idx in range(len(model)):
            group_type = model.loc[idx, "Type"]
            # Skip detritus (type=2) for PB/QB
            if group_type == 2 and param_name in ("PB", "QB"):
                continue
            # Skip fleets (type=3)
            if group_type == 3:
                continue
            # Producers don't have QB
            if group_type == 1 and param_name == "QB":
                continue

            cv = float(pedigree.loc[idx, param_name])
            if np.isnan(cv) or cv <= 0:
                continue

            base_val = model.loc[idx, param_name]
            if np.isnan(base_val) or base_val <= 0:
                continue

            distributions.append(
                ScalarDistribution(
                    param_name=param_name,
                    group_idx=idx,
                    base_value=float(base_val),
                    cv=cv,
                )
            )

    # Diet distributions: one per consumer with Diet CV > 0
    if "Diet" in pedigree.columns:
        consumer_mask = model["Type"] == 0
        for idx in range(len(model)):
            if not consumer_mask.iloc[idx]:
                continue
            cv = float(pedigree.loc[idx, "Diet"])
            if np.isnan(cv) or cv <= 0:
                continue

            group_name = model.loc[idx, "Group"]
            if group_name not in params.diet.columns:
                continue
            diet_col = params.diet[group_name].values.astype(float)
            # Only include if diet has non-zero entries
            if np.nansum(diet_col) <= 0:
                continue

            distributions.append(
                DietDistribution(
                    pred_idx=idx,
                    base_proportions=diet_col,
                    cv=cv,
                )
            )

    return distributions


def sample_parameters(
    distributions: list[ParameterDistribution],
    n_samples: int,
    method: str = "lhs",
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Generate parameter samples from distributions.

    Parameters
    ----------
    distributions : list[ParameterDistribution]
        Parameter distributions from build_distributions().
    n_samples : int
        Number of samples to generate.
    method : str
        "lhs" for Latin Hypercube Sampling, "random" for direct sampling,
        in any case. Any other name raises ``ValueError``.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    list[dict]
        N parameter sets. Keys are (param_name, group_idx) tuples.

    Raises
    ------
    ValueError
        For an unknown ``method``, and for a distribution whose ``bounds``
        leave nothing to draw.
    """
    from scipy.stats import lognorm

    name = method.lower() if isinstance(method, str) else method
    if name not in ("lhs", "random"):
        raise ValueError(f"method must be 'lhs' or 'random', got {method!r}")
    if rng is None:
        rng = np.random.default_rng()

    scalars = [d for d in distributions if isinstance(d, ScalarDistribution)]
    diets = [d for d in distributions if isinstance(d, DietDistribution)]

    def between_bounds(dist, unit, sigma, mu):
        """Lognormal values for unit samples, from between the bounds."""
        lower, upper = dist.bounds
        scale = math.exp(mu)
        if upper > lower:
            low, high = lognorm.cdf([max(lower, 0.0), upper], s=sigma, scale=scale)
        if not upper > lower or not high > low:
            raise ValueError(
                f"The bounds {dist.bounds} of {dist.param_name} (group "
                f"{dist.group_idx}, base value {dist.base_value}, CV {dist.cv}) "
                "leave nothing to draw."
            )
        values = lognorm.ppf(low + unit * (high - low), s=sigma, scale=scale)
        return np.clip(values, lower, upper)

    # Generate scalar samples
    if name == "lhs" and len(scalars) > 0:
        from scipy.stats.qmc import LatinHypercube

        sampler = LatinHypercube(d=len(scalars), seed=rng)
        unit_samples = sampler.random(n=n_samples)  # (n_samples, n_scalars)
        scalar_samples = np.empty_like(unit_samples)
        for j, dist in enumerate(scalars):
            sigma = math.sqrt(math.log(1 + dist.cv**2))
            mu = math.log(dist.base_value) - sigma**2 / 2
            if dist.bounds is not None:
                scalar_samples[:, j] = between_bounds(
                    dist, unit_samples[:, j], sigma, mu
                )
                continue
            # Map uniform [0,1] to lognormal via inverse CDF
            scalar_samples[:, j] = lognorm.ppf(
                unit_samples[:, j],
                s=sigma,
                scale=math.exp(mu),
            )
    else:
        # Direct random sampling
        scalar_samples = np.empty((n_samples, len(scalars)))
        for j, dist in enumerate(scalars):
            sigma = math.sqrt(math.log(1 + dist.cv**2))
            mu = math.log(dist.base_value) - sigma**2 / 2
            if dist.bounds is not None:
                scalar_samples[:, j] = between_bounds(
                    dist, rng.uniform(size=n_samples), sigma, mu
                )
                continue
            scalar_samples[:, j] = rng.lognormal(mean=mu, sigma=sigma, size=n_samples)

    # Generate diet samples (always direct — no LHS for Dirichlet)
    # Note: the import row (last element) is included in Dirichlet sampling
    # if it has a non-zero proportion. This means import fraction varies
    # with other diet proportions. To fix import, set its proportion to 0.
    diet_samples: list[list[np.ndarray]] = []
    for dist in diets:
        nonzero_mask = dist.base_proportions > 0
        p_nonzero = dist.base_proportions[nonzero_mask]
        alpha = p_nonzero / dist.cv**2
        samples_for_diet = []
        for _ in range(n_samples):
            sampled = rng.dirichlet(alpha)
            full = np.zeros_like(dist.base_proportions)
            full[nonzero_mask] = sampled
            samples_for_diet.append(full)
        diet_samples.append(samples_for_diet)

    # Assemble into list of dicts
    result = []
    for i in range(n_samples):
        sample: dict = {}
        for j, dist in enumerate(scalars):
            sample[(dist.param_name, dist.group_idx)] = float(scalar_samples[i, j])
        for k, dist in enumerate(diets):
            sample[("Diet", dist.pred_idx)] = diet_samples[k][i]
        result.append(sample)

    return result


def apply_sample(params: "RpathParams", sample: dict) -> "RpathParams":
    """Apply a parameter sample to a copy of RpathParams.

    Parameters
    ----------
    params : RpathParams
        Original parameters (not modified).
    sample : dict
        Parameter sample from sample_parameters().

    Returns
    -------
    RpathParams
        New params with sampled values applied.
    """
    from pypath.core.params import RpathParams

    new_model = params.model.copy()
    new_diet = params.diet.copy()

    # Deep copy stanzas if present
    new_stanzas = copy.deepcopy(params.stanzas)

    for key, value in sample.items():
        param_name, idx = key
        if param_name == "Diet":
            group_name = new_model.loc[idx, "Group"]
            if group_name in new_diet.columns:
                new_diet[group_name] = value
        else:
            new_model.loc[idx, param_name] = value

    return RpathParams(
        model=new_model,
        diet=new_diet,
        stanzas=new_stanzas,
        pedigree=params.pedigree,
        remarks=params.remarks,
        ecosim=params.ecosim,
        compat=params.compat,
        emig_rate_in_ecosim=params.emig_rate_in_ecosim,
        pedigree_index_values=params.pedigree_index_values,
    )


# ============================================================================
# Phase 1B.1: Pedigree Quality System (EwE standard pedigree indices 0-4)
# ============================================================================


class PedigreeQuality(Enum):
    """Pedigree quality classification (EwE standard).

    Maps pedigree_index values (0-4) to quality levels.
    """

    HIGH = "high"  # pedigree_index 0-1
    MEDIUM = "medium"  # pedigree_index 2
    LOW = "low"  # pedigree_index 3-4


@dataclass
class EwePedigreeConfig:
    """Pedigree configuration for EwE quality tracking (Phase 1B.1).

    Represents the quality and reliability of input data or derived values
    following the EwE pedigree index standard (0-4).

    Parameters
    ----------
    pedigree_index : int
        Pedigree index in range [0, 4].
        - 0-1: HIGH quality (well-documented, peer-reviewed)
        - 2: MEDIUM quality (literature values)
        - 3-4: LOW quality (expert guess, uncertain)
    comment : str, optional
        Human-readable description of data source or uncertainty.

    Attributes
    ----------
    quality_flag : PedigreeQuality
        Auto-set from pedigree_index; not a constructor argument.

    Raises
    ------
    ValueError
        If pedigree_index is not in [0, 4].

    Examples
    --------
    >>> cfg = EwePedigreeConfig(pedigree_index=0, comment="Published literature")
    >>> cfg.quality_flag
    <PedigreeQuality.HIGH: 'high'>
    >>> cfg.to_ewe_format()
    0
    """

    pedigree_index: int
    quality_flag: PedigreeQuality = field(init=False)
    comment: str = ""

    def __post_init__(self) -> None:
        """Validate pedigree_index and auto-set quality_flag.

        Raises
        ------
        ValueError
            If pedigree_index not in [0, 4].
        """
        if not (0 <= self.pedigree_index <= 4):
            msg = f"pedigree_index must be in [0, 4], got {self.pedigree_index}"
            raise ValueError(msg)

        # Auto-set quality_flag based on index
        if self.pedigree_index <= 1:
            self.quality_flag = PedigreeQuality.HIGH
        elif self.pedigree_index == 2:
            self.quality_flag = PedigreeQuality.MEDIUM
        else:  # 3-4
            self.quality_flag = PedigreeQuality.LOW

    @classmethod
    def from_ewe_format(cls, index: int, comment: str = "") -> "EwePedigreeConfig":
        """Parse EwE pedigree index format.

        Parameters
        ----------
        index : int
            Pedigree index in range [0, 4].
        comment : str, optional
            Optional comment text.

        Returns
        -------
        EwePedigreeConfig
            Initialized config object.

        Raises
        ------
        ValueError
            If index not in [0, 4].
        """
        return cls(pedigree_index=index, comment=comment)

    def to_ewe_format(self) -> int:
        """Export to EwE format (pedigree index 0-4).

        Returns
        -------
        int
            Pedigree index value.
        """
        return self.pedigree_index


def validate_ewe_pedigree(
    pedigree_dict: dict[str, EwePedigreeConfig],
) -> list[str]:
    """Validate EwE pedigree configuration dictionary.

    Checks that all pedigree entries conform to EwE standards and internal
    consistency. Returns a list of validation issues; empty list means valid.

    Parameters
    ----------
    pedigree_dict : dict[str, EwePedigreeConfig]
        Mapping of group name to EwePedigreeConfig.

    Returns
    -------
    list[str]
        List of validation warning/error messages. Empty if all valid.

    Examples
    --------
    >>> pedigree = {
    ...     "Cod": EwePedigreeConfig(0, comment="Published"),
    ...     "Herring": EwePedigreeConfig(2),
    ... }
    >>> issues = validate_ewe_pedigree(pedigree)
    >>> len(issues)
    0
    """
    issues: list[str] = []

    if not pedigree_dict:
        logger.warning("Pedigree dictionary is empty")
        return issues

    for group_name, config in pedigree_dict.items():
        # Check pedigree_index range
        if not (0 <= config.pedigree_index <= 4):
            issues.append(
                f"{group_name}: pedigree_index {config.pedigree_index} not in [0, 4]"
            )

        # Check quality_flag matches index
        expected_quality = None
        if config.pedigree_index <= 1:
            expected_quality = PedigreeQuality.HIGH
        elif config.pedigree_index == 2:
            expected_quality = PedigreeQuality.MEDIUM
        else:  # 3-4
            expected_quality = PedigreeQuality.LOW

        if config.quality_flag != expected_quality:
            issues.append(
                f"{group_name}: quality_flag {config.quality_flag.value} "
                f"does not match index {config.pedigree_index}"
            )

    return issues


class PedigreeContainer:
    """Container for managing EwE pedigree data across groups (Phase 1B.1).

    Holds pedigree configurations for each group/parameter and provides
    serialization, validation, and query methods.

    Attributes
    ----------
    group_pedigree : dict[str, EwePedigreeConfig]
        Mapping of group name to its pedigree configuration.
    metadata : dict
        Metadata (source, timestamp, notes, etc.).
    """

    def __init__(self) -> None:
        """Initialize empty pedigree container."""
        self.group_pedigree: dict[str, EwePedigreeConfig] = {}
        self.metadata: dict = {}

    def get_pedigree(self, group_name: str) -> Optional[EwePedigreeConfig]:
        """Get pedigree configuration for a group.

        Parameters
        ----------
        group_name : str
            Name of the group.

        Returns
        -------
        EwePedigreeConfig or None
            Pedigree config if found, None otherwise.
        """
        return self.group_pedigree.get(group_name)

    def add_pedigree(self, group_name: str, config: EwePedigreeConfig) -> None:
        """Add or update pedigree configuration for a group.

        Parameters
        ----------
        group_name : str
            Name of the group.
        config : EwePedigreeConfig
            Pedigree configuration to add.
        """
        self.group_pedigree[group_name] = config
        logger.debug(
            f"Added pedigree for {group_name}: index={config.pedigree_index}, "
            f"quality={config.quality_flag.value}"
        )

    def validate(self) -> list[str]:
        """Validate all pedigree entries.

        Returns
        -------
        list[str]
            List of validation issues (empty if valid).
        """
        return validate_ewe_pedigree(self.group_pedigree)

    def to_dataframe(self) -> pd.DataFrame:
        """Export pedigree data as DataFrame.

        Returns
        -------
        pd.DataFrame
            Table with columns: group, pedigree_index, quality_flag, comment.
        """
        if not self.group_pedigree:
            return pd.DataFrame(
                columns=["group", "pedigree_index", "quality_flag", "comment"]
            )

        data = [
            {
                "group": group_name,
                "pedigree_index": config.pedigree_index,
                "quality_flag": config.quality_flag.value,
                "comment": config.comment,
            }
            for group_name, config in self.group_pedigree.items()
        ]
        return pd.DataFrame(data)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "PedigreeContainer":
        """Create PedigreeContainer from DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with columns: group, pedigree_index, quality_flag (optional).

        Returns
        -------
        PedigreeContainer
            Initialized container.

        Raises
        ------
        ValueError
            If required columns are missing.
        """
        if "group" not in df.columns or "pedigree_index" not in df.columns:
            msg = "DataFrame must have 'group' and 'pedigree_index' columns"
            raise ValueError(msg)

        container = cls()
        for _, row in df.iterrows():
            comment = row.get("comment", "")
            config = EwePedigreeConfig(
                pedigree_index=int(row["pedigree_index"]),
                comment=str(comment) if pd.notna(comment) else "",
            )
            container.add_pedigree(str(row["group"]), config)

        return container
