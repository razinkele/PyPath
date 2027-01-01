"""
Ecosim dynamic simulation implementation.

This module will contain the core Ecosim simulation engine,
including the derivative calculations and integration methods.
"""

from __future__ import annotations

import copy
import sys
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from pypath.core.ecotracer import EcotracerResult
    from pypath.core.fleet_dynamics import FleetDynamicsResult
    from pypath.spatial.ecospace_params import EcospaceParams
    from pypath.spatial.environmental import EnvironmentalDrivers

import logging
import os

logger = logging.getLogger(__name__)

# Backward compat: if PYPATH_SILENCE_DEBUG is set, suppress debug logging
if os.environ.get("PYPATH_SILENCE_DEBUG", "").lower() in ("1", "true", "yes"):
    logging.getLogger("pypath").setLevel(logging.WARNING)

from pypath.core.ecopath import (  # noqa: E402
    EweDetritusFate,
    Rpath,
    ewe_detritus_fate,
)
from pypath.core.ecosim_continuous import (  # noqa: E402
    INTERPOLATED_KEYS,
    METHOD_NAMES,
    SIGNED_KEYS,
    ForcingInterpolant,
)
from pypath.core.ecosim_deriv import (  # noqa: E402
    deriv_vector,
    fishing_mortality,
    log_mean,
)
from pypath.core.params import RpathParams, _require_ecosim_groups  # noqa: E402
from pypath.core.stanzas import (  # noqa: E402
    RsimStanzas,
    RsimStanzaState,
    check_stanza_arrays,
    ecosim_stanza_params,
    has_stanza_tables,
    rpath_stanzas,
    rsim_stanzas,
    split_set_pred,
    split_update,
    stanza_group_indices,
)

# Constants for simulation
DELTA_T = 1.0 / 12.0  # Monthly timestep in years
STEPS_PER_YEAR = 12
EPSILON = 1e-10
BIGNUM = 1e10


class RunCancelled(RuntimeError):
    """Raised by ``rsim_run`` when its ``on_month`` callback asks the run to stop."""


@dataclass
class RsimParams:
    """Dynamic simulation parameters.

    Contains all parameters needed to run an Ecosim simulation,
    derived from a balanced Rpath model.

    Attributes
    ----------
    NUM_GROUPS : int
        Total number of groups
    NUM_LIVING : int
        Number of living groups
    NUM_DEAD : int
        Number of detritus groups
    NUM_GEARS : int
        Number of fishing fleets
    NUM_BIO : int
        Number of biomass groups (living + dead)
    spname : list
        Species/group names with "Outside" as first element
    spnum : np.ndarray
        Species numbers (0 to NUM_GROUPS)
    B_BaseRef : np.ndarray
        Reference biomass values
    MzeroMort : np.ndarray
        Other mortality rate (M0 = PB * (1-EE))
    UnassimRespFrac : np.ndarray
        Unassimilated fraction of consumption
    ActiveRespFrac : np.ndarray
        Active respiration fraction, 1 - P/Q - unassimilated, as Rpath
        stores it. Kept for reference: a run takes a consumer's production
        as its consumption times P/Q and does not read this array
    FtimeAdj : np.ndarray
        Foraging time adjustment rate
    FtimeQBOpt : np.ndarray
        Optimal Q/B for foraging time
    PBopt : np.ndarray
        Base production/biomass
    NoIntegrate : np.ndarray
        Fast equilibrium flag: 1 = solved at equilibrium each step, 0 =
        integrated. The reverse of Rpath's own array of this name, where 0
        marks the fast group and an integrated group holds its number
    HandleSelf : np.ndarray
        Prey-overlap weight of each predator's handling time, one value per
        group (length NUM_GROUPS + 1, as Rpath); every link of a predator
        takes that predator's value. An array of one value per link (length
        ``len(PreyFrom)``) is also accepted.
    ScrambleSelf : np.ndarray
        Predator-overlap weight of the vulnerability term, per group and
        keyed by the predator, as HandleSelf

    Predator-Prey Link Arrays
    -------------------------
    PreyFrom : np.ndarray
        Prey index for each link
    PreyTo : np.ndarray
        Predator index for each link
    QQ : np.ndarray
        Base consumption rate for each link
    DD : np.ndarray
        Handling time parameter
    VV : np.ndarray
        Vulnerability parameter
    HandleSwitch : np.ndarray
        Prey switching exponent
    PredPredWeight : np.ndarray
        Predator density weight
    PreyPreyWeight : np.ndarray
        Prey density weight
    NumPredPreyLinks : int
        Number of predator-prey links

    Fishing Link Arrays
    -------------------
    FishFrom : np.ndarray
        Fished group index
    FishThrough : np.ndarray
        Fleet index
    FishQ : np.ndarray
        Fishing rate (catch/biomass)
    FishTo : np.ndarray
        Destination (0=outside, or detritus)
    NumFishingLinks : int
        Number of fishing links
    FishDiscard : np.ndarray, optional
        True where a link carries discards, False where it carries landings.
        Discards can leave to Outside too (the share no detritus fate routes,
        or all discards in a model without detritus), so the destination
        alone does not tell them apart

    Detritus Link Arrays
    --------------------
    DetFrac : np.ndarray
        Fraction flowing to detritus
    DetFrom : np.ndarray
        Source group index
    DetTo : np.ndarray
        Detritus destination index
    NumDetLinks : int
        Number of detritus links
    """

    NUM_GROUPS: int
    NUM_LIVING: int
    NUM_DEAD: int
    NUM_GEARS: int
    NUM_BIO: int
    spname: List[str]
    spnum: np.ndarray
    B_BaseRef: np.ndarray
    MzeroMort: np.ndarray
    UnassimRespFrac: np.ndarray
    ActiveRespFrac: np.ndarray
    FtimeAdj: np.ndarray
    FtimeQBOpt: np.ndarray
    PBopt: np.ndarray
    NoIntegrate: np.ndarray
    HandleSelf: np.ndarray
    ScrambleSelf: np.ndarray

    # Predator-prey links
    PreyFrom: np.ndarray
    PreyTo: np.ndarray
    QQ: np.ndarray
    DD: np.ndarray
    VV: np.ndarray
    HandleSwitch: np.ndarray
    PredPredWeight: np.ndarray
    PreyPreyWeight: np.ndarray
    NumPredPreyLinks: int

    # Fishing links
    FishFrom: np.ndarray
    FishThrough: np.ndarray
    FishQ: np.ndarray
    FishTo: np.ndarray
    NumFishingLinks: int

    # Detritus links
    DetFrac: np.ndarray
    DetFrom: np.ndarray
    DetTo: np.ndarray
    NumDetLinks: int

    # Group type information
    # PP_type: 0=consumer, 1=producer, 2=detritus
    PP_type: np.ndarray = None

    # Fleet group indices (0-based) for resolving gear indices from FishThrough.
    # Required when groups are in non-canonical order (e.g. detritus first).
    fleet_idx: np.ndarray = None

    # True where a fishing link carries discards (see the docstring); None
    # for parameters built before it existed: then a link to Outside counts
    # as landings
    FishDiscard: np.ndarray = None

    # Integration parameters. Of Rpath's four, a run reads RK4_STEPS. The
    # other three are stored under Rpath's names and not applied (a run
    # that finds them changed says so, _notes_on_unread_parameters): Rpath
    # ends a run whose biomass leaves base x SENSE_LIMIT during the first
    # BURN_YEARS years, and with COUPLED = 0 runs each group as a
    # production model of its own.
    BURN_YEARS: int = -1
    COUPLED: int = 1
    RK4_STEPS: int = 4
    SENSE_LIMIT: Tuple[float, float] = (1e-4, 1e4)
    # Accepted for compatibility and ignored: runs no longer adjust M0 (#54;
    # neither Rpath nor EwE does).
    MONTHLY_M0_ADJUST: bool = True
    # EwE6 solves NoIntegrate groups at equilibrium in every RK4 stage;
    # Rpath's rk4_run integrates them (fast_group_rule='rpath').
    RK4_FAST_EQUILIBRIUM: bool = True
    # EwE6 updates the feeding time from the consumption of the start-of-month
    # state (rk4: EatenByAvg after the first Derivt); the 'rpath' rule keeps
    # PyPath's end-of-month consumption.
    FTIME_START_OF_MONTH: bool = True
    # EwE6 arena: prey Ftime and vulnerability forcing scale the inflow to the
    # vulnerable pool (saturating); the 'rpath' rule keeps Rpath's linear prey
    # term (audit D1).
    PREY_FTIME_ARENA: bool = True
    # EwE6 multi-stanza age table: it ends where a cohort reaches 90 % of
    # W_inf and closes with a Ford-Walford plus group, re-closed each month;
    # the 'rpath' rule keeps Rpath's 99.999 % table and numbers-weighted
    # plus group (rsim_scenario -> rpath_stanzas(rule=...)).
    STANZA_WALFORD_PLUS_GROUP: bool = True
    # Rpath's per-link handling term DD / (DD - 1 + preyYY). EwE6 has none:
    # its handling time acts on the predator's total intake (Hden), so under
    # the EwE rule the derivative gets no link handling (_handling_matrix).
    LINK_HANDLING_TERM: bool = False
    # EwE6 sends the unscaled mo x B to detritus while the group loses
    # mo x (1 - MoPred + MoPred x Ftime) x B (SimDetritusMT, vb 3160-3166),
    # so its detritus budget is not closed when Ftime != 1; the 'rpath' rule
    # sends the scaled flow and keeps it closed.
    DETRITUS_MO_UNSCALED: bool = True
    # EwE6's monthly stanza update reads growth from the step's last RK4
    # stage (Eatenby at y + h k3) and survival from its first (LossSt, with
    # the start-of-month stanza biomass); the 'rpath' rule takes both from
    # the end-of-month state, as Rpath's RK4 does.
    STANZA_STAGE_RATES: bool = True
    # Rpath 1.2.0's catch: F times the log mean of the biomass over each RK4
    # sub-step (AB: over the month), not the month-end biomass (EwE6)
    CATCH_LOG_MEAN: bool = False
    # EwE6 handling time (D5): each predator's search rate is divided by Hden,
    # updated once per Derivt from its intake (CmCo = QBmax / QB0); the
    # 'rpath' rule keeps Rpath's per-link handling term instead.
    EWE_HANDLING_TIME: bool = True
    # EwE6 other mortality in Derivt is moTot (CalcBaseAdditiveMort, vb
    # 3802-3816; Derivt vb 3058-3081): non-additive predation mortality
    # (PaddP), and no other mortality for an eaten group with mo <= 0 (EE > 1);
    # the 'rpath' rule keeps mo (see _mo_tot_setup).
    EWE_MO_TOT: bool = True
    # EwE6 Ecosim options. Defaults keep Rpath's behaviour; EwE databases set
    # them (EcosimScenarioGroup.MoPred/FtimeMax, EcosimScenario.UseVarPQ and
    # ForagingTimeLowerLimit, EcopathGroup.vbK).
    MoPred: Optional[np.ndarray] = None  # other mortality follows feeding time
    FtimeMax: Optional[np.ndarray] = None  # feeding-time cap per group
    VbK: Optional[np.ndarray] = None  # von Bertalanffy K per group
    AssimEff: Optional[np.ndarray] = None  # GE0 * (PB + 3 K) / PB
    ForagingTimeLowerLimit: float = 0.1  # EwE6: 0.01
    UseVarPQ: bool = False  # GE = AssimEff * Z / (Z + 3 K)
    SwitchPower: Optional[np.ndarray] = None  # EwE6 prey switching per predator
    # EwE6 predator effect on feeding time (EcosimScenarioGroup.RiskTime): the
    # share of the optimal consumption that scales with predation risk
    RiskTime: Optional[np.ndarray] = None
    # EwE6 QBmax / QB0 per group (EcosimScenarioGroup.CmCo, default 1000)
    CmCo: Optional[np.ndarray] = None
    # EwE6 share of predation mortality that adds to other mortality
    # (EcosimScenarioGroup.AdditivePredMort, default 1); below 1 other
    # mortality compensates (see _mo_tot_setup). Used under the EwE rule.
    PaddP: Optional[np.ndarray] = None
    # EwE6 nutrient limitation of primary production: the free share of the
    # total nutrient at the base (EcosimScenario.NutBaseFreeProp, EwE default
    # 0.9999); None (the 'rpath' rule) = no limitation
    NutBaseFreeProp: Optional[float] = None
    # Constant detritus import per group, indexed like B_BaseRef (EwE
    # DetInFlow, cEcoSimModel.vb:3119-3124); None or zeros = no import.
    DetInput: Optional[np.ndarray] = None
    # EwE6 detritus fate between pools (audit P7), indexed like B_BaseRef:
    # a pool moves DetPassedProp x B x DF to each other pool and, besides
    # consumption, loses an export rate fixed at the first derivative so it
    # grows at DetBA (which holds the share it sends to itself). None (the
    # 'rpath' rule) = Rpath's detritus links.
    DetPassedProp: Optional[np.ndarray] = None
    DetBA: Optional[np.ndarray] = None
    # EwE6 migration of living groups (audit A1-s2), indexed like B_BaseRef:
    # Immigration flows into the group (t/km2/yr) and Emig x B leaves it,
    # Emig = Emigration / B0 (SetupSimVariables, cEcoSimModel.vb:4528; EwE's
    # Ecosim does not use EmigRate for living groups). None = no migration.
    Immigration: Optional[np.ndarray] = None
    Emig: Optional[np.ndarray] = None
    # Rpath's EmigRate (emigration per unit of B), kept for the continuous
    # path only; index 0 unused. None = the Rpath object has no EmigRate.
    EmigRate: Optional[np.ndarray] = None
    # EwE6 pred/prey mediation functions (core.mediation.EweMediation, D3),
    # applied under the EwE rule; None = no mediation
    EweMediation: Optional[object] = None


@dataclass
class RsimState:
    """State variables for Ecosim simulation.

    Attributes
    ----------
    Biomass : np.ndarray
        Current biomass values
    N : np.ndarray
        Numbers (for stanza groups)
    Ftime : np.ndarray
        Foraging time multiplier
    """

    Biomass: np.ndarray
    N: np.ndarray
    Ftime: np.ndarray
    SpawnBio: Optional[np.ndarray] = None
    StanzaPred: Optional[np.ndarray] = None
    EggsStanza: Optional[np.ndarray] = None
    NageS: Optional[np.ndarray] = None
    WageS: Optional[np.ndarray] = None
    QageS: Optional[np.ndarray] = None


@dataclass
class RsimForcing:
    """Forcing matrices for environmental and biological effects.

    All matrices are (n_months x n_groups+1) where first column is "Outside".

    Attributes
    ----------
    ForcedPrey : np.ndarray
        Prey availability multiplier
    ForcedMort : np.ndarray
        Mortality multiplier
    ForcedRecs : np.ndarray
        Recruitment multiplier
    ForcedSearch : np.ndarray
        Search rate multiplier
    ForcedActresp : np.ndarray
        Active respiration multiplier
    ForcedMigrate : np.ndarray
        Migration rate
    ForcedBio : np.ndarray
        Forced biomass values (-1 = not forced)
    """

    ForcedPrey: np.ndarray
    ForcedMort: np.ndarray
    ForcedRecs: np.ndarray
    ForcedSearch: np.ndarray
    ForcedActresp: np.ndarray
    ForcedMigrate: np.ndarray
    ForcedBio: np.ndarray
    ForcedEffort: Optional[np.ndarray] = None
    # EwE link-level forcing, (months, prey, predator) multipliers: a link's
    # search rate and its vulnerable-pool inflow (ApplyAVmodifiers per link).
    # None unless an EwE scenario assigns shapes to single links.
    ForcedSearchLink: Optional[np.ndarray] = None
    ForcedVulLink: Optional[np.ndarray] = None
    # EwE-F rate forcing code 9, (months, groups): the month's multiplier of
    # a living group's Ecopath immigration flow; None = 1
    ForcedImmig: Optional[np.ndarray] = None
    # EwE6 nutrient forcing shape (EcosimScenario.NutForcingShapeID), one
    # multiplier of the total nutrient per month; None = 1
    NutForcing: Optional[np.ndarray] = None


@dataclass
class RsimFishing:
    """Fishing forcing matrices.

    Attributes
    ----------
    ForcedEffort : np.ndarray
        Monthly effort multiplier (n_months x n_gears+1)
    ForcedFRate : np.ndarray
        Annual F rate by species (n_years x n_bio+1)
    ForcedCatch : np.ndarray
        Annual forced catch by species (n_years x n_bio+1)
    """

    ForcedEffort: np.ndarray
    ForcedFRate: np.ndarray
    ForcedCatch: np.ndarray
    # Where True (per year and group) ForcedFRate / ForcedCatch replace the
    # gears' fishing on the group (EwE6 setFishTime); elsewhere they are added
    # as a clean fishery landing Outside (Rpath). None = add everywhere.
    ForcedFReplace: Optional[np.ndarray] = None


@dataclass
class RsimScenario:
    """Complete Ecosim simulation scenario.

    Attributes
    ----------
    params : RsimParams
        Dynamic simulation parameters
    start_state : RsimState
        Initial state variables
    forcing : RsimForcing
        Environmental forcing matrices
    fishing : RsimFishing
        Fishing forcing matrices
    stanzas : dict
        Multi-stanza parameters (if any)
    eco_name : str
        Ecosystem name
    start_year : int
        First year of simulation
    ecospace : EcospaceParams, optional
        Spatial ECOSPACE parameters (if None, runs non-spatial Ecosim)
    environmental_drivers : EnvironmentalDrivers, optional
        Time-varying environmental layers for habitat capacity
    """

    params: RsimParams
    start_state: RsimState
    forcing: RsimForcing
    fishing: RsimFishing
    stanzas: Optional[RsimStanzas] = None
    # Optional stanza biomass time series (filled during run if stanzas present)
    stanza_biomass: Optional[np.ndarray] = None
    eco_name: str = ""
    start_year: int = 1
    ecospace: Optional["EcospaceParams"] = (
        None  # Forward reference to avoid circular import
    )
    environmental_drivers: Optional["EnvironmentalDrivers"] = None


#: SciPy ``solve_ivp`` methods of the continuous integration pathway.
CONTINUOUS_METHODS = tuple(METHOD_NAMES)


@dataclass
class RsimOutput:
    """Output from Ecosim simulation run.

    Attributes
    ----------
    out_Biomass : np.ndarray
        Monthly biomass values (n_months x n_groups+1)
    out_Catch : np.ndarray
        Monthly catch (n_months x n_groups+1): the month-end biomass times
        the month's fishing mortality (``out_FishMort``), / 12, so forced F
        and forced catch are included (EwE6's BB x FishTime). On the
        continuous path, the month-mean biomass instead (the integral of
        F x B over the month).
    out_Gear_Catch : np.ndarray
        Monthly catch by gear link: the gears' share (effort and fleet
        mediation). A forced F has no fleet breakdown, so where it replaces
        the gears their links carry 0. Month-mean biomass on the continuous
        path, as ``out_Catch``.
    annual_Biomass : np.ndarray
        Annual biomass (n_years x n_groups+1)
    annual_Catch : np.ndarray
        Annual catch (n_years x n_groups+1)
    annual_QB : np.ndarray
        Not computed: an array of zeros in the shape of Rpath's (n_years x
        n_groups+1). Rpath 1.1.0 fills it with each group's consumption over
        its biomass in one month of the year (its MEASURE_MONTH).
    annual_Qlink : np.ndarray
        The flow on every diet link (per year), n_years x the number of
        links (``pred`` and ``prey`` name them): the mean of the year's
        twelve month-end values of Rpath's functional response. A diagnostic
        table computed apart from the run's derivative. It has the
        predator's feeding time, prey switching and Rpath's prey and search
        forcing, and leaves out the rest of what the derivative applies: the
        prey's feeding time, the overlap weights (``ScrambleSelf``,
        ``HandleSelf``), ``HandleSwitch``, and under the EwE rule set its
        handling time, its form of prey forcing, link forcing and mediation.
        With none of those in play it equals the run's consumption on the
        links between groups (measured on the three examples under the
        'rpath' rule set); with a feeding-time adjustment of 0.5 a link is
        tens of per cent off once the system moves. A link from Outside
        holds a consumer's imported diet, and 0 for a producer, where Rpath
        1.1.0 has its primary production. Ecotracer reads the same table.
        Rpath reports the value of one month of the year (its
        MEASURE_MONTH) instead of the mean.
    stanza_biomass : np.ndarray or None
        Monthly sum(N * W) of each multi-stanza group (n_months+1 x
        n_groups+1, zero for other groups); equals ``out_Biomass`` in those
        columns. None without stanzas.
    out_FishMort : np.ndarray or None
        Fishing mortality (per year) applied in each month, as the derivative
        applies it (effort, forced F and catch; EwE6's FishTime), n_months+1 x
        n_groups+1; row m is month m, row 0 the base F (FishQ at effort 1).
        Predicts catch as B x F in ``ewe_sum_of_squares``.
    out_Hden : np.ndarray or None
        EwE6's handling-time term Hden of each predator at the end of each
        month (n_months+1 x n_groups+1; row 0 the run's start, CmCo / (CmCo +
        1)). None when ``EWE_HANDLING_TIME`` is off. Recorded by ``rsim_run``;
        Ecospace keeps one Hden per patch and does not record it. On the
        continuous path, Hden solved exactly at each month's integrated end
        state, before the stanza update overwrites the stanza groups, and at
        the start state (month-1 forcing) in row 0.
    end_state : RsimState
        Final state at end of simulation
    crash_year : int
        The year of the first month end at which a living group was below a
        ten-thousandth of its base biomass (``CRASH_FRACTION``, the lower of
        Rpath's SENSE_LIMIT); -1 when none was. The run goes on after it. A
        group rarer than 1e-6 has crashed when it is at the 1e-10 at which
        the run holds biomass.
    crashed_groups : set
        The groups below that floor at that month end (Ecosim numbers, as
        in ``params.spname``); later falls are not added.
    pred : np.ndarray
        Predator names for Qlink columns
    prey : np.ndarray
        Prey names for Qlink columns
    start_state : RsimState
        Initial state (copy)
    params : dict
        Summary parameters
    solver_info : dict or None
        Continuous path only: ``method``, ``rtol``, ``atol``, ``hden_tol``,
        ``jacobian`` (``"reuse"`` or ``"solver"``), the ``corrections``
        applied, the EwE numerics switches ignored (``ignored_switches``),
        ``rhs_evals`` (every right-hand side evaluation of the run: solver,
        Jacobian columns, start checks, quadrature and output rates; the
        measure of cost) and per month (``months``) ``nfev``, ``njev``,
        ``nlu`` (as SciPy reports them: under ``"reuse"`` ``nfev`` leaves out
        the Jacobian columns and ``njev`` counts reused Jacobians too),
        ``jac_fresh`` and ``jac_reused`` (the month's Jacobians formed by
        finite differences and reused under ``"reuse"``; 0 under
        ``"solver"`` and for DOP853), ``steps``, ``last_step`` (the month's
        last full step, a diagnostic: no month's first step is set),
        ``status``, ``t_reached``, ``degraded`` (a month
        mean fell back to the start state), ``clips``, ``hden_passes_max``
        (kernel passes of the month's largest handling-time solve),
        ``kernel_check`` (the month's check of the vectorised consumption
        pass against the link loop, relative; above
        ``ecosim_continuous.KERNEL_CHECK_TOL`` a WARNING names the month)
        and ``min_state``. The options in force: ``forcing_interpolation``
        and ``fast_groups`` (model options), ``positivity`` (numerics) and
        ``qs_rate``; under ``fast_groups="quasi-steady"`` the selected
        groups ``qs_groups`` with their ``qs_base_rate`` (per year), the
        qualifying groups kept as states ``qs_excluded`` (``"forced"``,
        ``"stanza"``), ``qs_separation`` (set in month 1; None without
        quasi-steady groups), the solve's tolerance ``qs_tol`` and per month
        ``qs_inner_max`` and ``qs_fallbacks`` (None without quasi-steady
        groups). None for RK4 and AB.
    out_Catch_month_end : np.ndarray or None
        Continuous path only: EwE's booking, the month's F times the
        month-end biomass / 12 (n_months+1 x n_groups+1). None for RK4 and AB.
    """

    out_Biomass: np.ndarray
    out_Catch: np.ndarray
    out_Gear_Catch: np.ndarray
    annual_Biomass: np.ndarray
    annual_Catch: np.ndarray
    annual_QB: np.ndarray
    annual_Qlink: np.ndarray
    end_state: RsimState
    crash_year: int
    crashed_groups: set
    pred: np.ndarray
    prey: np.ndarray
    Gear_Catch_sp: np.ndarray
    Gear_Catch_gear: np.ndarray
    Gear_Catch_disp: np.ndarray
    start_state: RsimState
    params: dict
    stanza_biomass: Optional[np.ndarray] = None
    ecotracer: "EcotracerResult | None" = None
    fleet_dynamics: "FleetDynamicsResult | None" = None
    out_FishMort: Optional[np.ndarray] = None
    out_Hden: Optional[np.ndarray] = None
    solver_info: Optional[dict] = None
    out_Catch_month_end: Optional[np.ndarray] = None
    # Notes about the run for its reader (an app shows them): inputs the run
    # did not use as given, each also raised as a UserWarning
    notes: List[str] = field(default_factory=list)


def detritus_self_fates(rpath, nliving: int, ndead: int) -> dict:
    """Detritus groups whose detritus fate points to themselves.

    Returns ``{group name: fraction}`` for every dead group with a fate
    fraction > 0 to its own pool.
    """
    out = {}
    det_fate = np.asarray(rpath.DetFate, dtype=float)
    for k in range(ndead):
        row = nliving + k
        if row < det_fate.shape[0] and k < det_fate.shape[1]:
            frac = det_fate[row, k]
            if np.isfinite(frac) and frac > 0:
                out[str(rpath.Group[row])] = float(frac)
    return out


def _warn_detritus_self_fate(rpath, nliving: int, ndead: int) -> None:
    """Warn about detritus pools that flow to themselves.

    Either way the pool grows from the Ecopath balance. EwE6 (the 'ewe'
    rule) counts the fraction f of its surplus it sends to itself as biomass
    accumulation, so Ecosim starts it growing at f * surplus per year. Rpath
    (the 'rpath' rule) counts that flow as input, and in Ecosim the pool sends
    f of its whole decay (M0 * B) back to itself, so it grows by f^2 *
    surplus per year. Rpath's REco example gives a detritus pool no fate to
    itself, so the surplus leaves the system.
    """
    try:
        self_fates = detritus_self_fates(rpath, nliving, ndead)
    except Exception as e:  # diagnostics must never break a run
        logger.debug("detritus self-fate check failed: %s", e)
        return
    if self_fates:
        listed = ", ".join("%s (%g)" % (g, f) for g, f in self_fates.items())
        warnings.warn(
            "Detritus fate of a detritus group to itself: %s. Ecosim keeps that "
            "share of the pool's surplus in the pool, so it grows away from the "
            "Ecopath balance (EwE counts it as the pool's biomass "
            "accumulation). Set the group's fate to itself to 0 if the surplus "
            "should leave the system instead." % listed,
            UserWarning,
            stacklevel=3,
        )


def _warn_detritus_fishery(rpath, fish_from) -> None:
    """Warn (EwE rule) about fishing links that take from a detritus pool.

    EwE6's detritus Derivt has no fishing term (loss = Eatenof + (Emig +
    DetritusOut) x B, cEcoSimModel.vb:3121) and its discards reach detritus
    from living groups only (SimDetritusMT, vb 3154-3176), so its Ecosim
    leaves the catch in the pool and sends no discards from it, and so does
    the 'ewe' rule. Rpath (the 'rpath' rule) takes it from the pool.
    """
    types = np.asarray(rpath.type)
    fished = sorted(
        {
            int(g)
            for g in np.asarray(fish_from)[1:]
            if 0 < g <= len(types) and types[int(g) - 1] == 2
        }
    )
    if fished:
        names = ", ".join(str(rpath.Group[g - 1]) for g in fished)
        warnings.warn(
            f"Fishing on detritus group(s) {names}: EwE's Ecosim ignores fishing "
            "on a detritus pool, and so does the 'ewe' rule: the pool keeps its "
            "catch and sends no discards (the catch is still reported). Use "
            "fast_group_rule='rpath' to take the catch from the pool, as Rpath "
            "does.",
            UserWarning,
            stacklevel=3,
        )


def default_fast_group_rule(rpath, rpath_params=None) -> str:
    """The fast-group rule a model gets when none is named (roadmap D1).

    ``"ewe"`` when the model's origin, its ``compat``, is ``"ewe"`` (models
    read from EwE: ``read_ewemdb``, ``read_ewef``, ``ecobase_to_rpath``) and
    ``"rpath"`` otherwise (models built from CSV or in code). ``compat`` is
    read from ``rpath_params`` when it is given and has one, else from
    ``rpath``; a missing ``compat`` counts as ``"rpath"``.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model (or anything with a ``compat`` attribute).
    rpath_params : RpathParams, optional
        The model's parameters; their ``compat`` takes precedence.

    Returns
    -------
    str
        ``"ewe"`` or ``"rpath"``.
    """
    source = rpath
    if rpath_params is not None and hasattr(rpath_params, "compat"):
        source = rpath_params
    return "ewe" if getattr(source, "compat", "rpath") == "ewe" else "rpath"


def rsim_params(
    rpath: Rpath,
    mscramble: float = 2.0,
    mhandle: float = 1000.0,
    preyswitch: float = 1.0,
    scrambleselfwt: float = 0.0,
    handleselfwt: float = 0.0,
    steps_yr: int = 12,
    steps_m: int = 1,
    fast_group_rule: Optional[str] = None,
) -> RsimParams:
    """Convert Rpath model to Ecosim simulation parameters.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model
    mscramble : float
        Base vulnerability parameter (default 2.0 = mixed response)
    mhandle : float
        Base handling time parameter (default 1000 = off). Read under the
        'rpath' rule set only: the EwE rule set has no per-link handling
        term (its handling time is a predator's QBmax/QBo, ``cm_co``), and a
        run under it names a value set here as not applied.
    preyswitch : float
        Prey switching exponent (default 1.0 = off)
    scrambleselfwt : float
        Predator overlap weight (0 = individual, 1 = all overlap), the start
        value of every group's ``ScrambleSelf`` (applied to each link of
        that group as predator)
    handleselfwt : float
        Prey overlap weight (0 = individual, 1 = all overlap), the start
        value of every group's ``HandleSelf`` (keyed by predator, as
        ``ScrambleSelf``)
    steps_yr : int
        Timesteps per year (default 12 = monthly)
    steps_m : int
        Sub-timesteps per month (default 1)
    fast_group_rule : {"ewe", "rpath"}, optional
        Which groups are solved as fast equilibria (``NoIntegrate``) instead
        of being integrated. Default: by the model's origin (``compat``):
        ``'ewe'`` for EwE imports, ``'rpath'`` otherwise (see
        :func:`default_fast_group_rule`). ``"ewe"`` follows EwE6: a group whose
        total loss rate at the start, |loss|/B, exceeds 24 per year
        (predation + other mortality + fishing; for detritus the inflow minus
        biomass accumulation). ``"rpath"`` follows Rpath: other-mortality
        flow M0*B above 24 (use it to compare with Rpath outputs). The rule
        also sets the integrator to match: under ``"ewe"`` RK4 takes one step
        a month with the fast groups at equilibrium in every stage (EwE6
        rk4 / SetTimeSteps); under ``"rpath"`` four explicit sub-steps.
        It also picks the multi-stanza age table :func:`rsim_scenario`
        builds (``STANZA_WALFORD_PLUS_GROUP``): EwE6's, closed by a
        Ford-Walford plus group, or Rpath's.

    Returns
    -------
    RsimParams
        Parameters object for simulation

    Raises
    ------
    ValueError
        If the balanced model's groups are not in block order (living
        groups, types 0 and 1, then detritus, 2, then fleets, 3), a group
        is a mixotroph (0 < type < 1), or a group has some other type.
    """
    # Ecosim's arrays assume living groups, then detritus, then fleets; any
    # other order, a group with no block, or a mixotroph gave silently wrong
    # results
    _require_ecosim_groups(rpath.Group, rpath.type)
    if fast_group_rule is None:
        fast_group_rule = default_fast_group_rule(rpath)
    if fast_group_rule not in ("ewe", "rpath"):
        raise ValueError(
            f"fast_group_rule must be 'ewe' or 'rpath', got {fast_group_rule!r}"
        )
    nliving = rpath.NUM_LIVING
    ndead = rpath.NUM_DEAD
    ngear = rpath.NUM_GEARS
    ngroups = rpath.NUM_GROUPS
    nbio = nliving + ndead

    # 0-based indices of fleet groups (needed for gear index resolution when
    # groups are in non-canonical order)
    fleet_idx_arr = np.where(rpath.type == 3)[0]

    # Species names with "Outside" prepended
    spname = ["Outside"] + list(rpath.Group)
    spnum = np.arange(ngroups + 1)

    # Reference biomass (with leading 1.0 for Outside)
    b_baseref = np.concatenate([[1.0], rpath.Biomass])

    # Other mortality M0 = PB * (1 - EE)
    mzero = np.concatenate([[0.0], rpath.PB * (1.0 - rpath.EE)])

    # Unassimilated fraction
    unassim = np.concatenate([[0.0], rpath.Unassim])

    # Build PP_type array: 0=consumer, 1=producer, 2=detritus
    # This is based on the actual group types from the Rpath model
    pp_type = np.zeros(ngroups + 1, dtype=int)
    types = np.asarray(rpath.type, dtype=int)
    pp_type[1:] = np.where(types == 0, 0, np.where(types == 1, 1, 2))

    # Active respiration = 1 - P/Q - Unassim (for consumers)
    qb = rpath.QB.copy()
    # Replace invalid QB values (-9999 or negative) with 0 for non-consumers
    qb = np.where((qb < 0) | (qb == -9999) | np.isnan(qb), 0.0, qb)

    pb = rpath.PB
    active_resp = np.zeros(ngroups + 1)
    for i in range(nliving):
        if qb[i] > 0:
            active_resp[i + 1] = max(0, 1.0 - (pb[i] / qb[i]) - rpath.Unassim[i])

    # Foraging time parameters
    ftime_adj = np.zeros(ngroups + 1)
    # For producers (type=1), use PB as the "consumption" rate
    # For consumers (type=0), use QB
    # For detritus (type=2) and fleets (type=3), use 1.0 as default
    ftime_qbopt_values = np.where(
        rpath.type == 1,
        rpath.PB,
        np.where(
            (rpath.type == 0) & (qb > 0),
            qb,
            0.0,  # Default for detritus, fleets, or invalid QB
        ),
    )
    ftime_qbopt = np.concatenate([[1.0], ftime_qbopt_values])
    pbopt = np.concatenate([[1.0], rpath.PB])

    # NoIntegrate (fast-equilibrium) flags are set after the predator-prey and
    # fishing links exist; see _fast_group_flags below.

    # Predator-prey handling parameters
    handle_self = np.full(ngroups + 1, handleselfwt)
    scramble_self = np.full(ngroups + 1, scrambleselfwt)

    # Build predator-prey links
    # Primary production links (producers eating "Outside")
    prim_to = []
    prim_from = []
    prim_q = []

    for i in range(nliving):
        if rpath.type[i] > 0 and rpath.type[i] <= 1:  # Producer or mixotroph
            prim_to.append(i + 1)  # +1 for 0-indexing offset
            prim_from.append(0)  # From Outside
            q = rpath.PB[i] * rpath.Biomass[i]
            # Adjust for mixotrophs
            if rpath.type[i] < 1:
                q = q / rpath.GE[i] * rpath.type[i] if rpath.GE[i] > 0 else q
            prim_q.append(q)

    # Predator-prey links from diet matrix
    # NOTE: Only consumers (type=0) can be predators in the diet matrix
    pred_to = []
    pred_from = []
    pred_q = []

    dc = rpath.DC[: nliving + ndead, :nliving].copy()

    # Normalize incomplete diets to sum to 1.0 (excluding import)
    # This ensures proper mass balance at equilibrium.
    # A copy, as dc is: the scaling below must not reach the balanced model,
    # or every further build from it starts from another import fraction.
    import_row = (
        rpath.DC[-1, :nliving].copy()
        if len(rpath.DC) > nliving + ndead
        else np.zeros(nliving)
    )
    for pred_idx in range(nliving):
        if rpath.type[pred_idx] != 0:  # Skip non-consumers
            continue
        if qb[pred_idx] <= 0 or qb[pred_idx] == -9999 or np.isnan(qb[pred_idx]):
            continue

        # Calculate diet sum (excluding import)
        diet_sum = np.sum(dc[:, pred_idx])
        import_frac = import_row[pred_idx] if pred_idx < len(import_row) else 0
        total_diet = diet_sum + import_frac

        # Normalize if diet is incomplete (sums to less than 1.0)
        # This can happen with incomplete data or data entry errors
        if total_diet > 0 and abs(total_diet - 1.0) > 1e-6:
            # Normalize DC column to make total sum to 1.0
            scale_factor = 1.0 / total_diet
            dc[:, pred_idx] *= scale_factor
            import_row[pred_idx] *= scale_factor
    # Build valid predator mask: consumers (type==0) with valid QB
    valid_pred = (
        (rpath.type[:nliving] == 0)
        & (qb[:nliving] > 0)
        & (qb[:nliving] != -9999)
        & ~np.isnan(qb[:nliving])
    )
    # Find all nonzero DC entries using vectorized indexing (predator-major order)
    for pred_idx in np.where(valid_pred)[0]:
        prey_indices = np.where(dc[: nliving + ndead, pred_idx] > 0)[0]
        for prey_idx in prey_indices:
            q = dc[prey_idx, pred_idx] * qb[pred_idx] * rpath.Biomass[pred_idx]
            if q > 0:
                pred_from.append(prey_idx + 1)
                pred_to.append(pred_idx + 1)
                pred_q.append(q)

    # Handle import links: prey from Outside (index 0)
    import_valid = valid_pred & (import_row[:nliving] > 0)
    for pred_idx in np.where(import_valid)[0]:
        q = import_row[pred_idx] * qb[pred_idx] * rpath.Biomass[pred_idx]
        if q > 0:
            pred_from.append(0)  # From Outside
            pred_to.append(pred_idx + 1)
            pred_q.append(q)

    # Combine links
    prey_from = np.array([0] + prim_from + pred_from)
    prey_to = np.array([0] + prim_to + pred_to)
    qq = np.array([0.0] + prim_q + pred_q)

    numpredprey = len(qq) - 1

    # Vulnerability and handling parameters
    dd = np.full(len(qq), mhandle)
    vv = np.full(len(qq), mscramble)
    handle_switch = np.full(len(qq), preyswitch)
    handle_switch[0] = 0

    # Calculate predator and prey weights for scramble
    btmp = b_baseref

    # Rpath's scramble weights: VV is converted to a per-prey-biomass rate
    # (VV * QQ / B_prey; 0 where B_prey <= 0) before the weight formula, whose
    # denominator is then B_pred * QQ * (VV - 1), positive for VV > 1.
    aa = np.zeros(len(qq))
    vv_rate = np.zeros(len(qq))

    for i in range(1, len(qq)):
        prey_b = btmp[prey_from[i]]
        pred_b = btmp[prey_to[i]]
        if prey_b > 0:
            vv_rate[i] = vv[i] * qq[i] / prey_b
        if prey_b > 0 and pred_b > 0:
            numerator = 2.0 * qq[i] * vv_rate[i]
            denominator = vv_rate[i] * pred_b * prey_b - qq[i] * pred_b
            if abs(denominator) > EPSILON:
                aa[i] = numerator / denominator

    pred_pred_weight = aa * btmp[prey_to]
    prey_prey_weight = aa * btmp[prey_from]

    # Normalize weights
    pred_tot_weight = np.zeros(ngroups + 1)
    prey_tot_weight = np.zeros(ngroups + 1)

    for i in range(1, len(qq)):
        pred_tot_weight[prey_from[i]] += pred_pred_weight[i]
        prey_tot_weight[prey_to[i]] += prey_prey_weight[i]

    for i in range(1, len(qq)):
        if pred_tot_weight[prey_from[i]] > 0:
            pred_pred_weight[i] /= pred_tot_weight[prey_from[i]]
        if prey_tot_weight[prey_to[i]] > 0:
            prey_prey_weight[i] /= prey_tot_weight[prey_to[i]]

    # Build fishing links
    fish_from = [0]
    fish_through = [0]
    fish_q = [0.0]
    fish_to = [0]
    fish_discard = [False]

    for gear_idx in range(ngear):
        # Use fleet_idx_arr to get the actual 0-based group index of this fleet,
        # rather than assuming canonical ordering (nliving + ndead + gear_idx).
        fleet_grp_0based = int(fleet_idx_arr[gear_idx])
        fleet_grp_1based = fleet_grp_0based + 1
        for grp_idx in range(ngroups):
            landing = rpath.Landings[grp_idx, gear_idx]
            if landing > 0 and b_baseref[grp_idx + 1] > 0:
                fish_from.append(grp_idx + 1)
                fish_through.append(fleet_grp_1based)
                fish_q.append(landing / b_baseref[grp_idx + 1])
                fish_to.append(0)  # Landings go Outside
                fish_discard.append(False)

            discard = rpath.Discards[grp_idx, gear_idx]
            if discard > 0 and b_baseref[grp_idx + 1] > 0:
                if ndead == 0:
                    warnings.warn(
                        f"Discard for group {rpath.Group[grp_idx]} "
                        f"({discard:.4f}) cannot be routed: no detritus "
                        f"groups in model. Discards will be lost.",
                        UserWarning,
                        stacklevel=2,
                    )
                    # Route to Outside instead of silently vanishing
                    fish_from.append(grp_idx + 1)
                    fish_through.append(fleet_grp_1based)
                    fish_q.append(discard / b_baseref[grp_idx + 1])
                    fish_to.append(0)  # Outside
                    fish_discard.append(True)
                    continue
                # Discards go to detritus based on fate
                routed = 0.0
                for det_idx in range(ndead):
                    det_frac = (
                        rpath.DetFate[fleet_grp_0based, det_idx]
                        if fleet_grp_0based < len(rpath.DetFate)
                        else 1.0 / ndead
                    )
                    if det_frac > 0:
                        routed += det_frac
                        fish_from.append(grp_idx + 1)
                        fish_through.append(fleet_grp_1based)
                        fish_q.append(discard * det_frac / b_baseref[grp_idx + 1])
                        # Use dead global indices to avoid arithmetic/indexing ambiguity
                        fish_to.append(nliving + det_idx + 1)
                        fish_discard.append(True)
                # The share no fate routes (a fate row summing below 1, or
                # all zero) leaves the system, as in Ecopath's balance; the
                # fleet still catches it, so it keeps a fishing link
                if routed < 1.0 - 1e-9:
                    fish_from.append(grp_idx + 1)
                    fish_through.append(fleet_grp_1based)
                    fish_q.append(discard * (1.0 - routed) / b_baseref[grp_idx + 1])
                    fish_to.append(0)  # Outside
                    fish_discard.append(True)

    fish_from = np.array(fish_from)
    fish_through = np.array(fish_through)
    fish_q = np.array(fish_q)
    fish_to = np.array(fish_to)
    fish_discard = np.array(fish_discard, dtype=bool)
    if fast_group_rule == "ewe":
        _warn_detritus_fishery(rpath, fish_from)

    # Build detritus links
    det_from = [0]
    det_to = [0]
    det_frac_list = [0.0]

    # DEBUG: print per-detritus source groups from rpath.DetFate to help trace missing links
    for det_idx in range(ndead):
        sources = [
            (i, rpath.Group[i]) for i in range(ngroups) if rpath.DetFate[i, det_idx] > 0
        ]
        # Use nliving + det_idx as the detritus global group index (no +1)
        logger.debug(
            "DetFate det_idx=%s dest_global=%s sources=%s",
            det_idx,
            nliving + det_idx,
            sources,
        )

    # FIX: Use ngroups instead of nliving+ndead to include gear rows (22-24) that contribute to detritus
    for grp_idx in range(ngroups):
        for det_idx in range(ndead):
            frac = rpath.DetFate[grp_idx, det_idx]
            if frac > 0:
                det_from.append(grp_idx + 1)
                det_to.append(nliving + det_idx + 1)
                det_frac_list.append(frac)
                # DEBUG: show each det link created
                logger.debug(
                    "DETLINK: grp_idx=%s det_idx=%s frac=%s det_to=%s",
                    grp_idx,
                    det_idx,
                    frac,
                    nliving + det_idx + 1,
                )
        # Flow to outside (1 - sum of det fate)
        det_out = 1.0 - np.sum(rpath.DetFate[grp_idx, :])
        if det_out > 0:
            det_from.append(grp_idx + 1)
            det_to.append(0)
            det_frac_list.append(det_out)

    det_from = np.array(det_from)
    det_to = np.array(det_to)
    det_frac = np.array(det_frac_list)

    # DEBUG: detect detritus columns with no DetFate sources and report mapping
    try:
        dead_idx = np.arange(nliving, nliving + ndead)
        # Sum DetFate over ALL source groups including gears
        col_sums = np.sum(rpath.DetFate[:, :], axis=0)
        zero_cols = np.where(col_sums == 0)[0]
        if len(zero_cols) > 0:
            det_names = [
                rpath.Group[int(dead_idx[zc])] for zc in zero_cols if zc < len(dead_idx)
            ]
            warnings.warn(
                f"DetFate columns with zero source fractions: "
                f"cols={zero_cols.tolist()}, detritus={det_names}. "
                f"These detritus groups receive no flow from any source.",
                UserWarning,
                stacklevel=2,
            )
        # Also report which detritus columns appear in det_to mapping
        det_to_cols = np.unique(
            (det_to[(det_to > nliving) & (det_to <= nliving + ndead)] - nliving - 1)
        )
        logger.debug("DetTo mapped detritus columns (indices): %s", det_to_cols)
        logger.debug("Unique DetTo values: %s", np.unique(det_to))
    except Exception as e:
        logger.debug("DetFate diagnostic logging failed: %s", e)

    _warn_detritus_self_fate(rpath, nliving, ndead)
    # EwE6 detritus fate between pools (audit P7), for the EwE rule
    ewe_fate = ewe_detritus_fate(rpath) if fast_group_rule == "ewe" else None
    immigration_sim, emig_sim = _migration_vectors(
        rpath, b_baseref, nliving, ndead, detritus=fast_group_rule == "ewe"
    )
    no_integrate = _fast_group_flags(
        fast_group_rule,
        threshold=2.0 * steps_yr * steps_m,
        rpath=rpath,
        nliving=nliving,
        ndead=ndead,
        b_baseref=b_baseref,
        mzero=mzero,
        unassim=unassim,
        pp_type=pp_type,
        prey_from=prey_from,
        prey_to=prey_to,
        qq=qq,
        fish_from=fish_from,
        fish_to=fish_to,
        fish_q=fish_q,
        ewe_fate=ewe_fate,
        immigration=immigration_sim,
        emig=emig_sim,
    )
    det_passed_prop = det_ba = None
    if ewe_fate is not None:
        det_passed_prop, det_ba = _ewe_detritus_vectors(ewe_fate, b_baseref)

    return RsimParams(
        NUM_GROUPS=ngroups,
        NUM_LIVING=nliving,
        NUM_DEAD=ndead,
        NUM_GEARS=ngear,
        NUM_BIO=nbio,
        spname=spname,
        spnum=spnum,
        B_BaseRef=b_baseref,
        MzeroMort=mzero,
        UnassimRespFrac=unassim,
        ActiveRespFrac=active_resp,
        FtimeAdj=ftime_adj,
        FtimeQBOpt=ftime_qbopt,
        PBopt=pbopt,
        NoIntegrate=no_integrate,
        RK4_FAST_EQUILIBRIUM=(fast_group_rule == "ewe"),
        FTIME_START_OF_MONTH=(fast_group_rule == "ewe"),
        PREY_FTIME_ARENA=(fast_group_rule == "ewe"),
        STANZA_WALFORD_PLUS_GROUP=(fast_group_rule == "ewe"),
        LINK_HANDLING_TERM=(fast_group_rule == "rpath"),
        DETRITUS_MO_UNSCALED=(fast_group_rule == "ewe"),
        STANZA_STAGE_RATES=(fast_group_rule == "ewe"),
        CATCH_LOG_MEAN=(fast_group_rule == "rpath"),
        EWE_HANDLING_TIME=(fast_group_rule == "ewe"),
        EWE_MO_TOT=(fast_group_rule == "ewe"),
        # EwE6 takes one RK4 step a month (SetTimeSteps: StepsPerMonth = 1);
        # Rpath's rk4_run takes four sub-steps.
        RK4_STEPS=(1 if fast_group_rule == "ewe" else 4),
        MoPred=np.zeros(ngroups + 1),
        FtimeMax=np.full(ngroups + 1, 2.0),
        SwitchPower=np.zeros(ngroups + 1),
        RiskTime=np.zeros(ngroups + 1),
        CmCo=np.full(ngroups + 1, 1000.0),
        PaddP=np.ones(ngroups + 1),
        NutBaseFreeProp=(0.9999 if fast_group_rule == "ewe" else None),
        DetInput=_det_input_vector(rpath, ngroups),
        DetPassedProp=det_passed_prop,
        DetBA=det_ba,
        Immigration=immigration_sim,
        Emig=emig_sim,
        EmigRate=_emig_rate_vector(rpath, len(b_baseref)),
        VbK=np.zeros(ngroups + 1),
        AssimEff=np.zeros(ngroups + 1),
        HandleSelf=handle_self,
        ScrambleSelf=scramble_self,
        PreyFrom=prey_from,
        PreyTo=prey_to,
        QQ=qq,
        DD=dd,
        VV=vv,
        HandleSwitch=handle_switch,
        PredPredWeight=pred_pred_weight,
        PreyPreyWeight=prey_prey_weight,
        NumPredPreyLinks=numpredprey,
        FishFrom=fish_from,
        FishThrough=fish_through,
        FishQ=fish_q,
        FishTo=fish_to,
        NumFishingLinks=len(fish_from) - 1,
        DetFrac=det_frac,
        DetFrom=det_from,
        DetTo=det_to,
        NumDetLinks=len(det_from) - 1,
        PP_type=pp_type,
        fleet_idx=fleet_idx_arr,
        FishDiscard=fish_discard,
    )


def rsim_state(params: RsimParams) -> RsimState:
    """Create initial state vectors for simulation.

    Parameters
    ----------
    params : RsimParams
        Simulation parameters

    Returns
    -------
    RsimState
        Initial state with biomass, N, and Ftime
    """
    return RsimState(
        Biomass=params.B_BaseRef.copy(),
        N=np.zeros(params.NUM_GROUPS + 1),
        Ftime=np.ones(params.NUM_GROUPS + 1),
    )


def rsim_forcing(params: RsimParams, years: range) -> RsimForcing:
    """Create forcing matrices with default values.

    Parameters
    ----------
    params : RsimParams
        Simulation parameters
    years : range
        Years of simulation

    Returns
    -------
    RsimForcing
        Forcing matrices initialized to default values
    """
    nyrs = len(years)
    n_months = nyrs * 12
    n_groups = params.NUM_GROUPS + 1

    # Default forcing = 1.0 (no change)
    ones = np.ones((n_months, n_groups))

    return RsimForcing(
        ForcedPrey=ones.copy(),
        ForcedMort=ones.copy(),
        ForcedRecs=ones.copy(),
        ForcedSearch=ones.copy(),
        ForcedActresp=ones.copy(),
        ForcedMigrate=np.zeros((n_months, n_groups)),
        ForcedBio=np.full((n_months, n_groups), -1.0),  # -1 = not forced
        ForcedEffort=ones.copy(),
    )


def rsim_fishing(params: RsimParams, years: range) -> RsimFishing:
    """Create fishing matrices with default values.

    Parameters
    ----------
    params : RsimParams
        Simulation parameters
    years : range
        Years of simulation

    Returns
    -------
    RsimFishing
        Fishing matrices initialized to default values
    """
    nyrs = len(years)
    n_months = nyrs * 12

    # Effort matrix (monthly, for gears)
    effort = np.ones((n_months, params.NUM_GEARS + 1))

    # F rate and Catch matrices (annual, for biomass groups)
    frate = np.zeros((nyrs, params.NUM_BIO + 1))
    catch = np.zeros((nyrs, params.NUM_BIO + 1))

    return RsimFishing(
        ForcedEffort=effort,
        ForcedFRate=frate,
        ForcedCatch=catch,
    )


def _set_switch_weights(params_dict, switch_bbase=None):
    """Pre-compute EwE6's prey-switching search rates once per run.

    Adds ``SwitchA`` (and ``SwitchBbase`` when given) to a deriv_vector
    parameter dict whose ``SwitchPower`` is positive for some predator.
    """
    from pypath.core.ecosim_deriv import prey_switch_weights

    sp = params_dict.get("SwitchPower")
    if sp is None or not np.any(np.asarray(sp, dtype=float) > 0):
        return
    b0 = params_dict["Bbase"] if switch_bbase is None else switch_bbase
    params_dict["SwitchA"] = prey_switch_weights(
        params_dict["VV"], params_dict["QQbase"], b0
    )
    if switch_bbase is not None:
        params_dict["SwitchBbase"] = np.asarray(switch_bbase, dtype=float)


def _forced_fishing_rate(fishing_obj, year_idx, biomass, n_groups):
    """Forced fishing mortality of one month and where it replaces the gears.

    Rpath's ForcedFRate / ForcedCatch and EwE's forced F / forced catch, as a
    rate per group: F + catch / B, the catch part capped at 3 (EwE6
    setFishTime), with B at the start of the month. Returns (rate, replace)
    arrays of length ``n_groups + 1``, or (None, None) when nothing is forced.
    """
    frate = getattr(fishing_obj, "ForcedFRate", None)
    fcatch = getattr(fishing_obj, "ForcedCatch", None)
    if frate is None and fcatch is None:
        return None, None
    rate = np.zeros(n_groups + 1)
    replace = np.zeros(n_groups + 1, dtype=bool)
    if frate is not None and year_idx < len(frate):
        row = np.nan_to_num(np.asarray(frate[year_idx], dtype=float))
        m = min(len(row), n_groups + 1)
        rate[:m] += np.maximum(row[:m], 0.0)
    if fcatch is not None and year_idx < len(fcatch):
        row = np.nan_to_num(np.asarray(fcatch[year_idx], dtype=float))
        m = min(len(row), n_groups + 1)
        b = np.asarray(biomass, dtype=float)[:m]
        with np.errstate(divide="ignore", invalid="ignore"):
            catch_rate = np.where(
                (row[:m] > 0) & (b > 0),
                np.minimum(row[:m] / np.where(b > 0, b, 1.0), 3.0),
                0.0,
            )
        rate[:m] += catch_rate
    flags = getattr(fishing_obj, "ForcedFReplace", None)
    if flags is not None and year_idx < len(flags):
        row = np.asarray(flags[year_idx], dtype=bool)
        m = min(len(row), n_groups + 1)
        replace[:m] = row[:m]
    rate[0] = 0.0
    replace[0] = False
    if not np.any(rate > 0) and not np.any(replace):
        return None, None
    return rate, replace


def _set_assimilation_efficiency(params: "RsimParams") -> None:
    """EwE6 CalculateAssimilationEfficiencies: AssimEff = GE0 * (PB + 3 K) / PB.

    With UseVarPQ the gross efficiency is GE = AssimEff * Z / (Z + 3 K), so
    it equals the Ecopath GE0 = PB / QB at the base mortality Z = PB. Groups
    without a positive K keep 0 and a fixed GE.
    """
    vbk = params.VbK
    if vbk is None:
        return
    n = len(vbk)
    assim = np.zeros(n)
    for i in range(1, min(n, params.NUM_LIVING + 1)):
        pb = float(params.PBopt[i])
        qb = float(params.FtimeQBOpt[i])
        if vbk[i] > 0 and pb > 0 and qb > 0 and params.PP_type[i] == 0:
            assim[i] = (pb / qb) * (pb + 3.0 * vbk[i]) / pb
    params.AssimEff = assim


def _fast_group_flags(
    rule: str,
    threshold: float,
    rpath: Rpath,
    nliving: int,
    ndead: int,
    b_baseref: np.ndarray,
    mzero: np.ndarray,
    unassim: np.ndarray,
    pp_type: np.ndarray,
    prey_from: np.ndarray,
    prey_to: np.ndarray,
    qq: np.ndarray,
    fish_from: np.ndarray,
    fish_to: np.ndarray,
    fish_q: np.ndarray,
    ewe_fate: Optional[EweDetritusFate] = None,
    immigration: Optional[np.ndarray] = None,
    emig: Optional[np.ndarray] = None,
) -> np.ndarray:
    """NoIntegrate flags (1 = solved at equilibrium, 0 = integrated).

    ``"ewe"``: EwE6's rule (cEcoSimModel.SetTimeSteps): a group is not
    integrated when its total loss rate at the start, |loss|/B, exceeds the
    threshold (24 /yr for monthly steps). For living groups the loss is
    predation + other mortality + fishing + emigration (Emig x B, ``emig``).
    For detritus EwE's loss is
    consumption + export*B, and the export rate is set at the start to close
    the detritus budget, so the loss equals the inflow minus the biomass
    accumulation: other-mortality and unassimilated flows routed by the
    detritus fate, plus discards, plus the detritus import (DtImp enters the
    export rate, cEcoSimModel.vb:3207). A fishery on a pool counts neither
    as the pool's loss nor, through its discards, as another pool's inflow,
    as the derivative ignores it (R6). With ``ewe_fate`` (EwE's detritus
    routing) the inflow includes what the other pools pass on and the
    biomass accumulation the share a pool sends to itself. Evaluated at the
    Ecopath base, which is where EwE evaluates its first derivative.

    ``"rpath"``: Rpath's rule, other-mortality flow M0*B above the threshold
    (a detritus pool with slow turnover is integrated like any other group).
    """
    n = len(b_baseref)
    nbio = nliving + ndead
    if rule == "rpath":
        flags = np.where(np.nan_to_num(mzero) * b_baseref > threshold, 1, 0)
        flags[0] = 0
        return flags

    mzero = np.nan_to_num(np.asarray(mzero, dtype=float))
    loss = np.zeros(n)
    consumption = np.zeros(n)
    for k in range(1, len(qq)):
        if prey_from[k] > 0:  # links from Outside are primary production
            loss[prey_from[k]] += qq[k]
            consumption[prey_to[k]] += qq[k]
    eaten = loss[1 : nliving + 1] > 0  # base predation (StartEatenOf > 0)
    # A fishery on a detritus pool is ignored by EwE's Derivt and by the EwE
    # rule's derivative, with its discards (R6): left out of the pool's loss
    # and of the inflow of the pool its discards go to
    from_pool = (np.asarray(fish_from) > nliving) & (np.asarray(fish_from) <= nbio)
    for k in range(1, len(fish_q)):
        if not from_pool[k]:
            loss[fish_from[k]] += fish_q[k] * b_baseref[fish_from[k]]
    # EwE's first Derivt loses moTot, which at the base is mo except for an
    # eaten group with mo <= 0: 1e-20 (CalcBaseAdditiveMort, vb 3807-3815)
    living_mo = mzero[1 : nliving + 1]
    living_mo = np.where(eaten & (living_mo <= 0), 0.0, living_mo)
    loss[1 : nliving + 1] += living_mo * b_baseref[1 : nliving + 1]
    # and emigration, Emig x B (Derivt, vb 3081): a balanced group's loss is
    # then its production, as Ecopath lowered its mo by the emigration
    if emig is not None:
        loss[1 : nliving + 1] += (
            np.asarray(emig, dtype=float)[1 : nliving + 1] * b_baseref[1 : nliving + 1]
        )

    ba = np.nan_to_num(np.asarray(getattr(rpath, "BA", np.zeros(n - 1)), dtype=float))
    det_fate = np.asarray(rpath.DetFate, dtype=float)
    for det_idx in range(ndead):
        d = nliving + det_idx + 1
        inflow = 0.0
        for i in range(nliving):
            frac = det_fate[i, det_idx] if i < det_fate.shape[0] else 0.0
            if frac > 0:
                inflow += (
                    mzero[i + 1] * b_baseref[i + 1]
                    + unassim[i + 1] * consumption[i + 1]
                ) * frac
        for k in range(1, len(fish_q)):
            if fish_to[k] == d and not from_pool[k]:
                inflow += fish_q[k] * b_baseref[fish_from[k]]
        det_input = getattr(rpath, "DetInput", None)
        if det_input is not None and d - 1 < len(det_input):
            inflow += float(np.nan_to_num(det_input[d - 1]))
        if ewe_fate is not None:
            for src in range(ndead):
                if src != det_idx:
                    inflow += (
                        ewe_fate.passed_on[nliving + src]
                        * det_fate[nliving + src, det_idx]
                    )
            # detritus migration (vb 3119-3121, 3206): Immig joins the inflow;
            # the pool loses Eatenof + (Emig + DetritusOut) x B, which is
            # inflow - BA unless Emig x B exceeds the surplus
            eaten_d = loss[d]
            if immigration is not None:
                inflow += float(immigration[d])
            emig_d = float(emig[d]) if emig is not None else 0.0
            surplus = inflow - ewe_fate.ba[d - 1] - eaten_d
            b0 = b_baseref[d]
            if b0 > 0 and surplus / b0 - emig_d < 1e-20:
                loss[d] = eaten_d + (emig_d + 1e-20) * b0
            else:
                loss[d] = inflow - ewe_fate.ba[d - 1]
            continue
        loss[d] = inflow - (ba[d - 1] if d - 1 < len(ba) else 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(b_baseref > 0, np.abs(loss) / b_baseref, 0.0)
    flags = np.where(rate > threshold, 1, 0)
    flags[0] = 0
    flags[nbio + 1 :] = 0
    return flags


def _mo_tot_params(params: "RsimParams"):
    """``_mo_tot_setup`` for the derivative, or None when moTot = mo for
    every group (all predation mortality additive and no eaten group with a
    negative mo). EwE-rule only (``EWE_MO_TOT``): the 'rpath' rule reports
    and ignores PaddP < 1 and keeps a negative mo."""
    paddp = getattr(params, "PaddP", None)
    if not getattr(params, "EWE_MO_TOT", False):
        if paddp is not None and np.any(np.asarray(paddp, dtype=float) < 1.0):
            logger.warning(
                "AdditivePredMort below 1 needs the EwE rule "
                "(fast_group_rule='ewe'); predation mortality is taken as additive"
            )
        return None
    mo_max, qh, start = setup = _mo_tot_setup(params)
    mo = np.nan_to_num(np.asarray(params.MzeroMort, dtype=float))
    living = np.zeros(len(mo), dtype=bool)
    living[1 : params.NUM_LIVING + 1] = True
    if np.any(qh != 0.0) or np.any(living & (start > 0) & (mo < 0)):
        return setup
    return None


def _mo_tot_setup(params: "RsimParams"):
    """EwE6's base other mortality (CalcBaseAdditiveMort, cEcoSimModel.vb
    3802-3816), as rsim vectors ``(mo_max, qh, start_eaten_of)``. The
    derivative takes moTot = moMax / (1 + Qh x Eatenof / StartEatenOf) in
    place of mo for every eaten group (Derivt, vb 3058-3081).

    StartEatenOf is the base predation on a group (sum of its base link
    flows); M2_0 = StartEatenOf / B0. Where StartEatenOf > 0 and mo > 0:
    moMax = mo + M2_0 x (1 - PaddP) and Qh = moMax / mo - 1, so moTot = mo
    when PaddP = 1. Where mo <= 0 (EE > 1): EwE's moMax = 1e-20 and Qh = 0,
    so an eaten group loses no other mortality. PaddP above 1 counts as 1,
    as before (EwE's formula would raise mortality with predation).
    """
    n = params.NUM_GROUPS + 1
    paddp = getattr(params, "PaddP", None)
    paddp = np.ones(n) if paddp is None else np.minimum(np.asarray(paddp, float), 1.0)
    start = np.zeros(n)
    for k in range(1, len(params.PreyFrom)):
        prey = int(params.PreyFrom[k])
        if 0 < prey <= params.NUM_LIVING:
            start[prey] += float(params.QQ[k])
    mo = np.nan_to_num(np.asarray(params.MzeroMort, dtype=float))
    b0 = np.asarray(params.B_BaseRef, dtype=float)
    mo_max = np.where(mo > 0, mo, 1e-20)
    qh = np.zeros(n)
    ok = (paddp < 1.0) & (start > 0) & (mo > 0) & (b0 > 0)
    mo_max[ok] = mo[ok] + start[ok] / b0[ok] * (1.0 - paddp[ok])
    qh[ok] = mo_max[ok] / mo[ok] - 1.0
    return mo_max, qh, start


def _migration_vectors(
    rpath, b_baseref: np.ndarray, nliving: int, ndead: int = 0, detritus: bool = False
):
    """EwE6 Ecosim migration as rsim vectors, or (None, None) without any.

    Immigration is the Ecopath flow; Emig = Emigration / B0 for living groups
    (cEcoSimModel.vb:4528), which leaves EmigRate out (R4); a model with
    ``emig_rate_in_ecosim`` (EwE-F) takes EmigRate where no Emigration flow
    is entered, as EwE-F's Ecosim does. With ``detritus``
    (the EwE rule) detritus groups move too: Immigration joins the pool's
    inflow and Emig = EmigRate where only a rate is entered, else Emigration
    / B0 (vb 4535; Rpath.EmigRate is 0 where Emigration is entered). The
    'rpath' rule reports and ignores detritus migration.
    """
    n = len(b_baseref)
    immig = np.asarray(getattr(rpath, "Immigration", np.zeros(0)), dtype=float)
    emigration = np.asarray(getattr(rpath, "Emigration", np.zeros(0)), dtype=float)
    emig_rate = np.asarray(getattr(rpath, "EmigRate", np.zeros(0)), dtype=float)
    if len(immig) != n - 1 or len(emigration) != n - 1:
        return None, None
    if len(emig_rate) != n - 1:
        emig_rate = np.zeros(n - 1)
    dead = slice(nliving, nliving + ndead)
    det_moves = bool(
        np.any(immig[dead] != 0)
        or np.any(emigration[dead] != 0)
        or np.any(emig_rate[dead] != 0)
    )
    if det_moves and not detritus:
        logger.warning(
            "Detritus migration is moved by the EwE rule only "
            "(fast_group_rule='ewe'); ignored"
        )
    rate_living = bool(getattr(rpath, "emig_rate_in_ecosim", False))
    living_moves = bool(
        np.any(immig[:nliving] != 0)
        or np.any(emigration[:nliving] != 0)
        or (rate_living and np.any(emig_rate[:nliving] > 0))
    )
    if not living_moves and not (det_moves and detritus):
        return None, None
    immigration_sim = np.zeros(n)
    emig_sim = np.zeros(n)
    living = slice(1, nliving + 1)
    immigration_sim[living] = immig[:nliving]
    with np.errstate(divide="ignore", invalid="ignore"):
        emig_sim[living] = np.where(
            b_baseref[living] > 0, emigration[:nliving] / b_baseref[living], 0.0
        )
        if rate_living:
            # EwE-F: a group with only a rate entered emigrates at that rate
            rate_only = (emigration[:nliving] == 0) & (emig_rate[:nliving] > 0)
            emig_sim[living] = np.where(
                rate_only, emig_rate[:nliving], emig_sim[living]
            )
        if detritus:
            det = slice(nliving + 1, nliving + ndead + 1)
            immigration_sim[det] = immig[dead]
            by_flow = np.where(
                b_baseref[det] > 0, emigration[dead] / b_baseref[det], 0.0
            )
            no_base = (b_baseref[det] <= 0) & (emigration[dead] != 0)
            if np.any(no_base):
                logger.warning(
                    "Detritus groups %s have Emigration but no start biomass; "
                    "Emig = Emigration / B0 is left out (EwE divides by 0)",
                    list(np.nonzero(no_base)[0] + nliving + 1),
                )
            emig_sim[det] = np.where(emig_rate[dead] > 0, emig_rate[dead], by_flow)
    return immigration_sim, emig_sim


def _emig_rate_vector(rpath, n: int):
    """Rpath.EmigRate as an rsim vector (index 0 unused), or None."""
    rate = getattr(rpath, "EmigRate", None)
    if rate is None:
        return None
    rate = np.asarray(rate, dtype=float)
    if len(rate) == 0:
        return None
    out = np.zeros(n)
    m = min(len(rate), n - 1)
    out[1 : m + 1] = np.nan_to_num(rate[:m], nan=0.0)
    return out


def _ewe_detritus_vectors(
    ewe_fate: EweDetritusFate, b_baseref: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """EwE6's DetPassedProp (passed-on flow / B0) and BA as rsim vectors."""
    passed = np.concatenate([[0.0], ewe_fate.passed_on])
    with np.errstate(divide="ignore", invalid="ignore"):
        prop = np.where(b_baseref > 0, passed / b_baseref, 0.0)
    prop[0] = 0.0
    return prop, np.concatenate([[0.0], ewe_fate.ba])


def _det_input_vector(rpath, ngroups: int) -> np.ndarray:
    """Rpath.DetInput as an rsim vector (index 0 = Outside)."""
    out = np.zeros(ngroups + 1)
    det_input = np.asarray(getattr(rpath, "DetInput", np.zeros(0)), dtype=float)
    if len(det_input) == ngroups:
        out[1:] = np.nan_to_num(det_input, nan=0.0)
    return out


#: The keys of ``rsim_scenario``'s ``scenario_overrides``; each is read there.
SCENARIO_OVERRIDE_KEYS = (
    "ftime_adjust",
    "ftime_max",
    "foraging_time_lower_limit",
    "mo_pred",
    "risk_time",
    "vv_overrides",
    "pb_maxs",
    "switch_power",
    "cm_co",
    "padd_p",
    "vbk",
    "use_var_pq",
    "nut_base_free_prop",
    "nut_forcing",
    "rate_forcing",
)


def _check_override_keys(scenario_overrides: Optional[dict]) -> None:
    """Refuse a key ``rsim_scenario`` would not read.

    An unknown key was dropped without a word, so a misspelt one left the
    default in place.
    """
    unknown = [k for k in (scenario_overrides or {}) if k not in SCENARIO_OVERRIDE_KEYS]
    if not unknown:
        return
    message = (
        f"scenario_overrides: unknown key {', '.join(repr(k) for k in unknown)}. "
        f"The keys are {', '.join(SCENARIO_OVERRIDE_KEYS)}."
    )
    if "forced_bio" in unknown:
        message += (
            " A biomass is forced through the scenario's forcing matrix: "
            'adjust_forcing(scenario, "ForcedBio", ...).'
        )
    raise ValueError(message)


def rsim_scenario(
    rpath: Rpath,
    rpath_params: RpathParams,
    years: range = range(1, 101),
    vulnerability: float = 2.0,
    scenario_overrides: dict = None,
    fast_group_rule: Optional[str] = None,
) -> RsimScenario:
    """Create a complete Ecosim scenario.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model
    rpath_params : RpathParams
        Original model parameters
    years : range
        Years to simulate; ``years[0]`` becomes the scenario's
        ``start_year``, where every ``rsim_run`` starts
    vulnerability : float, optional
        Base vulnerability parameter (default 2.0 = mixed response)
        Controls predator-prey functional response:
        - 1.0 = donor control (top-down)
        - 2.0 = mixed control
        - Higher values = more bottom-up control
    scenario_overrides : dict, optional
        EwE scenario-level settings, as the readers of EwE and EwE-F models
        hand them over. A "group dict" maps a group's 0-based position in
        the model to a value. Keys (:data:`SCENARIO_OVERRIDE_KEYS`; any
        other key is refused):
        - 'ftime_adjust': group dict of FtimeAdjust, the feeding time
          adjustment rate
        - 'ftime_max': group dict of the largest relative feeding time
        - 'foraging_time_lower_limit': the smallest relative feeding time
        - 'mo_pred': group dict of the predator effect on other mortality
        - 'risk_time': group dict of the predator effect on feeding time
        - 'vv_overrides': dict mapping (prey_0based, pred_0based) -> VV value
        - 'pb_maxs': group dict of a producer's largest relative P/B
        - 'switch_power': group dict of the prey switching power
        - 'cm_co': group dict of QBmax/QB0 (handling time under the EwE rule)
        - 'padd_p': group dict of the additive share of predation mortality
        - 'vbk': group dict of the von Bertalanffy K
        - 'use_var_pq': whether P/Q varies with mortality (EwE's UseVarPQ)
        - 'nut_base_free_prop': EwE's NutBaseFreeProp (EWE rule only)
        - 'nut_forcing': monthly factors on EwE's total nutrient, from the
          first simulated month; months past its end take 1
        - 'rate_forcing': list of ``(code, prey, predator, monthly values)``
          with Ecosim (1-based) indices, applied by
          :func:`pypath.core.forcing.apply_rate_forcing`

        A biomass is forced through the scenario's forcing matrix, not here:
        ``adjust_forcing(scenario, "ForcedBio", ...)``.
    fast_group_rule : {"ewe", "rpath"}, optional
        Passed to :func:`rsim_params`. Default: by the model's origin
        (``compat``): ``'ewe'`` for EwE imports, ``'rpath'`` otherwise. The
        ``compat`` of ``rpath_params`` takes precedence over the balanced
        model's (:func:`default_fast_group_rule`); an explicit rule wins.

    Returns
    -------
    RsimScenario
        Complete scenario ready for simulation

    Raises
    ------
    ValueError
        If ``years`` has fewer than 2 years, or the balanced model's groups
        are not in block order: living groups (types 0 and 1), then
        detritus (2), then fleets (3); or a group is a mixotroph (0 < type
        < 1). Ecopath balances such models; Ecosim refuses them (see
        :func:`rsim_params`). Also if ``scenario_overrides`` holds a key
        that is not one of :data:`SCENARIO_OVERRIDE_KEYS`.
    """
    if len(years) < 2:
        raise ValueError("Years must be a range of at least 2 years")
    _check_override_keys(scenario_overrides)

    if fast_group_rule is None:
        fast_group_rule = default_fast_group_rule(rpath, rpath_params)
    params = rsim_params(
        rpath, mscramble=vulnerability, fast_group_rule=fast_group_rule
    )
    # Apply scenario-level overrides from EwE database
    if scenario_overrides:
        # Apply FtimeAdjust per group
        if "ftime_adjust" in scenario_overrides:
            for g, val in scenario_overrides["ftime_adjust"].items():
                ecosim_idx = g + 1  # 0-based group -> 1-based ecosim index
                if ecosim_idx < len(params.FtimeAdj):
                    params.FtimeAdj[ecosim_idx] = val

        # Apply VV overrides from forcing matrix
        if "vv_overrides" in scenario_overrides:
            vv_dict = scenario_overrides["vv_overrides"]
            for lk in range(len(params.PreyFrom)):
                prey_g = params.PreyFrom[lk] - 1  # ecosim -> 0-based
                pred_g = params.PreyTo[lk] - 1
                if (prey_g, pred_g) in vv_dict:
                    params.VV[lk] = vv_dict[(prey_g, pred_g)]

        # EwE6 maximum relative P/B of producers (EcosimScenarioGroup.Pbmaxs):
        # production PBmaxs*PB*B / (1 + (PBmaxs-1)*B/B0) is Rpath's producer
        # link with VV = PBmaxs / (PBmaxs - 1); PBmaxs <= 1 is linear.
        if scenario_overrides.get("pb_maxs"):
            for g, pbmax in scenario_overrides["pb_maxs"].items():
                if pbmax is None or not np.isfinite(pbmax):
                    continue
                prod = g + 1
                if not (0 < prod < len(params.PP_type)) or params.PP_type[prod] != 1:
                    continue
                vv = pbmax / (pbmax - 1.0) if pbmax > 1.0 + 1e-9 else 1e10
                for lk in range(1, len(params.PreyFrom)):
                    if params.PreyFrom[lk] == 0 and params.PreyTo[lk] == prod:
                        params.VV[lk] = vv

        # EwE6 Ecosim options (per group: 0-based model index -> value)
        for key, attr in (
            ("mo_pred", "MoPred"),
            ("ftime_max", "FtimeMax"),
            ("vbk", "VbK"),
            ("switch_power", "SwitchPower"),
            ("risk_time", "RiskTime"),
            ("cm_co", "CmCo"),
            ("padd_p", "PaddP"),
        ):
            if scenario_overrides.get(key):
                arr = getattr(params, attr)
                for g, val in scenario_overrides[key].items():
                    if val is None or not np.isfinite(val):
                        continue
                    ecosim_idx = g + 1
                    if 0 < ecosim_idx < len(arr):
                        arr[ecosim_idx] = float(val)
        if "use_var_pq" in scenario_overrides:
            params.UseVarPQ = bool(scenario_overrides["use_var_pq"])
        if (
            scenario_overrides.get("nut_base_free_prop") is not None
            and params.NutBaseFreeProp is not None
        ):
            params.NutBaseFreeProp = float(scenario_overrides["nut_base_free_prop"])
        if scenario_overrides.get("foraging_time_lower_limit") is not None:
            params.ForagingTimeLowerLimit = float(
                scenario_overrides["foraging_time_lower_limit"]
            )
        _set_assimilation_efficiency(params)

    # Preserve optional instrumentation and debug controls set on the
    # original RpathParams object by copying them onto the generated
    # rsim params object. This allows callers/tests to attach
    # 'INSTRUMENT_GROUPS' or 'instrument_callback' to the rpath_params
    # and have them available during simulation without changing
    # existing callsites.
    try:
        for _attr in (
            "INSTRUMENT_GROUPS",
            "VERBOSE_DEBUG",
            "instrument_callback",
            "spname",
            "INSTRUMENT_ASSUME_1BASED",
            "model",
        ):
            if hasattr(rpath_params, _attr):
                setattr(params, _attr, getattr(rpath_params, _attr))
    except Exception as e:
        logger.debug("attribute transfer from rpath_params failed: %s", e)

    state = rsim_state(params)
    forcing = rsim_forcing(params, years)
    fishing = rsim_fishing(params, years)
    # EwE nutrient forcing: one factor per month on the total nutrient;
    # months past the series' end take 1 (no forcing)
    if scenario_overrides and scenario_overrides.get("nut_forcing") is not None:
        series = np.asarray(scenario_overrides["nut_forcing"], dtype=float)
        nut = np.ones(forcing.ForcedBio.shape[0])
        n = min(len(series), len(nut))
        nut[:n] = series[:n]
        forcing.NutForcing = nut

    # Stanza handling: initialize if rpath_params contains stanza definitions
    stanzas = None
    if has_stanza_tables(getattr(rpath_params, "stanzas", None)):
        try:
            # RpathParams keeps the stanza tables as DataFrames; convert them
            # once and hand the same object to both steps, because
            # rpath_stanzas writes the age structure that rsim_stanzas reads.
            # ecosim_stanza_params returns an EcosimStanzaParams it is given
            # as it is: copy it, so the scenario's table (and rule) never
            # lands in the user's object.
            stanza_params = copy.deepcopy(
                ecosim_stanza_params(rpath_params.stanzas, rpath_params.model)
            )
            # rpath_stanzas writes stanza Biomass/QB into the model table.
            # Work on a copy so building a scenario never edits the user's
            # balanced inputs. To use Rpath's workflow, call
            # rpath_stanzas(params) before rpath(params).
            work = copy.copy(rpath_params)
            work.model = rpath_params.model.copy()
            table_rule = (
                "ewe"
                if getattr(params, "STANZA_WALFORD_PLUS_GROUP", False)
                else "rpath"
            )
            rpath_stanzas(work, stanza_params=stanza_params, rule=table_rule)
            stanzas = rsim_stanzas(work, state, params, stanza_params=stanza_params)
        except Exception as e:
            logger.warning(
                "Multi-stanza setup failed; Ecosim runs without the stanza "
                "age structure: %s",
                e,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            stanzas = None

    scenario = RsimScenario(
        params=params,
        start_state=state,
        forcing=forcing,
        fishing=fishing,
        stanzas=stanzas,
        eco_name=rpath.eco_name,
        start_year=years[0],
    )
    if scenario_overrides and scenario_overrides.get("rate_forcing"):
        from pypath.core.forcing import apply_rate_forcing

        apply_rate_forcing(scenario, scenario_overrides["rate_forcing"])
    return scenario


def _normalize_fishing_input(fishing_obj, n_groups):
    """Normalize fishing input into a dict with expected keys.

    Accepts either a dict-like or a dataclass and returns a dict with
    'FishFrom', 'FishThrough', 'FishQ' and 'FishingMort'."""
    if isinstance(fishing_obj, dict):
        fish_from = fishing_obj.get("FishFrom", [])
        fish_through = fishing_obj.get("FishThrough", [])
        fish_q = fishing_obj.get("FishQ", np.array([0.0]))
    else:
        fish_from = getattr(fishing_obj, "FishFrom", [])
        fish_through = getattr(fishing_obj, "FishThrough", [])
        fish_q = getattr(fishing_obj, "FishQ", np.array([0.0]))

    fishing_dict = {
        "FishFrom": fish_from,
        "FishThrough": fish_through,
        "FishQ": fish_q,
        "FishingMort": np.zeros(n_groups),
    }
    # compute base fishing mortality
    try:
        for i in range(1, len(fishing_dict["FishFrom"])):
            grp = int(fishing_dict["FishFrom"][i])
            fishing_dict["FishingMort"][grp] += fishing_dict["FishQ"][i]
    except Exception as e:
        logger.debug("fishing mortality normalization failed: %s", e)

    return fishing_dict


STANZA_START_MISMATCH_RTOL = 0.01


def _stanza_start_consistent(
    stanza_idx, entered, derived, params, *, stacklevel: int = 3
) -> bool:
    """Whether every stanza group's entered biomass is its age structure.

    Ecosim starts each stanza group at sum(N * W) of its age structure (Rpath
    SplitSetPred). When the Ecopath biomass was not derived from that
    structure (typed by hand, or computed by EwE with a derivation PyPath
    does not reproduce), the two disagree, and a run that starts from the
    age structure leaves the Ecopath balance at once: LT2022's Blue mussel
    juveniles would start at 5.3 instead of 15, their death flow to a
    detritus pool that turns over 2800 times a year disappears, and the
    food web collapses. So the age structure is only used when it
    reproduces the entered biomass within ``STANZA_START_MISMATCH_RTOL``;
    otherwise this warns and the caller runs without it. ``stacklevel`` goes
    to ``warnings.warn``: the default 3 names the caller's caller, and
    ``_run_setup`` passes 4 so that the warning names ``rsim_run``'s caller.
    """
    names = getattr(params, "spname", None)
    bad = []
    for i, b_in, b_age in zip(stanza_idx, entered, derived):
        scale = max(abs(b_in), 1e-30)
        if abs(b_age - b_in) / scale > STANZA_START_MISMATCH_RTOL:
            name = names[i] if names is not None and i < len(names) else str(i)
            bad.append("%s %.4g -> %.4g" % (name, b_in, b_age))
    if not bad:
        return True
    warnings.warn(
        "Multi-stanza biomass differs from its age structure by more than "
        "%.0f%% (entered -> age structure): %s. Ecosim runs without the stanza "
        "age structure: these groups keep their Ecopath biomass and have no "
        "age-structured recruitment. Derive the stanza biomasses with "
        "rpath_stanzas() before balancing (Rpath), or check the stanza growth "
        "and mortality parameters (EwE: K, Z = P/B)."
        % (STANZA_START_MISMATCH_RTOL * 100, "; ".join(bad)),
        UserWarning,
        stacklevel=stacklevel,
    )
    return False


def _check_run_years(scenario: RsimScenario, years) -> None:
    """Refuse ``years`` that do not start at the scenario's first year.

    A run reads forcing, effort and annual fishing from the scenario's first
    month on and uses only ``len(years)``, so a range starting later would
    silently rerun the first years' forcing. ``scenario.start_year`` is the
    first year (``rsim_scenario`` sets it to ``years[0]``).
    """
    if len(years) == 0:
        return
    first = getattr(scenario, "start_year", 1)
    if years[0] != first:
        raise ValueError(
            f"years must start at the scenario's first year ({first}), got a "
            f"range starting at {years[0]}. Only runs from the scenario's "
            f"first year are supported: pass years=range({first}, {first} + n) "
            "to run the first n years, or omit years to run the whole scenario."
        )


#: The forcing matrices a run reads one row of in every month. The others
#: (ForcedPrey, ForcedSearch, ForcedMort, the effort, the nutrient and link
#: forcing) take their neutral value past their end.
_READ_EVERY_MONTH = ("ForcedBio", "ForcedMigrate", "ForcedRecs", "ForcedActresp")


def _check_run_length(scenario: RsimScenario, n_months: int) -> None:
    """Refuse a run of more months than the scenario's forcing holds.

    A scenario is built for a number of years and its matrices have one row
    for each of their months. A longer run went on until one of them had no
    row left and ended in a bare ``IndexError``.
    """
    rows = {
        name: len(matrix)
        for name in _READ_EVERY_MONTH
        if (matrix := getattr(scenario.forcing, name, None)) is not None
    }
    if not rows or n_months <= min(rows.values()):
        return
    asked = n_months // 12
    if len(set(rows.values())) == 1:
        first = getattr(scenario, "start_year", 1)
        held = min(rows.values()) // 12
        raise ValueError(
            f"the scenario holds {held} years of forcing and a run of {asked} "
            "years was asked. A run cannot go past the scenario's end: build "
            "the scenario for the longer period, "
            f"rsim_scenario(..., years=range({first}, {first + asked}))."
        )
    short = ", ".join(f"{name} {n}" for name, n in rows.items() if n < n_months)
    raise ValueError(
        f"a run of {n_months} months reads one row of forcing a month, and "
        f"the scenario's matrices hold fewer rows: {short}."
    )


def _warn_forced_fishing_on_pools(scenario: RsimScenario) -> None:
    """Warn (EwE rule) when ForcedFRate or ForcedCatch is set on a detritus
    pool: the EwE rule ignores fishing on a pool, as EwE6 does (R6). These
    arrays are set after the scenario is built, so ``rsim_params``' warning
    cannot see them."""
    params = scenario.params
    if getattr(params, "DetPassedProp", None) is None:
        return
    nl, n_bio = params.NUM_LIVING, params.NUM_LIVING + params.NUM_DEAD
    forced = np.zeros(n_bio + 1, dtype=bool)
    for name in ("ForcedFRate", "ForcedCatch"):
        arr = getattr(scenario.fishing, name, None)
        if arr is None:
            continue
        arr = np.nan_to_num(np.atleast_2d(np.asarray(arr, dtype=float)))
        m = min(arr.shape[1], n_bio + 1)
        forced[:m] |= np.any(arr[:, :m] > 0.0, axis=0)
    pools = [g for g in range(nl + 1, n_bio + 1) if forced[g]]
    if pools:
        spname = getattr(params, "spname", None)
        names = ", ".join(
            str(spname[g]) if spname is not None and g < len(spname) else str(g)
            for g in pools
        )
        warnings.warn(
            f"Forced F or forced catch on detritus group(s) {names}: the 'ewe' "
            "rule ignores it, as EwE's Ecosim ignores fishing on a detritus "
            "pool (the catch is still reported). Use fast_group_rule='rpath' "
            "to take it from the pool, as Rpath does.",
            UserWarning,
            stacklevel=4,
        )


#: A group has crashed when its biomass is below this fraction of its base
#: biomass (the lower of Rpath's SENSE_LIMIT).
CRASH_FRACTION = 1e-4


def _crash_floor(base: np.ndarray) -> np.ndarray:
    """The biomass below which each group counts as crashed.

    ``base`` is the groups' base biomass (``B_BaseRef``; index 0 is
    Outside). The result has its shape: a run sets ``crash_year`` to the
    year of the first month end at which a living group is below its floor,
    and ``crashed_groups`` to the groups below theirs at that month end.
    Both month loops (Python and compiled) read this array.
    """
    # TODO(maintainer): the rule is yours to choose. This one is Rpath's
    # lower sense limit, a ten-thousandth of the group's own base biomass.
    base = np.asarray(base, dtype=float)
    floor = CRASH_FRACTION * base
    # The month loop holds biomass at EPSILON, so a group whose floor lies
    # below that can never be seen under it: found at EPSILON it has crashed.
    # A group that starts there has nowhere to fall and is never reported.
    held_at = EPSILON * (1.0 + 1e-9)
    return np.where(base > 10.0 * EPSILON, np.maximum(floor, held_at), 0.0)


def _first_crash(
    out_biomass: np.ndarray, floor: np.ndarray, n_living: int, start_year: int
) -> Tuple[int, set]:
    """``crash_year`` and ``crashed_groups`` from a run's monthly biomass.

    ``out_biomass`` has a row for the start and one for each month's end,
    ``floor`` is ``_crash_floor``'s. For a run that keeps no count of its
    own while it steps (a run on a grid): the month loops of ``rsim_run``
    apply the same rule month by month. A biomass that is not a number
    counts as fallen: the month loops hold such a value at the engine's
    floor, where a group that has a floor is found below it.
    """
    living = slice(1, n_living + 1)
    biomass = np.asarray(out_biomass, dtype=float)[1:, living]
    limit = np.asarray(floor, dtype=float)[living]
    low = (biomass < limit) | (~np.isfinite(biomass) & (limit > 0))
    months = np.nonzero(low.any(axis=1))[0]
    if months.size == 0:
        return -1, set()
    first = int(months[0])
    groups = {int(g) + 1 for g in np.nonzero(low[first])[0]}
    return start_year + first // 12, groups


@dataclass
class RunSetup:
    """The per-run inputs that ``rsim_run``'s paths share (``_run_setup``).

    ``params_dict`` and ``fishing_dict`` are the derivative's dicts and
    ``state`` the start biomass after the stanza start. ``stanzas`` is the
    scenario's stanza object, ``stanza_state`` its age structure (None when
    the run goes without it) and ``stanza_idx`` the stanza groups. ``ftime``
    is a copy of ``start_state.Ftime``, which the run updates in place;
    ``risk0`` is RiskTime's base predation risk (None when RiskTime is
    off) and ``handling`` ``_ewe_handling_setup``'s ``(hden0, hden_start,
    cmco_qb)`` or None. ``params_dict["_hden"]`` is ``hden_start``, EwE's
    start value, before the run's start-of-run derivative advances it.
    ``crash_floor`` is each group's biomass below which it has crashed
    (``_crash_floor``).
    """

    params_dict: dict
    fishing_dict: dict
    state: np.ndarray
    n_months: int
    n_years: int
    n_groups: int
    stanzas: Optional[RsimStanzas]
    stanza_state: Optional[RsimStanzaState]
    stanza_idx: np.ndarray
    ftime: np.ndarray
    risk0: Optional[np.ndarray]
    handling: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]
    crash_floor: np.ndarray


def _without_stanza_forced_biomass(
    scenario: RsimScenario,
) -> Tuple[RsimScenario, List[str]]:
    """The scenario without biomass forcing of its multi-stanza groups.

    The stanza update rebuilds a stanza group's biomass from its age
    structure each month, so forced biomass cannot hold there; applied
    within the month's step it only shifts the other groups (up to 16 % in
    two years on Central Baltic) and can make an Adams-Bashforth run
    diverge. Such forcing is dropped, with a warning naming the groups
    (Rpath 1.2.0 refuses it, EwE 6 applies it). The caller's scenario is
    not changed: a shallow copy carries a copy of the forcing. Returns the
    scenario to run and the notes for the run's output.
    """
    stanzas = scenario.stanzas
    if stanzas is None or int(getattr(stanzas, "n_split", 0) or 0) <= 0:
        return scenario, []
    n_groups = int(scenario.params.NUM_GROUPS)
    if check_stanza_arrays(stanzas, n_groups):
        return scenario, []  # no age structure: the groups run as simple ones
    forced_bio = np.asarray(scenario.forcing.ForcedBio, dtype=float)
    stanza_idx = stanza_group_indices(stanzas)
    groups = [
        int(g)
        for g in stanza_idx
        if g < forced_bio.shape[1] and np.any(forced_bio[:, g] > 0)
    ]
    if not groups:
        return scenario, []
    # _run_setup runs the stanza groups as simple ones when their age
    # structure does not reproduce the entered biomass; their forcing then
    # holds, so it stays (the same test, without its warning)
    state = np.asarray(scenario.start_state.Biomass, dtype=float).copy()
    trial = state.copy()
    split_set_pred(stanzas, RsimStanzaState.from_base(stanzas, n_groups), trial)
    for i in stanza_idx:
        scale = max(abs(state[i]), 1e-30)
        if abs(trial[i] - state[i]) / scale > STANZA_START_MISMATCH_RTOL:
            return scenario, []
    names = [str(scenario.params.spname[g]).strip() for g in groups]
    note = (
        f"Biomass forcing of the multi-stanza groups {names} is dropped: their "
        "biomass comes from the stanza age structure each month, so it cannot "
        "be forced (EwE 6 applies such forcing, Rpath 1.2.0 refuses it)"
    )
    warnings.warn(note, UserWarning, stacklevel=3)
    cleared = forced_bio.copy()
    cleared[:, groups] = -1.0
    out = copy.copy(scenario)
    out.forcing = copy.copy(scenario.forcing)
    out.forcing.ForcedBio = cleared
    return out, [note]


def _with_own_effort(scenario: RsimScenario) -> RsimScenario:
    """The scenario with its own copy of the effort matrix.

    Fleet dynamics set each fleet's effort month by month and write it into
    ``fishing.ForcedEffort``, where the next month reads it. A run with them
    takes a shallow copy of the scenario that carries a copy of its fishing
    object and of that matrix, so the effort stays the run's own: the
    caller's scenario, which a later run reads, keeps its effort as it was.
    """
    out = copy.copy(scenario)
    out.fishing = copy.copy(scenario.fishing)
    out.fishing.ForcedEffort = np.array(scenario.fishing.ForcedEffort, copy=True)
    return out


def _notes_on_unapplied_options(scenario: RsimScenario) -> List[str]:
    """Notes on what the scenario carries and a run does not apply.

    A run reads the scenario's forcing and fishing matrices. What
    ``set_parameter_ramp``, ``set_environmental_forcing`` and
    ``set_recruitment_model`` store on the scenario is not among them, so
    it changes no run by itself: a ramp and an environmental forcing have
    no way into a run, and a recruitment model acts only through the
    recruitment multipliers it was written into
    (``apply_recruitment_to_forcing``). Each such option is named in a
    warning, and the notes go with the run's output. So are the parameters
    of :func:`_notes_on_unread_parameters`.

    A recruitment model is named only while every recruitment multiplier is
    1. The multipliers do not say whose values they hold, so once one of
    them differs (a database's egg production series, another model written
    in), a model that was not written in is not told apart and gets no note.
    """
    notes = []
    ramps = getattr(scenario, "ramps", None)
    if ramps:
        names = ", ".join(f"{group}.{parameter}" for group, parameter in ramps)
        notes.append(
            f"The parameter ramps ({names}) are not applied: a run reads the "
            "scenario's forcing and fishing matrices only. Write a ramp's "
            "values into them (adjust_forcing, adjust_fishing) for it to act"
        )
    forcings = getattr(scenario, "_environmental_forcings", None)
    if forcings:
        names = ", ".join(str(name) for name in forcings)
        notes.append(
            f"The environmental forcings ({names}) are not applied: a run "
            "reads the scenario's forcing and fishing matrices only. Write "
            "their factors into them (adjust_forcing) for them to act"
        )
    models = getattr(scenario, "_recruitment_models", None)
    if models and np.all(np.asarray(scenario.forcing.ForcedRecs) == 1.0):
        names = ", ".join(str(name) for name in models)
        notes.append(
            f"The recruitment models ({names}) are not applied: they act "
            "through the recruitment multipliers, which are all 1. Write "
            "them in with apply_recruitment_to_forcing, month by month"
        )
    notes.extend(_notes_on_unread_parameters(scenario.params))
    for note in notes:
        warnings.warn(note, UserWarning, stacklevel=3)
    return notes


#: ``rsim_params``'s ``mhandle``: handling time off.
_HANDLING_OFF = 1000.0


def _notes_on_unread_parameters(params: RsimParams) -> List[str]:
    """Notes on parameters that hold a value a run will not use.

    Three of Rpath's run options are stored under their names and read by
    nothing here, and the per-link handling time belongs to the Rpath rule
    set only. Each is named when it holds something other than the value
    that means "off", which is the only time it could have been expected
    to act.
    """
    notes = []
    burn = getattr(params, "BURN_YEARS", -1)
    if burn is not None and burn > 0:
        # without burn-in years Rpath does not read the limits either
        limits = np.asarray(getattr(params, "SENSE_LIMIT", (1e-4, 1e4)), dtype=float)
        notes.append(
            f"BURN_YEARS ({burn}) and SENSE_LIMIT ({limits[0]:g}, {limits[-1]:g}) "
            "are not applied: Rpath ends a run whose biomass leaves base x "
            "SENSE_LIMIT during the burn-in years; this run has no such "
            "check and goes on to its end (see crash_year for a collapse)"
        )
    coupled = getattr(params, "COUPLED", 1)
    if coupled is not None and coupled != 1:
        notes.append(
            f"COUPLED = {coupled} is not applied: the run keeps predators "
            "and prey coupled, where Rpath would run each group as a "
            "production model of its own"
        )
    if not getattr(params, "LINK_HANDLING_TERM", True):
        handling = np.asarray(params.DD, dtype=float)[1:]
        n_set = int(np.sum(handling != _HANDLING_OFF))
        if n_set:
            notes.append(
                f"The handling time set on {n_set} links (DD other than "
                f"{_HANDLING_OFF:g}) is not applied: the EwE rule set has no "
                "per-link handling term. It acts under "
                'fast_group_rule="rpath"; under the EwE rule set handling '
                "time is a predator's QBmax/QBo (the cm_co override)"
            )
    return notes


def _run_setup(
    scenario: RsimScenario, years: Optional[range] = None, *, mediation=None
) -> RunSetup:
    """``rsim_run``'s run setup, shared by its integration paths.

    Builds the derivative's ``params_dict`` and ``fishing_dict``, the start
    state with the stanza start applied, the feeding-time copy, RiskTime's
    base risk and EwE's handling-time start. The side effects are
    ``rsim_run``'s: it logs, may warn, normalises
    ``params.INSTRUMENT_GROUPS`` and exports the instrumentation fallbacks
    to ``ecosim_deriv``. ``params_dict["_det_out"]`` (EwE detritus fate)
    starts as NaN and ``params_dict["_hden"]`` at EwE's start value; the
    caller runs EwE's start-of-run steps.
    """
    params = scenario.params
    forcing = scenario.forcing
    fishing_obj = scenario.fishing
    # Build a normalized dict view of fishing to pass to derivative/integrator
    fishing_dict = _normalize_fishing_input(fishing_obj, params.NUM_GROUPS + 1)

    # Fishing link arrays (FishFrom/FishThrough/FishQ) live on params, not
    # on the fishing object.  Ensure they are present in fishing_dict so
    # deriv_vector can compute per-link fishing mortality correctly.
    if not fishing_dict.get("FishFrom", []):
        fishing_dict["FishFrom"] = getattr(params, "FishFrom", np.array([0]))
        fishing_dict["FishThrough"] = getattr(params, "FishThrough", np.array([0]))
        fishing_dict["FishQ"] = getattr(params, "FishQ", np.array([0.0]))

    # Determine years to run
    if years is None:
        n_months = forcing.ForcedBio.shape[0]
        n_years = n_months // 12
    else:
        _check_run_years(scenario, years)
        n_years = len(years)
        n_months = n_years * 12
    _check_run_length(scenario, n_months)
    _warn_forced_fishing_on_pools(scenario)

    n_groups = params.NUM_GROUPS + 1

    # Initialize state
    state = scenario.start_state.Biomass.copy()

    # Multi-stanza groups (Rpath SplitUpdate / SplitSetPred): their biomass
    # is the sum over the age structure, which is advanced monthly with the
    # realised mortality and food intake of the stanza's group.
    stanzas_obj = scenario.stanzas
    stanza_state = None
    stanza_idx = np.zeros(0, dtype=int)
    if stanzas_obj is not None and stanzas_obj.n_split > 0:
        problems = check_stanza_arrays(stanzas_obj, params.NUM_GROUPS)
        if problems:
            logger.warning(
                "Multi-stanza arrays are incomplete; Ecosim runs without the "
                "stanza age structure: %s",
                "; ".join(problems),
            )
        else:
            stanza_state = RsimStanzaState.from_base(stanzas_obj, params.NUM_GROUPS)
            stanza_idx = stanza_group_indices(stanzas_obj)
            # Rpath starts each run with SplitSetPred on the start state. The
            # age structure is used only if it reproduces the Ecopath
            # biomass; otherwise the run would start off the balance.
            trial = state.copy()
            split_set_pred(stanzas_obj, stanza_state, trial)
            if _stanza_start_consistent(
                stanza_idx,
                state[stanza_idx],
                trial[stanza_idx],
                scenario.params,
                stacklevel=4,
            ):
                state = trial
            else:
                stanza_state = None
                stanza_idx = np.zeros(0, dtype=int)
    _stanza_set = set(int(i) for i in stanza_idx)
    # Build params dict for derivative and matrix computations
    params_dict = {
        "NUM_GROUPS": params.NUM_GROUPS,
        "NUM_LIVING": params.NUM_LIVING,
        "NUM_DEAD": params.NUM_DEAD,
        "NUM_GEARS": params.NUM_GEARS,
        "PB": params.PBopt,
        "QB": params.FtimeQBOpt,
        # A copy: the run adjusts M0 for small residuals, and those
        # adjustments must not leak into scenario.params (a second run of the
        # same scenario would otherwise start from different M0).
        "M0": params.MzeroMort.copy(),
        "Unassim": params.UnassimRespFrac,
        "ActiveLink": _build_active_link_matrix(params),
        "VV": _build_link_matrix(params, params.VV),
        "DD": _handling_matrix(params),
        "QQbase": _build_link_matrix(params, params.QQ),
        "Bbase": params.B_BaseRef,
        "PP_type": params.PP_type,
        "NoIntegrate": params.NoIntegrate,
        # Include fish discard mappings so deriv_vector sees them when params is a dict
        "FishFrom": getattr(params, "FishFrom", np.array([])),
        "FishTo": getattr(params, "FishTo", np.array([])),
        "FishQ": getattr(params, "FishQ", np.array([])),
        "fleet_idx": getattr(params, "fleet_idx", None),
        # Rpath detritus links (DetFrom -> DetTo with DetFrac): deriv_vector
        # uses Rpath's link-based detritus budget when these are present.
        "DetLinkFrom": getattr(params, "DetFrom", None),
        "DetLinkTo": getattr(params, "DetTo", None),
        "DetLinkFrac": getattr(params, "DetFrac", None),
        # Producers gain through their link from group 0, as in Rpath
        "RpathPrimaryProduction": True,
        "MetabolismModel": getattr(params, "MetabolismModel", None),
        "MetabolicTemperature": getattr(params, "MetabolicTemperature", None),
        "MetabolicBodyMass": getattr(params, "MetabolicBodyMass", None),
        "RK4_FAST_EQUILIBRIUM": getattr(params, "RK4_FAST_EQUILIBRIUM", True),
        "PREY_FTIME_ARENA": getattr(params, "PREY_FTIME_ARENA", False),
        "MoPred": getattr(params, "MoPred", None),
        "DETRITUS_MO_UNSCALED": getattr(params, "DETRITUS_MO_UNSCALED", False),
        # EwE6 nutrient limitation of primary production (None = off)
        "NutBaseFreeProp": getattr(params, "NutBaseFreeProp", None),
        "UseVarPQ": getattr(params, "UseVarPQ", False),
        "VbK": getattr(params, "VbK", None),
        "AssimEff": getattr(params, "AssimEff", None),
        "SwitchPower": getattr(params, "SwitchPower", None),
        "DetInput": getattr(params, "DetInput", None),
        # EwE6 detritus fate between pools (audit P7; None = Rpath links)
        "DetPassedProp": getattr(params, "DetPassedProp", None),
        "DetBA": getattr(params, "DetBA", None),
        # EwE6 migration of living groups (A1-s2; None = none)
        "Immigration": getattr(params, "Immigration", None),
        "Emig": getattr(params, "Emig", None),
        "EmigRate": getattr(params, "EmigRate", None),
        "EweMediation": getattr(params, "EweMediation", None),
        # EwE6 other mortality moTot (None = mo for every group)
        "_mo_tot": _mo_tot_params(params),
    }
    _set_switch_weights(params_dict)

    # Pre-compute sparse link arrays for the consumption kernel so that
    # deriv_vector can skip inactive prey-predator pairs entirely.
    from pypath.core.link_array import ActiveLinkArray

    _links = ActiveLinkArray.from_bool_matrix(params_dict["ActiveLink"])
    params_dict["_link_prey"] = _links.prey
    params_dict["_link_pred"] = _links.pred

    params_dict.update(_overlap_settings(params))
    params_dict["COUPLED"] = 1

    if mediation is not None:
        params_dict["_mediation"] = mediation

    # Propagate IBM groups if any functional groups are IBM-managed.
    if hasattr(params, "ibm_groups"):
        params_dict["ibm_groups"] = params.ibm_groups

    # Propagate optional debugging/instrumentation control flags from the
    # RpathParams object to the params dict so deriv_vector can use them
    # when running in dict-mode. This is useful for targeted runtime
    # instrumentation without changing function signatures.
    try:
        if hasattr(params, "INSTRUMENT_GROUPS"):
            params_dict["INSTRUMENT_GROUPS"] = getattr(params, "INSTRUMENT_GROUPS")
            try:
                logger.debug(
                    "DEBUG-INSTR COPY: params.INSTRUMENT_GROUPS attr=%r type=%s",
                    getattr(params, "INSTRUMENT_GROUPS", None),
                    type(getattr(params, "INSTRUMENT_GROUPS", None)),
                )
            except Exception as e:
                logger.debug("instrumentation debug logging failed: %s", e)

        # Normalize instrument group names (strings) to 0-based indices using
        # the scenario's spname mapping so instrumentation payloads use the same
        # numeric indexing expected by unit tests.
        try:
            ig = params_dict.get("INSTRUMENT_GROUPS", None)
            spname = params_dict.get("spname", None)
            if ig is not None and spname is not None and isinstance(ig, (list, tuple)):
                normalized = []
                for g in ig:
                    if isinstance(g, str):
                        # Prefer mapping against original model 'Group' order when available
                        try:
                            model_df = getattr(params, "model", None)
                            if (
                                model_df is not None
                                and "Group" in model_df.columns
                                and g in model_df["Group"].values
                            ):
                                normalized.append(int(list(model_df["Group"]).index(g)))
                                continue
                        except Exception as e:
                            logger.debug("instrument group normalization failed: %s", e)
                        # Fallback: use spname mapping (spname includes leading 'Outside')
                        if g in spname:
                            sidx = spname.index(g)
                            if sidx > 0:  # convert to 0-based group index
                                normalized.append(sidx - 1)
                    else:
                        try:
                            normalized.append(int(g))
                        except Exception as e:
                            logger.debug("instrument group normalization failed: %s", e)
                if normalized:
                    normalized_sorted = sorted(set(normalized))
                    params_dict["INSTRUMENT_GROUPS"] = normalized_sorted
                    # Also write back normalization to the params attribute
                    try:
                        setattr(params, "INSTRUMENT_GROUPS", normalized_sorted)
                    except Exception as e:
                        logger.debug("instrument group normalization failed: %s", e)
                        try:
                            params["INSTRUMENT_GROUPS"] = normalized_sorted
                        except Exception as e:
                            logger.debug("instrument group normalization failed: %s", e)
                    try:
                        logger.debug(
                            "DEBUG-INSTR-MAP: ig_raw=%s normalized=%s model_present=%s",
                            ig,
                            normalized_sorted,
                            model_df is not None,
                        )
                    except Exception as e:
                        logger.debug("instrumentation debug logging failed: %s", e)
        except Exception as e:
            logger.debug("instrument group normalization failed: %s", e)
        if hasattr(params, "VERBOSE_DEBUG"):
            params_dict["VERBOSE_DEBUG"] = getattr(params, "VERBOSE_DEBUG")
        # Also include the species name mapping so deriv_vector can resolve
        # names (e.g., 'Seabirds') into indices for instrumentation.
        if hasattr(params, "spname"):
            params_dict["spname"] = getattr(params, "spname")
        # Also propagate the original model DataFrame when available so
        # deriv_vector can prefer the model-defined group ordering for
        # name->index mapping during instrumentation resolution.
        if hasattr(params, "model"):
            try:
                params_dict["model"] = getattr(params, "model")
            except Exception as e:
                logger.debug("model propagation to params_dict failed: %s", e)
        # Propagate an optional instrumentation callback function (callable)
        # so integration routines can report compact instrumentation data to
        # the outside world without changing function signatures.
        if hasattr(params, "MONTHLY_M0_ADJUST"):
            params_dict["MONTHLY_M0_ADJUST"] = getattr(params, "MONTHLY_M0_ADJUST")

        # callers/tests without relying on global I/O.
        if hasattr(params, "instrument_callback"):
            orig_cb = getattr(params, "instrument_callback")

            # Wrap the user-provided callback to ensure the first instrumentation
            # callback uses the caller-specified attribute-based INSTRUMENT_GROUPS
            # mapping when available. This avoids race conditions where RK4
            # warmup payloads may resolve names differently (spname vs model).
            def _wrapped_cb(payload):
                try:
                    if not getattr(_wrapped_cb, "first_called", False):
                        _wrapped_cb.first_called = True
                        attr_ig = getattr(params, "INSTRUMENT_GROUPS", None)
                        if isinstance(attr_ig, (list, tuple)) and payload.get(
                            "method"
                        ) in ("AB", "RK4"):
                            resolved = []
                            model_df = getattr(params, "model", None)
                            spname = getattr(params, "spname", None)
                            for g in attr_ig:
                                if isinstance(g, str):
                                    try:
                                        if (
                                            model_df is not None
                                            and "Group" in model_df.columns
                                            and g in model_df["Group"].values
                                        ):
                                            resolved.append(
                                                int(list(model_df["Group"]).index(g))
                                            )
                                            continue
                                    except Exception as e:
                                        logger.debug(
                                            "callback group resolution failed: %s", e
                                        )
                                    if spname is not None and g in spname:
                                        sidx = spname.index(g)
                                        if sidx > 0:
                                            resolved.append(sidx - 1)
                                else:
                                    try:
                                        resolved.append(int(g))
                                    except Exception as e:
                                        logger.debug(
                                            "callback group resolution failed: %s", e
                                        )
                            if resolved:
                                try:
                                    payload["groups"] = resolved
                                except Exception as e:
                                    logger.debug(
                                        "callback group resolution failed: %s", e
                                    )
                except Exception as e:
                    logger.debug("callback group resolution failed: %s", e)
                return orig_cb(payload)

            params_dict["instrument_callback"] = _wrapped_cb
        # Additional debug visibility for tests: print presence of callback
        try:
            logger.debug(
                "DEBUG-RUN: params hasattr instrument_callback=%s params_dict_has_cb=%s",
                hasattr(params, "instrument_callback"),
                "instrument_callback" in params_dict,
            )
            try:
                logger.debug(
                    "DEBUG-RUN: params.INSTRUMENT_GROUPS (attr)=%s params_dict['INSTRUMENT_GROUPS']=%s",
                    getattr(params, "INSTRUMENT_GROUPS", None),
                    params_dict.get("INSTRUMENT_GROUPS", None),
                )
            except Exception as e:
                logger.debug("callback group resolution failed: %s", e)
        except Exception as e:
            logger.debug("callback group resolution failed: %s", e)
    except Exception as e:
        logger.debug("callback group resolution failed: %s", e)

    # Debug: always log what's in params_dict for INSTRUMENT_GROUPS to catch
    # cases where it might be present due to other code paths or defaults.
    try:
        logger.debug(
            "DEBUG-INSTR-PARAMSDICT initial INSTRUMENT_GROUPS = %r",
            params_dict.get("INSTRUMENT_GROUPS", None),
        )
    except Exception as e:
        logger.debug("callback group resolution failed: %s", e)

    # Migration helper: accept legacy numeric 1-based INSTRUMENT_GROUPS on the
    # params object or dict. Convert to 0-based indices and emit a
    # DeprecationWarning so callers can update. This ensures integrator code
    # always sees a normalized numeric list.
    try:
        ig = params_dict.get("INSTRUMENT_GROUPS", None)
        # Explicit opt-in: only auto-convert numeric legacy 1-based groups when the
        # caller explicitly requests it via INSTRUMENT_ASSUME_1BASED.
        assume_flag = params_dict.get("INSTRUMENT_ASSUME_1BASED", False) or getattr(
            params, "INSTRUMENT_ASSUME_1BASED", False
        )
        if ig is not None:
            # check for numeric-only lists/tuples
            if isinstance(ig, (list, tuple)) and all(
                isinstance(x, (int, float, np.integer)) for x in ig
            ):
                nums = [int(x) for x in ig]
                if (
                    assume_flag
                    and nums
                    and all(1 <= v <= params.NUM_GROUPS for v in nums)
                    and min(nums) >= 1
                ):
                    import warnings as _warnings

                    _warnings.warn(
                        "Numeric INSTRUMENT_GROUPS indices are expected to be 0-based. "
                        "Detected probable 1-based indices — converting to 0-based for now. "
                        "Please update your code to use 0-based indices.",
                        DeprecationWarning,
                        stacklevel=4,
                    )
                    normalized = [v - 1 for v in nums]
                    params_dict["INSTRUMENT_GROUPS"] = normalized
                    # Also write back to params object if it has the attribute
                    try:
                        if hasattr(params, "INSTRUMENT_GROUPS"):
                            setattr(params, "INSTRUMENT_GROUPS", normalized)
                    except Exception as e:
                        logger.debug("verbose instrumentation config failed: %s", e)
                    try:
                        if params_dict.get("VERBOSE_INSTRUMENTATION"):
                            logger.debug(
                                "DEBUG-INSTR-MIGRATE: converted numeric 1-based %s -> %s",
                                nums,
                                normalized,
                            )
                    except Exception as e:
                        logger.debug("verbose instrumentation config failed: %s", e)
    except Exception as e:
        logger.debug("verbose instrumentation config failed: %s", e)

    # Provide a module-level fallback for instrumentation callback resolution.
    # Some callsites attach the callback as an attribute on the params object;
    # ensure integrator code can still find it by exporting it to the
    # ecosim_deriv module as `_last_instrument_callback`.
    try:
        import pypath.core.ecosim_deriv as _ed

        if hasattr(params, "instrument_callback"):
            _ed._last_instrument_callback = getattr(params, "instrument_callback")
            try:
                logger.debug("exported instrument_callback to ecosim_deriv")
            except Exception as e:
                logger.debug("verbose instrumentation config failed: %s", e)
            try:
                logger.debug(
                    "DEBUG-RUN: exported _last_instrument_callback=%s",
                    _ed._last_instrument_callback,
                )
            except Exception as e:
                logger.debug("verbose instrumentation config failed: %s", e)
        # Export original INSTRUMENT_GROUPS attribute (if present) so integrator
        # can consult the canonical caller-specified groups in legacy callsites
        # where the list was attached as an attribute on the params object.
        try:
            # Ensure attribute-based INSTRUMENT_GROUPS is normalized to numeric 0-based
            attr_ig = getattr(params, "INSTRUMENT_GROUPS", None)
            if isinstance(attr_ig, (list, tuple)) and attr_ig:
                # Map string names to model-based indices if available
                try:
                    model_df = getattr(params, "model", None)
                    normalized_attr = []
                    for g in attr_ig:
                        if (
                            isinstance(g, str)
                            and model_df is not None
                            and "Group" in model_df.columns
                            and g in model_df["Group"].values
                        ):
                            normalized_attr.append(
                                int(list(model_df["Group"]).index(g))
                            )
                        elif (
                            isinstance(g, str)
                            and getattr(params, "spname", None) is not None
                            and g in params.spname
                        ):
                            sidx = params.spname.index(g)
                            if sidx > 0:
                                normalized_attr.append(sidx - 1)
                        else:
                            try:
                                normalized_attr.append(int(g))
                            except Exception as e:
                                logger.debug(
                                    "verbose instrumentation config failed: %s", e
                                )
                    if normalized_attr:
                        try:
                            setattr(
                                params,
                                "INSTRUMENT_GROUPS",
                                sorted(set(normalized_attr)),
                            )
                            attr_ig = getattr(params, "INSTRUMENT_GROUPS")
                        except Exception as e:
                            logger.debug("verbose instrumentation config failed: %s", e)
                except Exception as e:
                    logger.debug("verbose instrumentation config failed: %s", e)
            _ed._last_instrument_groups = getattr(params, "INSTRUMENT_GROUPS", None)
            # Also export a module-level fallback variable so deriv_vector can
            # pick up attribute-based instrumentation when only the params
            # object had the attribute set (legacy code paths).
            try:
                globals()["_last_instrument_groups"] = _ed._last_instrument_groups
            except Exception as e:
                logger.debug("verbose instrumentation config failed: %s", e)
            if _ed._last_instrument_groups is not None:
                if params_dict.get("VERBOSE_INSTRUMENTATION"):
                    logger.debug(
                        "exported _last_instrument_groups=%s",
                        _ed._last_instrument_groups,
                    )
        except Exception as e:
            logger.debug("verbose instrumentation config failed: %s", e)
    except Exception as e:
        logger.debug("verbose instrumentation config failed: %s", e)

    # Debug: log summary of NoIntegrate array for verification
    try:
        noint = np.asarray(params_dict.get("NoIntegrate"))
        logger.debug("NoIntegrate array length=%d sample=%s", len(noint), noint[:10])
        logger.debug("NoIntegrate true count=%d", int(np.sum(noint != 0)))
    except Exception as e:
        logger.debug("verbose instrumentation config failed: %s", e)

    # Build fishing dict
    fishing_dict = {
        "FishFrom": params.FishFrom,
        "FishThrough": params.FishThrough,
        "FishQ": params.FishQ,
        "FishingMort": np.zeros(n_groups),  # Base fishing mortality (no effort scaling)
    }

    # Calculate base fishing mortality (without effort scaling)
    for i in range(1, len(params.FishFrom)):
        grp = params.FishFrom[i]
        fishing_dict["FishingMort"][grp] += params.FishQ[i]

    # Ftime is dynamically adjusted when FtimeAdj > 0.
    # Initialize from start state; updated each month based on consumption.
    _ftime_current = scenario.start_state.Ftime.copy()
    _has_ftime_adj = np.any(params.FtimeAdj > 0)
    # EwE6 RiskTime: the base predation risk StartEatenOf / B0 + mo of each
    # group, with StartEatenOf the base consumption of the group by living
    # predators (cEcoSimModel.vb 3313, 3787-3792).
    _risk_time = getattr(params, "RiskTime", None)
    _has_risk = (
        _has_ftime_adj
        and _risk_time is not None
        and bool(np.any(np.asarray(_risk_time) > 0))
    )
    _risk_mo = np.asarray(params.MzeroMort, dtype=float)
    _risk0 = None
    if _has_risk:
        _eaten0 = np.zeros(params.NUM_GROUPS + 1)
        for _lk in range(1, len(params.PreyFrom)):
            _py, _pd = int(params.PreyFrom[_lk]), int(params.PreyTo[_lk])
            if _py > 0 and 0 < _pd <= params.NUM_LIVING:
                _eaten0[_py] += params.QQ[_lk]
        _b0 = np.asarray(params.B_BaseRef, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            _risk0 = np.where(_b0 > 0, _eaten0 / _b0, 0.0) + _risk_mo + 1e-10

    # Debug: log fishing link summary before starting loop
    try:
        if len(params.FishFrom) > 0:
            logger.debug(
                "starting simulation months=%s FishFrom=%s FishQ=%s FishThrough=%s ForcedEffort_sample=%s",
                n_months,
                params.FishFrom,
                params.FishQ,
                params.FishThrough,
                (
                    fishing_obj.ForcedEffort[0]
                    if len(fishing_obj.ForcedEffort) > 0
                    else None
                ),
            )
    except Exception as e:
        logger.debug("fishing link debug failed: %s", e)

    # EwE6 DetritusOut, set by the first derivative after FirstTime is armed
    if params_dict["DetPassedProp"] is not None:
        params_dict["_det_out"] = np.full(n_groups, np.nan)
    # EwE6 handling time (D5): the base search rates carry Dzero = Hden0 =
    # CmCo / (CmCo - 1) (InitialState, cEcoSimModel.vb 3286, 3383), but a run
    # starts from Hden = CmCo / (CmCo + 1), followed by one Derivt at the
    # start biomass (SetTimeSteps, vb 2761-2770); Hden is then carried between
    # the derivative calls of the integration. Consumers with QB > 0 and
    # CmCo > 1 only.
    _handling = _ewe_handling_setup(params, n_groups)
    if _handling is not None:
        _hden0, _hden_start, _cmco_qb = _handling
        params_dict["_hden0"] = _hden0
        params_dict["_hden"] = _hden_start
        params_dict["_cmco_qb"] = _cmco_qb

    return RunSetup(
        params_dict=params_dict,
        fishing_dict=fishing_dict,
        state=state,
        n_months=n_months,
        n_years=n_years,
        n_groups=n_groups,
        stanzas=stanzas_obj,
        stanza_state=stanza_state,
        stanza_idx=stanza_idx,
        ftime=_ftime_current,
        risk0=_risk0,
        handling=_handling,
        crash_floor=_crash_floor(np.asarray(params.B_BaseRef, dtype=float)),
    )


def _stanza_pred_ratio(setup: RunSetup) -> np.ndarray:
    """StanzaPred / baseStanzaPred for stanza groups, NaN elsewhere.

    Only for a run with the age structure (``setup.stanza_state`` set).
    """
    stanzas, stanza_state = setup.stanzas, setup.stanza_state
    assert stanzas is not None and stanza_state is not None
    ratio = np.full(setup.n_groups, np.nan)
    base = stanzas.base_stanza_pred
    for i in setup.stanza_idx:
        if base[i] > 0:
            ratio[i] = stanza_state.stanza_pred[i] / base[i]
    return ratio


def _month_forcing(
    scenario: RsimScenario, setup: RunSetup, month: int, ftime: np.ndarray
) -> dict:
    """The derivative's forcing dict for month ``month`` (1-based).

    ``ftime`` is put in as ``"Ftime"`` itself, not copied: the run updates
    it in place. ``StanzaPredRatio`` is read from the stanza state as it is
    now. The caller applies forced biomass and adds forced F.
    """
    params = scenario.params
    forcing = scenario.forcing
    fishing_obj = scenario.fishing
    # Build forcing dict for this timestep.
    # ForcedPrey scales a prey's availability to its predators (EwE's
    # vulnerability forcing). Production forcing is separate: a
    # producer's ForcedSearch scales its production (its search rate on
    # the primary-production link, Rpath's force_bysearch; EwE's
    # production-rate forcing) and reaches the derivative as PP_forcing.
    _forced_prey = (
        forcing.ForcedPrey[month - 1]
        if hasattr(forcing, "ForcedPrey")
        and forcing.ForcedPrey is not None
        and month - 1 < len(forcing.ForcedPrey)
        else np.ones(params.NUM_GROUPS + 1)
    )
    _forced_search = (
        forcing.ForcedSearch[month - 1]
        if hasattr(forcing, "ForcedSearch")
        and forcing.ForcedSearch is not None
        and month - 1 < len(forcing.ForcedSearch)
        else np.ones(params.NUM_GROUPS + 1)
    )
    forcing_dict = {
        "Ftime": ftime,
        "ForcedBio": np.where(
            forcing.ForcedBio[month - 1] > 0, forcing.ForcedBio[month - 1], 0
        ),
        "ForcedMigrate": forcing.ForcedMigrate[month - 1],
        "ForcedRecs": forcing.ForcedRecs[month - 1],
        "ForcedActresp": forcing.ForcedActresp[month - 1],
        "ForcedPrey": _forced_prey,
        "PP_forcing": _forced_search,
        "ForcedSearch": _forced_search,
        "ForcedMort": (
            forcing.ForcedMort[month - 1]
            if getattr(forcing, "ForcedMort", None) is not None
            and month - 1 < len(forcing.ForcedMort)
            else np.ones(params.NUM_GROUPS + 1)
        ),
        "ForcedEffort": (
            fishing_obj.ForcedEffort[month - 1]
            if month - 1 < len(fishing_obj.ForcedEffort)
            else np.ones(params.NUM_GEARS + 1)
        ),
    }
    # EwE6 nutrient forcing: the month's multiplier of the total nutrient
    _nut_forcing = getattr(forcing, "NutForcing", None)
    if _nut_forcing is not None and month - 1 < len(_nut_forcing):
        forcing_dict["NutForcing"] = float(_nut_forcing[month - 1])
    # EwE link-level search-rate / vulnerability forcing for the month
    for _link_key in ("ForcedSearchLink", "ForcedVulLink", "ForcedImmig"):
        _link_arr = getattr(forcing, _link_key, None)
        if _link_arr is not None and month - 1 < len(_link_arr):
            forcing_dict[_link_key] = _link_arr[month - 1]
    if setup.stanza_state is not None:
        forcing_dict["StanzaPredRatio"] = _stanza_pred_ratio(setup)
    return forcing_dict


def _forcing_interpolant(
    scenario: RsimScenario, setup: RunSetup, kind: str
) -> Optional[ForcingInterpolant]:
    """The run's ``ForcingInterpolant`` (``kind`` ``"linear"`` or
    ``"smooth"``) of the interpolated keys that vary in time, or None.

    The monthly values are ``_month_forcing``'s for months ``1..n_months``
    of the run (none past it), so a forcing array shorter than the run is
    filled by its defaults; a key absent from some months' dicts
    (NutForcing, the link forcing) takes its neutral value 1 there. Keys
    constant in time are left out: their interpolant is exactly the held
    value. A key that varies in time and is not signed (every key but
    ForcedMigrate) must be >= 0, which the interpolant's limiter needs to
    keep it >= 0; a negative value raises ``ValueError`` naming the key.
    """
    months = [
        _month_forcing(scenario, setup, month, setup.ftime)
        for month in range(1, setup.n_months + 1)
    ]
    monthly = {}
    for key in INTERPOLATED_KEYS:
        present = [m[key] for m in months if key in m]
        if not present:
            continue
        shape = np.shape(present[0])
        series = np.stack(
            [
                np.asarray(m[key], dtype=float) if key in m else np.ones(shape)
                for m in months
            ]
        )
        if np.all(series == series[0]):
            continue
        if key not in SIGNED_KEYS and np.any(series < 0.0):
            month, *_ = np.unravel_index(np.argmin(series), series.shape)
            raise ValueError(
                f"forcing_interpolation={kind!r}: {key} is negative in month "
                f"{int(month) + 1} ({float(series.min())!r}); only "
                f"{', '.join(sorted(SIGNED_KEYS))} may be negative"
            )
        monthly[key] = series
    if not monthly:
        return None
    return ForcingInterpolant(monthly, kind=kind)


def _group_state_rows(params, groups) -> list:
    """State rows (1-based, as ``spname``) of groups named or given by row."""
    names = [str(n).strip() for n in params.spname]
    n_bio = int(params.NUM_LIVING) + int(params.NUM_DEAD)
    rows = []
    for group in groups:
        if isinstance(group, str):
            if group.strip() not in names[1:]:
                raise KeyError(f"no group named {group!r} in the scenario")
            row = names.index(group.strip(), 1)
        else:
            row = int(group) + 1
            if not 1 <= row <= n_bio:
                raise KeyError(
                    f"group row {int(group)} is outside 0..{n_bio - 1} "
                    "(0 is the first group)"
                )
        rows.append(row)
    return rows


def integrate_groups(scenario: "RsimScenario", groups, substeps=None) -> "RsimScenario":
    """A copy of a scenario in which the named fast groups are integrated.

    Under the EwE rule a group whose turnover is fast (plankton, often
    detritus) is not integrated: every step sets its biomass to its local
    equilibrium (``NoIntegrate``). Such a group cannot be moved between the
    patches of a spatial run, by diffusion or by water
    (``pypath.spatial.WaterTransport``). This clears the flag of the groups
    named, which are then integrated like the others; the rest of the EwE
    rule stays, and the other fast groups stay fast.

    An integrated group needs sub-steps in proportion to its turnover, and
    the number cannot be read off its P/B alone: use ``substep_check``. In a
    25-group lagoon model zooplankton needed 1 sub-step a month, zooplankton
    with phytoplankton 4, and detritus, turning over 3,400 times a year,
    128; a pool that fast is better left as it is. With enough sub-steps the
    run differs from the default by what separates an equilibrium from its
    integration (1e-4 to 1e-3 of the biomass in the models tried).

    Every sub-step also brings the groups left fast halfway to their
    equilibrium, so with more sub-steps they follow it more closely.

    Parameters
    ----------
    scenario : RsimScenario
        From ``rsim_scenario`` or ``ecosim_scenario_from_ewemdb``. It is
        not changed.
    groups : sequence of str or int
        The groups to integrate: names, or rows where 0 is the first group
        (the numbering of ``EcospaceParams`` arrays and of
        ``WaterTransport.groups``). A group that is integrated already is
        left as it is; so is every group under the Rpath rule.
    substeps : int, optional
        RK4 sub-steps per month for the copy (``RK4_STEPS``). Default:
        unchanged, which under the EwE rule is 1.

    Returns
    -------
    RsimScenario
        A deep copy with the flags, and the sub-steps if given, changed.
    """
    if substeps is not None and (
        isinstance(substeps, bool) or int(substeps) != substeps or substeps < 1
    ):
        raise ValueError(
            f"substeps must be a whole number of 1 or more, not {substeps!r}"
        )
    out = copy.deepcopy(scenario)
    rows = _group_state_rows(out.params, groups)
    if getattr(out.params, "RK4_FAST_EQUILIBRIUM", True):
        flags = np.array(out.params.NoIntegrate, copy=True)
        flags[rows] = 0
        out.params.NoIntegrate = flags
    # under the Rpath rule RK4 integrates every group: nothing to clear
    if substeps is not None:
        out.params.RK4_STEPS = int(substeps)
    return out


@dataclass
class SubstepCheck:
    """What ``substep_check`` found.

    ``max_difference`` is the largest relative difference of any group's
    biomass in any month between the run at ``substeps`` and the run at
    ``finer`` sub-steps (infinite if either is not finite), at ``group`` in
    ``month``. ``converged`` says whether it is within the tolerance asked.
    """

    substeps: int
    finer: int
    max_difference: float
    group: str
    month: int
    converged: bool


def substep_check(
    scenario: "RsimScenario",
    years: Optional[range] = None,
    *,
    factor: int = 2,
    tolerance: float = 1e-3,
    ecospace=None,
) -> SubstepCheck:
    """Does the run change when its RK4 sub-steps are multiplied?

    Runs the scenario as it is and with ``factor`` times its sub-steps
    (``RK4_STEPS``), and compares the biomass of every living and detritus
    group in every month. A run with too few sub-steps for an integrated
    group's turnover differs widely or fails; one with enough differs by
    little. The scenario is not changed. Check a scenario that moves
    (changed fishing, forcing): one at rest shows nothing.

    A run that fails counts as an infinite difference. ``rsim_run`` puts a
    floor of 1e-10 where a month's biomass is not finite, so a group that
    started above the floor and is found at it in either run is taken to
    have failed there (a group that truly collapses that far is reported
    the same way). The spatial run keeps non-finite values, which count
    too.

    With ``ecospace``, or for a scenario that carries one, both runs are
    spatial runs (``rsim_run_spatial``) and every patch is compared: the
    sub-steps a spatial run needs are checked on the spatial run.

    Parameters
    ----------
    scenario : RsimScenario
        The scenario to check, e.g. from ``integrate_groups``.
    years : range, optional
        As for ``rsim_run``.
    factor : int
        The finer run has ``factor`` times the sub-steps (default 2).
    tolerance : float
        ``converged`` is True when the largest relative difference is at
        most this (default 1e-3).
    ecospace : EcospaceParams, optional
        Check the spatial run on these spatial parameters. Default: the
        scenario's own ``ecospace``, if it has one; otherwise plain Ecosim.
    """
    if isinstance(factor, bool) or int(factor) != factor or factor < 2:
        raise ValueError(f"factor must be a whole number of 2 or more, not {factor!r}")
    coarse = int(getattr(scenario.params, "RK4_STEPS", 4) or 1)
    finer = copy.deepcopy(scenario)
    finer.params.RK4_STEPS = coarse * int(factor)
    names = [str(n).strip() for n in scenario.params.spname]
    n_bio = int(scenario.params.NUM_LIVING) + int(scenario.params.NUM_DEAD)
    if ecospace is None:
        ecospace = getattr(scenario, "ecospace", None)

    def biomass(which):
        """[months, groups] or, for a spatial run, [months, groups, patches]."""
        if ecospace is None:
            return np.asarray(rsim_run(which, years=years).out_Biomass)
        from pypath.spatial.integration import rsim_run_spatial

        out = rsim_run_spatial(which, ecospace=copy.deepcopy(ecospace), years=years)
        return np.asarray(out.out_Biomass_spatial)

    with np.errstate(all="ignore"):
        a = biomass(copy.deepcopy(scenario))[:, 1 : n_bio + 1]
        b = biomass(finer)[:, 1 : n_bio + 1]
    # a failed month: not finite, or at the floor rsim_run puts in its place
    floor = EPSILON * (1.0 + 1e-9)
    started = (a[0] > 10.0 * EPSILON)[np.newaxis]
    failed = ~(np.isfinite(a) & np.isfinite(b)) | (
        started & ((a <= floor) | (b <= floor))
    )
    with np.errstate(all="ignore"):
        diff = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
    diff = np.where(failed, np.inf, diff)
    where = np.unravel_index(int(np.argmax(diff)), diff.shape)
    month, col = int(where[0]), int(where[1])
    worst = float(diff[where])
    return SubstepCheck(
        substeps=coarse,
        finer=coarse * int(factor),
        max_difference=worst,
        group=names[col + 1],
        month=int(month),
        converged=bool(worst <= tolerance),
    )


def _ftime_rates_from_first_stage(method: str, params_dict: dict) -> bool:
    """Whether the start-of-month rates of the feeding-time update can be
    read from the step's first RK4 stage, with no derivative of their own.

    Under RK4 the step's first stage is a Derivt of the start-of-month state
    and of the handling time a separate call would leave as it found it, so
    its rates are the same numbers: one derivative call in five saved.

    IBM groups step once a month outside the derivative (rsim_run's
    monthly coupling), so a derivative call less leaves them as they are.
    Adams-Bashforth has no such stage and keeps the call.
    """
    return method.upper() == "RK4"


def rsim_run(
    scenario: RsimScenario,
    method: str = "RK4",
    years: Optional[range] = None,
    *,
    mediation=None,
    ecotracer=None,
    fleet_dynamics=None,
    solver_options: Optional[dict] = None,
    on_month: Optional[Callable[[int, int], Optional[bool]]] = None,
) -> RsimOutput:
    """Run Ecosim simulation.

    Parameters
    ----------
    scenario : RsimScenario
        Simulation scenario
    method : str
        Integration method, case-insensitive:

        - ``'RK4'`` (Runge-Kutta 4) and ``'AB'`` (Adams-Bashforth) step
          EwE's and Rpath's monthly scheme (the parity paths). ``'AB'``
          is Rpath's ``Adams_run``: the 2-step formula from the second
          month on, an Euler step in the first, and the fast groups
          half-way to their equilibrium in every month. Under the EwE rule
          set, which has no Adams-Bashforth to follow, the first month is
          one RK4 step instead;
        - ``'lsoda'`` (the choice for stiff models), ``'dop853'``,
          ``'radau'`` and ``'bdf'`` (``CONTINUOUS_METHODS``) solve the
          continuous Ecosim equations month by month with SciPy's
          ``solve_ivp``, with the defect corrections of the continuous
          pathway (R2, R4, R5, detritus fate applied once, Hden solved
          exactly from a recalibrated Hden0). They differ from EwE by
          design; ``RsimOutput.solver_info`` lists the corrections applied
          and the EwE numerics switches ignored.

        Anything else raises ``ValueError``.
    years : range, optional
        Years to run (default: all years in scenario). It must start at the
        scenario's first year (``scenario.start_year``) and runs the first
        ``len(years)`` years: ``range(scenario.start_year,
        scenario.start_year + n)``. A range starting at any other year raises
        ``ValueError``, since the run always reads forcing and effort from
        the scenario's first month on.
    fleet_dynamics : FleetEconParams, optional
        Fleet economics (``pypath.core.fleet_dynamics``,
        ``create_fleet_econ_params``): each fleet's capacity follows its
        profit month by month, from the first month's effort, and sets the
        effort the next month fishes at. The run keeps that effort in its
        own copy of the scenario's ``ForcedEffort``, so the scenario's
        matrix comes out of the run as it went in; the effort is in
        ``RsimOutput.fleet_dynamics.out_Effort`` (row 0 the first month's,
        row m the one set at the end of month m).
    solver_options : dict, optional
        Options of the continuous methods (unused by RK4 and AB):
        ``rtol`` (> 0, default 1e-6), ``atol`` (a scalar > 0 or one value
        > 0 per group 1..NUM_LIVING + NUM_DEAD; default
        ``1e-8 * (rtol / 1e-6) * max(B0_i, 1e-6 * max(B0))``),
        ``corrections`` (bool, default True; False leaves out R2, R4, R5 and DF once, while handling time is
        still solved exactly from the recalibrated Hden0), ``on_failure``
        (``"raise"``, the default, or ``"warn"``), ``hden_tol`` (the
        relative residual to which handling time is solved, in (0, 1e-8],
        default 1e-12) and ``jacobian`` (``"reuse"``, the default: LSODA,
        BDF and Radau get finite-difference Jacobians that are reused across
        the monthly restarts, ``ecosim_continuous.JacobianReuse``;
        ``"solver"``: the solver forms its own; DOP853 uses none either
        way). ``positivity`` is a numerical option too (opt-in; the same
        equations, so the same solution to the tolerance): ``"clip"``, the
        default, clips biomass at 0 in the right-hand side; ``"log"``
        integrates ``ln B`` (never negative, a group at the 1e-20 floor can
        only grow; the monthly means stay of B). ``forcing_interpolation`` is a model option, not a numerical
        one (opt-in; it changes the equations and so the results):
        ``"constant"``, the default, holds each month's forcing;
        ``"linear"`` lets ForcedPrey, ForcedMort, ForcedSearch (with the
        production forcing), ForcedMigrate, ForcedActresp, NutForcing and
        the link forcing vary inside the month as a continuous tent through
        mid-month, and ``"smooth"`` as one quadratic per month, both keeping
        every monthly mean and non-negative forcing >= 0
        (``ecosim_continuous.ForcingInterpolant``). Effort, forced F and
        catch, forced biomass, ForcedRecs, fleet dynamics and quotas stay
        monthly-held either way. ``fast_groups`` is a model option too
        (opt-in): ``"states"``, the default, integrates every group;
        ``"quasi-steady"`` takes the ``NoIntegrate`` groups whose base loss
        rate (``LossPropToB / B`` at the unforced base) exceeds ``qs_rate``
        (a number > 0 per year, default 365) out of the state and solves
        their ``dB/dt = 0`` at every evaluation
        (``ecosim_continuous.QuasiSteady``); groups forced in any month and
        stanza groups stay states, and when none qualifies a WARNING says
        so and every group is a state. ``solver_info`` lists ``qs_groups``,
        their ``qs_base_rate``, ``qs_excluded`` and ``qs_separation`` (the
        slowest selected base loss rate over the largest ``|Re lambda|`` of
        the reduced Jacobian at the start of month 1; a WARNING below 10),
        and each month's ``qs_inner_max`` and ``qs_fallbacks``; ``qs_tol``
        is the solve's tolerance, ``|dB_f/dt| <= qs_tol x TotGain_f``,
        ``min(1e-10, max(1e-2 x rtol, 1e-13))``. Only attracting roots are
        accepted (a producer also has an unstable one near B = 1e-10). A selected group's
        ``out_Biomass`` is its solved value (row 0 keeps the start value)
        and the monthly budget residuals are None. A failed month raises
        ``RuntimeError`` naming the month; with ``"warn"`` it is logged, with
        the month, and the run continues from the last state reached. Even
        with ``"warn"``, a handling-time or quasi-steady solve that fails
        inside the right-hand side, and a non-finite derivative or non-finite
        rates at a month's start state, raise. Other keys and invalid values raise
        ``ValueError``. On the continuous path ``out_Catch`` is the month's F
        times the month-mean biomass / 12 (the integral of F x B) and
        ``out_Catch_month_end`` is EwE's F x month-end biomass / 12;
        ``out_Hden[m]`` is solved at the integrated month-end state, before
        the stanza update.
    on_month : callable, optional
        Called as ``on_month(month, n_months)`` once per simulated month, on
        every method, at the very end of that month's iteration, after every
        output for the month is stored (the year's annual Qlink included).
        ``month`` is the number of months completed so far, from 1;
        ``n_months`` is the run's total. Returning True stops the run with
        ``RunCancelled``; only the bool True stops the run, and any other
        value (None or False) continues it. An exception the callback raises
        propagates unchanged. A month already in progress is never
        interrupted. Without it (None, the default) the run is unchanged.

    Returns
    -------
    RsimOutput
        Simulation results

    Raises
    ------
    RunCancelled
        When ``on_month`` returns True.
    """
    from pypath.core.ecosim_deriv import integrate_ab, integrate_rk4

    _continuous = not isinstance(method, str) or method.upper() not in ("RK4", "AB")
    if _continuous:
        from pypath.core.ecosim_continuous import continuous_options

        _cont_opts = continuous_options(
            method,
            solver_options,
            int(scenario.params.NUM_LIVING) + int(scenario.params.NUM_DEAD),
        )
        _cont_method = _cont_opts["method"]
        _on_failure = _cont_opts["on_failure"]
        # params_dict["ibm_groups"] is taken from params.ibm_groups below
        if getattr(scenario.params, "ibm_groups", None):
            raise ValueError(
                "IBM groups are not supported by the continuous methods; use "
                "method='RK4' or 'AB'"
            )

    scenario, _run_notes = _without_stanza_forced_biomass(scenario)
    _run_notes = _run_notes + _notes_on_unapplied_options(scenario)
    if fleet_dynamics is not None:
        scenario = _with_own_effort(scenario)
    setup = _run_setup(scenario, years, mediation=mediation)
    params = scenario.params
    fishing_obj = scenario.fishing
    params_dict = setup.params_dict
    fishing_dict = setup.fishing_dict
    n_months = setup.n_months
    n_years = setup.n_years
    n_groups = setup.n_groups
    state = setup.state
    stanzas_obj = setup.stanzas
    stanza_state = setup.stanza_state
    stanza_idx = setup.stanza_idx

    # Initialize output arrays
    out_biomass = np.zeros((n_months + 1, n_groups))
    out_catch = np.zeros((n_months + 1, n_groups))
    out_gear_catch = np.zeros((n_months + 1, params.NumFishingLinks + 1))
    # F applied in each month (EwE6 FishTime); predicts catch as B x F
    out_fishmort = np.zeros((n_months + 1, n_groups))

    # Multi-stanza biomass by month, when the run has the age structure
    stanza_biomass = None
    if stanza_state is not None:
        stanza_biomass = np.zeros((n_months + 1, n_groups))
        stanza_biomass[0, stanza_idx] = state[stanza_idx]

    out_biomass[0] = state

    # History for Adams-Bashforth, and how its first month, which has none,
    # is taken: as Rpath's Adams_run under the Rpath rule set, as one RK4
    # step under the EwE rule set (see the Adams-Bashforth branch below)
    derivs_history = []
    _ab_rk4_first = bool(params_dict.get("RK4_FAST_EQUILIBRIUM", True))

    dt = 1.0 / 12.0  # Monthly timestep
    # Rpath integrates each month in RK4_STEPS sub-steps
    rk4_steps = int(getattr(params, "RK4_STEPS", 4) or 1)
    _catch_log_mean = bool(getattr(params, "CATCH_LOG_MEAN", False))
    crash_year = -1
    crashed_groups = set()  # Track which groups have crashed
    crash_floor = setup.crash_floor[1 : params.NUM_LIVING + 1]

    # Initialize annual Qlink accumulator if links exist
    annual_qlink = (
        np.zeros((n_years, len(params.PreyFrom))) if len(params.PreyFrom) > 0 else None
    )

    # Pre-compute the NoIntegrate mask once (NoIntegrate never changes during sim).
    # This avoids recomputing np.asarray(...) != 0 four times per month.
    no_integrate_mask = (
        np.asarray(params_dict.get("NoIntegrate", np.zeros(n_groups))) != 0
    )

    # Ftime is dynamically adjusted when FtimeAdj > 0, from the setup's copy
    # of the start state; updated each month based on consumption.
    _ftime_current = setup.ftime
    _ftime_adj = params.FtimeAdj
    _ftime_qbopt = params.FtimeQBOpt
    _has_ftime_adj = np.any(_ftime_adj > 0)
    # EwE6 RiskTime, with the setup's base predation risk (None when off)
    _risk_time = getattr(params, "RiskTime", None)
    _risk0 = setup.risk0
    _has_risk = _risk0 is not None
    _risk_mo = np.asarray(params.MzeroMort, dtype=float)

    # Build gear lookup from fleet_idx once before the monthly loop,
    # for non-canonical group ordering support.
    _run_gear_lookup = {}
    if hasattr(params, "fleet_idx") and params.fleet_idx is not None:
        for _pos, _grp0 in enumerate(params.fleet_idx):
            _run_gear_lookup[int(_grp0)] = _pos + 1

    # Ecotracer initialization
    _ecotracer_conc = None
    _ecotracer_out = None
    if ecotracer is not None:
        from pypath.core.ecotracer import ecotracer_step as _ecotracer_step_fn

        n_eco_groups = params.NUM_GROUPS
        _ecotracer_conc = ecotracer.czero[:n_eco_groups].copy()
        _ecotracer_out = np.zeros((n_months + 1, n_eco_groups))
        _ecotracer_out[0] = _ecotracer_conc.copy()

    # Fleet dynamics initialization
    _fleet_capacity = None
    _fleet_out_effort = None
    _fleet_out_revenue = None
    _fleet_out_cost = None
    _fleet_out_profit = None
    _fleet_cumul_catch = None
    _original_fish_q = None
    if fleet_dynamics is not None:
        from pypath.core.fleet_dynamics import apply_quota_caps as _fleet_quota_fn
        from pypath.core.fleet_dynamics import fleet_dynamics_step as _fleet_step_fn

        _n_fd_fleets = params.NUM_GEARS
        _fleet_capacity = fishing_obj.ForcedEffort[0, 1 : _n_fd_fleets + 1].copy()
        _fleet_out_effort = np.zeros((n_months + 1, _n_fd_fleets))
        _fleet_out_revenue = np.zeros((n_months + 1, _n_fd_fleets))
        _fleet_out_cost = np.zeros((n_months + 1, _n_fd_fleets))
        _fleet_out_profit = np.zeros((n_months + 1, _n_fd_fleets))
        _fleet_out_effort[0] = _fleet_capacity.copy()
        _fleet_cumul_catch = np.zeros((_n_fd_fleets, params.NUM_GROUPS))
        _original_fish_q = params.FishQ.copy()

    # Row 0: the base F (EwE6 starts FishTime at Fish1 = catch / B)
    out_fishmort[0] = fishing_mortality(params_dict, {}, fishing_dict)[0]

    # EwE6 handling time (D5; values set in _run_setup): out_hden[0] is the
    # run's start value, which one Derivt at the start biomass advances
    # before month 1 (SetTimeSteps).
    out_hden = None
    _hden_start_pending = False
    # EwE6 DetritusOut, set by the first derivative after FirstTime is armed
    _det_out_pending = params_dict["DetPassedProp"] is not None
    if setup.handling is not None:
        out_hden = np.zeros((n_months + 1, n_groups))
        out_hden[0] = setup.handling[1]  # hden_start
        _hden_start_pending = True

    # Continuous path: one pure right-hand side for the run. It holds its own
    # copy of params_dict with the corrections, the recalibrated Hden0 and
    # DetritusOut fixed at the base state, so EwE's start-of-run Hden step
    # and the DetritusOut reset do not apply.
    rhs = None
    solver_info = None
    out_catch_month_end = None
    if _continuous:
        from pypath.core.ecosim_continuous import (
            KERNEL_CHECK_TOL,
            QS_TOL,
            ContinuousRHS,
            JacobianReuse,
            QuasiSteady,
            default_atol,
            feeding_time,
            integrate_month,
            month_budget,
            quasi_steady_groups,
        )

        _n_bio_c = params.NUM_LIVING + params.NUM_DEAD
        # feeding time is integrated as a state (None without FtimeAdj)
        _feeding = feeding_time(params, _risk0) if _has_ftime_adj else None
        _ft_groups = None if _feeding is None else _feeding.groups
        rhs = ContinuousRHS(
            params_dict,
            fishing_dict,
            _n_bio_c,
            params.B_BaseRef,
            switches={
                k: getattr(params, k, None)
                for k in (
                    "RK4_FAST_EQUILIBRIUM",
                    "STANZA_STAGE_RATES",
                    "FTIME_START_OF_MONTH",
                    "RK4_STEPS",
                )
            },
            corrections=_cont_opts["corrections"],
            hden_tol=_cont_opts["hden_tol"],
            feeding=_feeding,
        )
        _hden_start_pending = False
        _det_out_pending = False
        _rtol = _cont_opts["rtol"]
        _atol = _cont_opts["atol"]
        if _atol is None:
            _atol = default_atol(
                np.asarray(params.B_BaseRef, dtype=float)[1 : _n_bio_c + 1], _rtol
            )
        _atol = np.asarray(_atol, dtype=float)
        _atol_run = _atol
        if _ft_groups is not None:
            # a feeding time is about 1: rtol governs and atol is a floor
            _atol_run = np.concatenate(
                [
                    np.broadcast_to(_atol, (_n_bio_c,)),
                    np.full(len(_ft_groups), 1e-2 * _rtol),
                ]
            )
        # FD Jacobians reused across the months (the run's; not the RHS's).
        # Their difference step's floor is atol / rtol, the biomass states'
        # capped at the default atol's ratio, 0.01 x max(B0, 1e-6 x max B0),
        # so a large user atol does not make the step large (the default
        # atol gives its own ratio exactly)
        _jac_reuse = (
            JacobianReuse(_cont_method, _atol_run, _rtol)
            if _cont_opts["jacobian"] == "reuse"
            else None
        )
        _n_state_c = _n_bio_c + (0 if _ft_groups is None else len(_ft_groups))
        _fd_floor = np.broadcast_to(_atol_run, (_n_state_c,)) / _rtol
        _fd_floor[:_n_bio_c] = np.minimum(
            _fd_floor[:_n_bio_c],
            default_atol(
                np.asarray(params.B_BaseRef, dtype=float)[1 : _n_bio_c + 1], _rtol
            )
            / _rtol,
        )
        # a model option: forcing varying inside each month (None when no
        # interpolated key varies in time, or under "constant")
        _interp_kind = _cont_opts["forcing_interpolation"]
        _interp = (
            None
            if _interp_kind == "constant"
            else _forcing_interpolant(scenario, setup, _interp_kind)
        )
        if _interp_kind != "constant":
            logger.info(
                "continuous path: forcing_interpolation=%r (a model option: "
                "forcing varies inside each month, monthly means kept); "
                "interpolated keys %s",
                _interp_kind,
                [] if _interp is None else list(_interp.keys),
            )
        # a model option: fast groups solved quasi-steady (QuasiSteady): the
        # NoIntegrate groups whose base loss rate exceeds qs_rate, less those
        # forced in any month of the run and the stanza groups
        _qs = None
        _qs_groups: list = []
        _qs_excluded: dict = {"forced": [], "stanza": []}
        _qs_rates: list = []
        # the solve's tolerance, two orders under a user rtol below 1e-8
        # (floored at about the residual's roundoff)
        _qs_tol = min(QS_TOL, max(1e-2 * _rtol, 1e-13))
        if _cont_opts["fast_groups"] == "quasi-steady":
            _qs_rate = _cont_opts["qs_rate"]
            _base_rate = rhs.base_loss_rate()
            _fb = np.asarray(scenario.forcing.ForcedBio, dtype=float)[:n_months]
            _forced_any = np.zeros(_n_bio_c, dtype=bool)
            _n_fb = min(_fb.shape[1] - 1, _n_bio_c)
            _forced_any[:_n_fb] = np.any(_fb[:, 1 : _n_fb + 1] > 0, axis=0)
            _qs_groups, _qs_excluded = quasi_steady_groups(
                _base_rate,
                params.NoIntegrate,
                _qs_rate,
                forced=_forced_any,
                stanza=stanza_idx,
            )
            _qs_rates = [float(_base_rate[g - 1]) for g in _qs_groups]
            if _qs_excluded["forced"] or _qs_excluded["stanza"]:
                logger.info(
                    "continuous path: quasi-steady candidates excluded (kept "
                    "as states for the whole run): forced in some month %s, "
                    "stanza groups %s",
                    _qs_excluded["forced"],
                    _qs_excluded["stanza"],
                )
            if _qs_groups:
                _qs = QuasiSteady(
                    _qs_groups,
                    rhs,
                    step_floor=_atol_run / _rtol,
                    tol=_qs_tol,
                    names=[params.spname[g] for g in _qs_groups],
                )
                logger.info(
                    "continuous path: fast_groups='quasi-steady' (a model "
                    "option: their dB/dt = 0 is solved at every evaluation); "
                    "groups %s, base loss rates %s /yr > qs_rate %g",
                    [f"{g} {params.spname[g]}" for g in _qs_groups],
                    [round(r, 1) for r in _qs_rates],
                    _qs_rate,
                )
            else:
                _flagged = [
                    i
                    for i in range(1, _n_bio_c + 1)
                    if np.asarray(params.NoIntegrate)[i] != 0
                ]
                logger.warning(
                    "fast_groups='quasi-steady': no group qualifies (NoIntegrate "
                    "groups' base loss rates %s /yr, qs_rate %g; excluded %s); "
                    "every group is a state",
                    {g: round(float(_base_rate[g - 1]), 1) for g in _flagged},
                    _qs_rate,
                    _qs_excluded,
                )
        solver_info = {
            "method": _cont_method,
            "rtol": _rtol,
            "atol": _atol.tolist() if _atol.ndim else float(_atol),
            # the feeding-time states' atol (the tail of the solver's vector)
            "atol_ftime": (
                _atol_run[_n_bio_c:].tolist() if _ft_groups is not None else []
            ),
            "hden_tol": _cont_opts["hden_tol"],
            "jacobian": _cont_opts["jacobian"],
            # the opt-in options: forcing_interpolation and fast_groups change
            # the model, positivity is numerics (the same equations)
            "forcing_interpolation": _interp_kind,
            "positivity": _cont_opts["positivity"],
            "fast_groups": _cont_opts["fast_groups"],
            "qs_rate": _cont_opts["qs_rate"],
            # the quasi-steady groups, their base loss rates (per year), the
            # qualifying groups kept as states, and the separation (set in
            # month 1; None without quasi-steady groups)
            "qs_groups": list(_qs_groups),
            "qs_base_rate": list(_qs_rates),
            "qs_excluded": _qs_excluded,
            "qs_separation": None,
            # the quasi-steady solve's tolerance (|dB_f/dt| / TotGain_f)
            "qs_tol": _qs_tol,
            "corrections": list(rhs.corrections),
            "ignored_switches": list(rhs.ignored_switches),
            "ftime_groups": [] if _ft_groups is None else _ft_groups.tolist(),
            "months": [],
        }
        out_catch_month_end = np.zeros((n_months + 1, n_groups))

    # IBM groups step once a month (step_ibm_groups_month), with the month,
    # the scenario's ibm_forcing (monthly series, e.g. temperature) and
    # their migration; the derivative holds them through the month.
    _ibm_run = params_dict.get("ibm_groups") or {}
    _ibm_forcing = getattr(params, "ibm_forcing", None) or {}
    if _ibm_run:
        params_dict["_dt"] = dt
    # The compiled RK4 step (pypath.core.ecosim_fast) when numba is installed
    # and the run uses only options it covers; else integrate_rk4
    _fast_rk4 = None
    if not _continuous and method.upper() == "RK4":
        from pypath.core import ecosim_fast as _ecosim_fast

        if (
            _ecosim_fast.ENABLED
            and _ecosim_fast.python_hooks_intact(sys.modules[__name__])
            and _ecosim_fast.unsupported_reason(
                params_dict, fishing_dict, scenario.forcing
            )
            is None
        ):
            _fast_rk4 = _ecosim_fast.FastRK4(params_dict, fishing_dict)
    # The compiled derivative for Adams-Bashforth, under the same gates
    _fast_ab = None
    if not _continuous and method.upper() == "AB":
        from pypath.core import ecosim_fast as _ecosim_fast

        if (
            _ecosim_fast.ENABLED
            and _ecosim_fast.AB_ENABLED
            and _ecosim_fast.python_hooks_intact(sys.modules[__name__])
            and _ecosim_fast.unsupported_reason(
                params_dict, fishing_dict, scenario.forcing
            )
            is None
        ):
            _fast_ab = _ecosim_fast.FastRK4(params_dict, fishing_dict)
    # ... and the whole monthly loop compiled (ecosim_fast.CompiledRun) when
    # the run has no fleet dynamics, Ecotracer, mediation or IBM groups
    _compiled = None
    _fast_loop = _fast_rk4 if _fast_rk4 is not None else _fast_ab
    if (
        _fast_loop is not None
        and ecotracer is None
        and fleet_dynamics is None
        and mediation is None
        and not _ibm_run  # the IBM steps in Python each month
    ):
        _compiled = _ecosim_fast.CompiledRun.build(
            scenario,
            setup,
            _fast_loop,
            rk4_steps,
            dt,
            (
                out_biomass,
                out_catch,
                out_gear_catch,
                out_fishmort,
                stanza_biomass,
                out_hden,
                annual_qlink,
            ),
            **({"method": "AB"} if _fast_ab is not None else {}),
        )
    if _compiled is not None:
        if on_month is None:
            state = _compiled.run(state, 1, n_months)
        else:
            for _m in range(1, n_months + 1):
                state = _compiled.run(state, _m, _m)
                if on_month(_m, n_months) is True:
                    raise RunCancelled(f"run cancelled after month {_m} of {n_months}")
        crash_year, crashed_groups = _compiled.crash_info()

    # Main simulation loop (none left to run after the compiled loop)
    for month in range(1, (0 if _compiled is not None else n_months) + 1):
        # Debug: indicate loop iteration for first few months
        if month <= 6:
            logger.debug("entering month loop month=%s", month)
        t = month * dt
        year_idx = (month - 1) // 12
        month_in_year = (month - 1) % 12

        # Build forcing dict for this timestep (Ftime is _ftime_current itself)
        forcing_dict = _month_forcing(scenario, setup, month, _ftime_current)
        # Forced biomass replaces the group's state (EwE6 setForcedBiomass,
        # applied before and after the step); the derivative sees it too.
        _forced_now = forcing_dict["ForcedBio"]
        _forced_mask = np.asarray(_forced_now) > 0
        if np.any(_forced_mask):
            state[_forced_mask] = np.asarray(_forced_now)[_forced_mask]
        # Forced fishing mortality / catches for the month (Rpath ForcedFRate
        # and ForcedCatch, EwE forced F and catch), as a rate fixed at the
        # start of the month as EwE6 setFishTime does.
        _ff_rate, _ff_replace = _forced_fishing_rate(
            fishing_obj, year_idx, state, params.NUM_GROUPS
        )
        if _ff_rate is not None:
            forcing_dict["ForcedF"] = _ff_rate
            forcing_dict["ForcedFReplace"] = _ff_replace
        month_start_state = state.copy()
        _ibm_results = None
        if _ibm_run:
            from pypath.ibm.integration import step_ibm_groups_month

            forcing_dict["month"] = month_in_year + 1
            for _key, _series in _ibm_forcing.items():
                _series = np.asarray(_series, dtype=float)
                forcing_dict[_key] = float(_series[min(month, len(_series)) - 1])
            params_dict["_ibm_monthly"] = {i: None for i in _ibm_run}
            _ibm_fast = _fast_rk4 if _fast_rk4 is not None else _fast_ab
            if _ibm_fast is not None:
                # the compiled derivative's consumption, as deriv_vector's
                _ibm_qq = _ibm_fast.consumption(month_start_state, forcing_dict, dt)
            else:
                _ibm_rates: dict = {}
                with _frozen_hden(params_dict):
                    deriv_vector(
                        month_start_state.copy(),
                        params_dict,
                        forcing_dict,
                        fishing_dict,
                        rates=_ibm_rates,
                    )
                _ibm_qq = _ibm_rates["QQ"]
            _ibm_immig = params_dict.get("Immigration")
            if _ibm_immig is not None and forcing_dict.get("ForcedImmig") is not None:
                _ibm_immig = np.asarray(_ibm_immig, dtype=float) * np.asarray(
                    forcing_dict["ForcedImmig"], dtype=float
                )
            _ibm_results = step_ibm_groups_month(
                _ibm_run,
                _ibm_qq,
                month_start_state,
                forcing_dict,
                dt,
                immigration=_ibm_immig,
                emigration_rate=params_dict.get("Emig"),
            )
            params_dict["_ibm_monthly"] = _ibm_results
        # Rpath 1.2.0's catch (CATCH_LOG_MEAN): the RK4 step adds each
        # sub-step's log-mean biomass times its length here
        _catch_bio = np.zeros(len(state)) if _catch_log_mean else None
        # passed only when used, so a stand-in integrator without it works
        _catch_kw = {} if _catch_bio is None else {"catch_bio": _catch_bio}
        if _hden_start_pending:
            # EwE6 SetTimeSteps: one Derivt at the start biomass advances Hden
            deriv_vector(
                month_start_state.copy(), params_dict, forcing_dict, fishing_dict
            )
            _hden_start_pending = False
        if _det_out_pending:
            # EwE6 arms FirstTime again after SetTimeSteps (vb 860), so the
            # month's first Derivt fixes each pool's DetritusOut (vb 3202)
            params_dict["_det_out"][:] = np.nan
            _det_out_pending = False
        if _fleet_capacity is not None and month > 1 and (month - 1) % 12 == 0:
            # A new quota year: the TAC-closed links reopen before this month
            # runs (the derivative reads fishing_dict), and its catch starts
            # the year's cumulative catch
            _fleet_cumul_catch[:] = 0.0
            fishing_dict["FishQ"] = _original_fish_q.copy()
        # The month's F, as the derivative applies it (EwE6 setFishTime)
        _fleet_med_now = None
        if params_dict.get("_mediation") is not None:
            _fleet_med_now = params_dict["_mediation"].compute_fleet_multipliers(
                month_start_state,
                params_dict.get("Bbase", month_start_state),
                params_dict.get("NUM_GEARS", 0),
            )
        _month_f, _month_link_f = fishing_mortality(
            params_dict, forcing_dict, fishing_dict, fleet_med=_fleet_med_now
        )
        out_fishmort[month] = _month_f
        # EwE6's feeding-time update uses the consumption of this state as
        # Derivt computes it (rk4 accumulates EatenByAvg after its first
        # Derivt), so prey Ftime and mediation are included: take the
        # derivative's FoodGain now.
        _fg_ftime = None
        _fg_start = (
            _has_ftime_adj
            and getattr(params, "FTIME_START_OF_MONTH", False)
            and not _continuous
        )
        _fg_from_stage = _fg_start and _ftime_rates_from_first_stage(
            method, params_dict
        )
        if _fg_start:
            if not _fg_from_stage:
                _fg_rates: dict = {}
                with _frozen_hden(params_dict):
                    deriv_vector(
                        month_start_state.copy(),
                        params_dict,
                        forcing_dict,
                        fishing_dict,
                        rates=_fg_rates,
                    )
                _fg_ftime = np.asarray(_fg_rates["FoodGain"], dtype=float)
            # EwE's ratio is per predator index (CBlast = EatenByAvg /
            # PredAvg, Cbase = StartEatenBy / pred; vb 1762, 3310). That is
            # the biomass for a simple group, and sum(N * WWa) for a stanza
            # group: in biomass units B0 * StanzaPredRatio, taken now, at the
            # start of the month.
            _ftime_index = np.array(month_start_state, dtype=float, copy=True)
            _stanza_ratio_now = forcing_dict.get("StanzaPredRatio")
            if _stanza_ratio_now is not None:
                _sr = np.asarray(_stanza_ratio_now, dtype=float)
                _has_sr = np.isfinite(_sr)
                _ftime_index[_has_sr] = (
                    np.asarray(params.B_BaseRef, dtype=float)[_has_sr] * _sr[_has_sr]
                )

        # EwE6's stanza update reads the step's first and last RK4 stages.
        _stanza_stages = (
            {}
            if stanza_state is not None
            and method.upper() == "RK4"
            and getattr(params, "STANZA_STAGE_RATES", False)
            else None
        )
        # Integration step
        if method.upper() == "RK4":
            old_state = state.copy()
            _stages = _stanza_stages
            if _fg_from_stage and _stages is None:
                _stages = {}
            if _fast_rk4 is not None:
                state = _fast_rk4.step(
                    state,
                    forcing_dict,
                    _month_f,
                    _month_link_f,
                    dt,
                    n_steps=rk4_steps,
                    stage_rates=_stages,
                    **_catch_kw,
                )
            else:
                state = integrate_rk4(
                    state,
                    params_dict,
                    forcing_dict,
                    fishing_dict,
                    dt,
                    n_steps=rk4_steps,
                    stage_rates=_stages,
                    **_catch_kw,
                )
            if _fg_from_stage:
                _fg_rates = _stages["first"]
                _fg_ftime = np.asarray(_fg_rates["FoodGain"], dtype=float)
        elif method.upper() == "AB" and _fast_ab is not None:
            # integrate_ab and its bookkeeping below, on the compiled derivative
            _ab_packed = _fast_ab.month(forcing_dict, _month_f, _month_link_f, 1, dt)
            if month <= 1 and _ab_rk4_first:
                state = _fast_ab.step(state, forcing_dict, _month_f, _month_link_f, dt)
                new_deriv, _ = _fast_ab.deriv(state, _ab_packed)
                new_deriv = np.nan_to_num(new_deriv, nan=0.0, posinf=1e6, neginf=-1e6)
                new_deriv = np.clip(new_deriv, -1e6, 1e6)
                if np.any(no_integrate_mask):
                    new_deriv[no_integrate_mask] = 0.0
            else:
                state, new_deriv = _ab_step_compiled(
                    _fast_ab, _ab_packed, state, derivs_history, params_dict, dt
                )
                if np.any(no_integrate_mask):
                    from pypath.core.ecosim_deriv import compute_biomeq

                    _, _eq = _fast_ab.deriv(month_start_state, _ab_packed, frozen=True)
                    for i in np.where(no_integrate_mask)[0]:
                        if i == 0 or i > params.NUM_LIVING + params.NUM_DEAD:
                            continue
                        state[i] = compute_biomeq(
                            float(_eq[5, i]),
                            float(_eq[6, i]),
                            float(month_start_state[i]),
                        )
                    new_deriv[no_integrate_mask] = 0.0
            derivs_history.insert(0, new_deriv)
            if len(derivs_history) > 1:
                derivs_history.pop()
        elif method.upper() == "AB":
            # The first month has no derivative history. Rpath's Adams_run
            # starts from the derivative at the start state, which makes its
            # first month the branch below on an empty history: an Euler step
            # for the integrated groups, the fast ones half-way to equilibrium.
            # The EwE rule set, which has no Adams-Bashforth of its own to
            # follow, takes one RK4 step (it solves the fast groups inside).
            if month <= 1 and _ab_rk4_first:
                # Use one RK4 step then switch to AB2
                old_state = state.copy()
                # Mark parent integration method so RK4 instrumentation reports 'AB' for warmup
                params_dict["_integration_parent_method"] = "AB"
                try:
                    state = integrate_rk4(
                        state, params_dict, forcing_dict, fishing_dict, dt
                    )
                finally:
                    # Clean up the temporary context flag
                    params_dict.pop("_integration_parent_method", None)
                try:
                    new_deriv = deriv_vector(
                        state, params_dict, forcing_dict, fishing_dict
                    )
                    # Sanitize derivative before storing to history to avoid
                    # carrying non-finite or extreme values into Adams-Bashforth
                    new_deriv = np.nan_to_num(
                        new_deriv, nan=0.0, posinf=1e6, neginf=-1e6
                    )
                    new_deriv = np.clip(new_deriv, -1e6, 1e6)
                    # Zero derivatives for NoIntegrate groups to align with Rpath
                    if np.any(no_integrate_mask):
                        new_deriv[no_integrate_mask] = 0.0
                    derivs_history.insert(0, new_deriv)
                    if len(derivs_history) > 1:
                        derivs_history.pop()
                except Exception as e:
                    logger.debug("derivative history update failed: %s", e)
            else:
                if params_dict.get("VERBOSE_INSTRUMENTATION"):
                    logger.debug(
                        "DEBUG-INTEGRATOR: about to call integrate_ab with params_dict['INSTRUMENT_GROUPS']=%r",
                        params_dict.get("INSTRUMENT_GROUPS", None),
                    )
                state, new_deriv = integrate_ab(
                    state, derivs_history, params_dict, forcing_dict, fishing_dict, dt
                )
                # Fast equilibrium for NoIntegrate groups (Rpath adams_run):
                # B = (1 - SORWT) * biomeq + SORWT * B_old with
                # biomeq = TotGain / (TotLoss / B_old), from the derivative
                # at the start of the month; SORWT = 0.5.
                if np.any(no_integrate_mask):
                    from pypath.core.ecosim_deriv import compute_biomeq

                    eq_rates: dict = {}
                    with _frozen_hden(params_dict):
                        deriv_vector(
                            month_start_state.copy(),
                            params_dict,
                            forcing_dict,
                            fishing_dict,
                            rates=eq_rates,
                        )
                    if "TotGain" in eq_rates:
                        for i in np.where(no_integrate_mask)[0]:
                            if i == 0 or i > params.NUM_LIVING + params.NUM_DEAD:
                                continue
                            state[i] = compute_biomeq(
                                float(eq_rates["TotGain"][i]),
                                float(eq_rates["TotLoss"][i]),
                                float(month_start_state[i]),
                            )
                    new_deriv[no_integrate_mask] = 0.0
                derivs_history.insert(0, new_deriv)
                if len(derivs_history) > 1:
                    derivs_history.pop()
        else:
            # Continuous path: solve_ivp over the month with the month's
            # forcing, effort, forced F, forced biomass, StanzaPredRatio and
            # Ftime held (with forcing_interpolation, the interpolated keys
            # vary in time instead); slot 0 and the gear slots keep their
            # values.
            assert rhs is not None  # built above for the continuous methods
            _y0 = np.array(state[1 : _n_bio_c + 1], dtype=float, copy=True)
            if _ft_groups is not None:
                # a start Ftime outside [lower, cap] is clipped (the RHS
                # clips on use, so the dynamics do not change)
                _y0 = np.concatenate(
                    [
                        _y0,
                        np.clip(
                            _ftime_current[_ft_groups],
                            _feeding.lower,
                            _feeding.cap[_ft_groups],
                        ),
                    ]
                )
            # a failure in this month names it (start rates and integration)
            _month_label = f"month {month} (year {year_idx + scenario.start_year})"
            _forcing_at = None if _interp is None else _interp.for_month(month - 1, dt)
            try:
                if _qs is None:
                    rhs.set_month(
                        forcing_dict,
                        state,
                        _forced_mask,
                        _forced_now,
                        forcing_at=_forcing_at,
                    )
                else:
                    # also fixes the quasi-steady solve's start and chord
                    # Jacobian for the month
                    _qs.set_month(
                        forcing_dict,
                        state,
                        _forced_mask,
                        _forced_now,
                        forcing_at=_forcing_at,
                        y0=_y0,
                    )
                if _qs is not None and month == 1:
                    # the separation of time scales, once: the slowest
                    # quasi-steady group against the reduced Jacobian
                    _lam = _qs.reduced_rate()
                    _sep = min(_qs_rates) / _lam if _lam > 0.0 else float("inf")
                    assert solver_info is not None
                    solver_info["qs_separation"] = _sep
                    if _sep < 10.0:
                        logger.warning(
                            "fast_groups='quasi-steady': poor separation "
                            "qs_separation = %.3g < 10 (slowest quasi-steady "
                            "group %.3g /yr, largest |Re lambda| of the reduced "
                            "Jacobian %.3g /yr): the reduction may be "
                            "inaccurate; raise qs_rate",
                            _sep,
                            min(_qs_rates),
                            _lam,
                        )
                _start_rates = (
                    rhs.rates(_y0) if month == 1 and out_hden is not None else None
                )
                # under "log" the Jacobian is differentiated in z, and under
                # quasi-steady groups in the slow states: the month's solver
                # function is built inside integrate_month
                _jac = (
                    None
                    if _jac_reuse is None
                    or _cont_opts["positivity"] == "log"
                    or _qs is not None
                    else _jac_reuse.for_month(rhs, step_floor=_fd_floor)
                )
                res = integrate_month(
                    rhs,
                    _y0,
                    dt,
                    _cont_method,
                    _rtol,
                    _atol_run,
                    on_failure=_on_failure,
                    label=_month_label,
                    n_bio=_n_bio_c,
                    jac=_jac,
                    positivity=_cont_opts["positivity"],
                    jac_factory=(None if _jac_reuse is None else _jac_reuse.for_month),
                    # the split rule only where a tent has a kink: with no
                    # key varying in time the forcing is held
                    forcing_interpolation=(
                        "constant" if _interp is None else _interp_kind
                    ),
                    quasi_steady=_qs,
                    step_floor=_fd_floor,
                )
            except RuntimeError as e:
                if _month_label in str(e):  # already names the month
                    raise
                raise RuntimeError(f"{_month_label}: {e}") from e
            if month == 1 and out_hden is not None:
                out_hden[0] = _start_rates["Hden"]  # Hden solved at the start
            state = state.copy()
            state[1 : _n_bio_c + 1] = res.y_end[:_n_bio_c]
            _y_mean_full = np.zeros(n_groups)
            _y_mean_full[1 : _n_bio_c + 1] = res.y_mean
            _ftime_range = None
            if _ft_groups is not None:
                _ft_end = res.y_end[_n_bio_c:]
                _ftime_range = [float(_ft_end.min()), float(_ft_end.max())]
            # the month's mass budget over the integrated biomass states,
            # before the stanza overwrite, forced re-apply and floor below
            # (None under quasi-steady groups)
            _budget, _pool_budget = month_budget(
                _y0,
                res,
                params.NUM_LIVING,
                _n_bio_c,
                forced=bool(np.any(_forced_mask)),
                quasi_steady=_qs is not None,
            )
            solver_info["months"].append(
                {
                    "month": month,
                    "nfev": res.nfev,
                    "njev": res.njev,
                    "nlu": res.nlu,
                    "jac_fresh": (
                        0 if _jac_reuse is None else _jac_reuse.stats["jac_fresh"]
                    ),
                    "jac_reused": (
                        0 if _jac_reuse is None else _jac_reuse.stats["jac_reused"]
                    ),
                    "steps": res.steps,
                    "last_step": res.last_step,
                    "status": res.status,
                    "t_reached": res.t_reached,
                    "degraded": bool(res.degraded),
                    "clips": int(rhs.stats["clips"]),
                    "hden_passes_max": int(rhs.stats["hden_passes_max"]),
                    "hden_residual_max": float(rhs.stats["hden_residual_max"]),
                    "kernel_check": float(rhs.stats["kernel_check"]),
                    "min_state": float(rhs.stats["min_state"]),
                    "ftime_range": _ftime_range,
                    "budget_residual": _budget,
                    "pool_budget_residual": _pool_budget,
                    "nutrient_floor": int(rhs.stats["nutrient_floor"]),
                    "negative_export": int(rhs.stats["negative_export"]),
                    "qs_inner_max": (
                        None if _qs is None else int(_qs.stats["qs_inner_max"])
                    ),
                    # solves that fell back to pseudo-transient continuation
                    # and to hybr, and the evaluations those stages took
                    "qs_fallbacks": (
                        None if _qs is None else dict(_qs.stats["qs_fallbacks"])
                    ),
                }
            )
            _kernel_check = solver_info["months"][-1]["kernel_check"]
            if _kernel_check > KERNEL_CHECK_TOL:  # NaN (no check) does not warn
                logger.warning(
                    "%s: kernel_check %.3g > %g: the vectorised consumption "
                    "pass disagrees with the link loop at the month's checked "
                    "evaluation, so this run's consumption is not the loop's",
                    _month_label,
                    _kernel_check,
                    KERNEL_CHECK_TOL,
                )
        if np.any(_forced_mask):
            state[_forced_mask] = np.asarray(_forced_now)[_forced_mask]
        if _ibm_results is not None:
            # the IBM's own biomass, not a relaxation towards it
            for _i, _res in _ibm_results.items():
                state[_i] = float(_res.biomass)

        # Replace invalid numeric values to prevent NaN/inf runaway and
        # ensure non-negative biomass (the continuous path's month end is
        # finite and floored at 1e-20 already)
        if not _continuous:
            state = np.where(np.isfinite(state), state, EPSILON)
            state = np.maximum(state, EPSILON)
        # EwE6's RiskRate divides by BBAvg, the biomass after the month's RK4
        # and before the stanza update overwrites the stanza groups.
        _b_integrated = state.copy() if _has_risk else None

        # Multi-stanza update (Rpath SplitUpdate + SplitSetPred). The rates
        # come from the derivative where Rpath takes them: after the month's
        # integration for RK4, at the start of the month for AB.
        if stanza_state is not None:
            if _continuous:
                # Continuous path: the month means of FoodGain and of
                # LossPropToB / B, the latter at unit biomass so survival is
                # exp(-integral of Z dt)
                split_update(
                    stanzas_obj,
                    stanza_state,
                    np.ones(len(state)),
                    res.food_gain_mean,
                    res.loss_rate_mean,
                    forced_recs=forcing_dict.get("ForcedRecs"),
                    month_index=month - 1,
                )
            elif _stanza_stages:
                # EwE6 rule: growth from the last stage's consumption,
                # survival from the first stage's loss over the stanza
                # groups' start-of-month biomass (cEcoSimModel.rk4).
                split_update(
                    stanzas_obj,
                    stanza_state,
                    month_start_state,
                    _stanza_stages["last"]["FoodGain"],
                    _stanza_stages["first"]["LossPropToB"],
                    forced_recs=forcing_dict.get("ForcedRecs"),
                    month_index=month - 1,
                )
            else:
                rate_state = month_start_state if method.upper() == "AB" else state
                stanza_rates: dict = {}
                if _fast_ab is not None:
                    _, _sr_rates = _fast_ab.deriv(rate_state, _ab_packed, frozen=True)
                    stanza_rates["FoodGain"] = _sr_rates[0]
                    stanza_rates["LossPropToB"] = _sr_rates[2]
                else:
                    with _frozen_hden(params_dict):
                        deriv_vector(
                            rate_state.copy(),
                            params_dict,
                            forcing_dict,
                            fishing_dict,
                            rates=stanza_rates,
                        )
                split_update(
                    stanzas_obj,
                    stanza_state,
                    rate_state,
                    stanza_rates["FoodGain"],
                    stanza_rates["LossPropToB"],
                    forced_recs=forcing_dict.get("ForcedRecs"),
                    month_index=month - 1,
                )
            # Overwrite the stanza groups' biomass with sum(N * W)
            split_set_pred(stanzas_obj, stanza_state, state)
            stanza_biomass[month, stanza_idx] = state[stanza_idx]

        # Check for crash: a living group below its floor (_crash_floor)
        if crash_year < 0:
            low_biomass_groups = np.where(
                state[1 : params.NUM_LIVING + 1] < crash_floor
            )[0]
            if len(low_biomass_groups) > 0:
                # Record first crash year
                crash_year = year_idx + scenario.start_year
                # Track which groups crashed
                for grp_idx in low_biomass_groups:
                    crashed_groups.add(grp_idx + 1)  # +1 because we sliced from index 1

        # Store results
        out_biomass[month] = state
        if out_hden is not None:
            if _continuous:
                # Hden solved at the integrated month-end state res.y_end, as
                # it was before the stanza update above overwrote the stanza
                # groups
                try:
                    # under the forcing at the time reached
                    out_hden[month] = rhs.rates(res.y_end, res.t_reached)["Hden"]
                except RuntimeError as e:
                    if _month_label in str(e):  # already names the month
                        raise
                    raise RuntimeError(f"{_month_label}: {e}") from e
            else:
                out_hden[month] = params_dict["_hden"]

        # Compute consumption QQ matrix for this month to track Qlinks
        QQ_month = _compute_Q_matrix(params_dict, state, forcing_dict)
        # Ecotracer step (after biomass integration and Q computation)
        if _ecotracer_conc is not None:
            n_eco = len(_ecotracer_conc)
            eco_biomass = state[1 : n_eco + 1]
            eco_Q = QQ_month[1 : n_eco + 1, 1 : n_eco + 1]
            # detritus_fate=None for now (Phase 1 simplification)
            _ecotracer_conc = _ecotracer_step_fn(
                _ecotracer_conc,
                eco_biomass,
                eco_Q,
                ecotracer,
                dt=1.0 / 12,
                detritus_fate=None,
                n_living=params.NUM_LIVING,
            )
            _ecotracer_out[month] = _ecotracer_conc.copy()
        # Dynamic Ftime adjustment (Rpath ecosim.cpp; EwE6 rk4):
        # new_Ftime = L + (1-L)*Ft*((1-adj) + adj*QBopt/(FoodGain/B)), capped.
        # EwE rule: FoodGain per predator index of the start-of-month state
        # (CBlast; B for simple groups, B0 * StanzaPredRatio for stanza
        # groups); 'rpath' rule: FoodGain/B of the end-of-month state.
        # The continuous path integrates feeding time as states instead: the
        # month-end states are the next month's Ftime (after the Qlinks and
        # tracer above, which belong to this month's).
        if _continuous and _ft_groups is not None:
            _ftime_current[_ft_groups] = _ft_end
        if _has_ftime_adj and not _continuous:
            _ftime_lower = float(getattr(params, "ForagingTimeLowerLimit", 0.1))
            _ftime_max = getattr(params, "FtimeMax", None)
            _b_src = _ftime_index if _fg_ftime is not None else state
            # EwE updates integrated groups only (NoIntegrate = i or < 0,
            # cEcoSimModel.vb ~1761-1771): fast groups keep their Ftime.
            _skip_fast = _fg_ftime is not None
            _no_int = np.asarray(params.NoIntegrate)
            _end_rates = None  # 'rpath' rule RiskTime: month-end derivative
            for i in range(1, params.NUM_LIVING + 1):
                if _skip_fast and _no_int[i] != 0:
                    continue
                if i in _ibm_run:
                    continue  # held: its consumption is the IBM's, not Ecosim's
                if _ftime_adj[i] > 0 and _b_src[i] > 0 and _ftime_qbopt[i] > 0:
                    if _fg_ftime is not None:
                        food_gain = float(_fg_ftime[i])
                    else:
                        food_gain = float(np.nansum(QQ_month[:, i]))
                    qopt = float(_ftime_qbopt[i])
                    if _has_risk and _risk_time[i] > 0:
                        # EwE rule: predation of the start-of-month Derivt
                        # (EatenOfAvg) over the biomass after RK4 (BBAvg);
                        # 'rpath' rule: both from the month-end state.
                        if _fg_ftime is not None:
                            eaten_of = float(_fg_rates["FoodLoss"][i])
                            b_risk = float(_b_integrated[i])
                        else:
                            if _end_rates is None:
                                _end_rates = {}
                                with _frozen_hden(params_dict):
                                    deriv_vector(
                                        state.copy(),
                                        params_dict,
                                        forcing_dict,
                                        fishing_dict,
                                        rates=_end_rates,
                                    )
                            eaten_of = float(_end_rates["FoodLoss"][i])
                            b_risk = float(state[i])
                        qopt = _risk_qopt(
                            qopt,
                            float(_risk_time[i]),
                            float(_risk0[i]),
                            eaten_of,
                            b_risk,
                            float(_risk_mo[i]),
                        )
                    _ftime_current[i] = _ftime_update_rpath(
                        _ftime_current[i],
                        _ftime_adj[i],
                        qopt,
                        food_gain,
                        _b_src[i],
                        lower=_ftime_lower,
                        cap=float(_ftime_max[i]) if _ftime_max is not None else 2.0,
                    )
        # Accumulate monthly Q (converted to monthly by dividing by 12)
        if annual_qlink is not None:
            for li in range(len(params.PreyFrom)):
                prey = params.PreyFrom[li]
                pred = params.PreyTo[li]
                if prey < QQ_month.shape[0] and pred < QQ_month.shape[1]:
                    annual_qlink[year_idx, li] += QQ_month[prey, pred] / 12.0

        # Catch for this month: EwE6's BB x FishTime (PopulateResults,
        # cEcoSimModel.vb:2222-2389), the month-end biomass times the F set
        # for the month, forced F and forced catch included. The gear links
        # carry the gears' share (effort and fleet mediation); a forced F has
        # no fleet breakdown, as EwE books it under fleet 0.
        # Rpath 1.2.0 (CATCH_LOG_MEAN): F times the log-mean biomass over
        # each RK4 sub-step, or for AB over the month from its start to its
        # end after the stanza update (rk4_run's cum_Catch, Adams_run)
        _n_bio = params.NUM_LIVING + params.NUM_DEAD
        if _catch_log_mean and not _continuous:
            _cb = (
                log_mean(month_start_state, state) / 12.0
                if method.upper() == "AB"
                else _catch_bio
            )
            for i in range(1, len(params.FishFrom)):
                grp = params.FishFrom[i]
                out_gear_catch[month, i] = _month_link_f[i] * _cb[grp]
            out_catch[month, 1 : _n_bio + 1] = (
                _month_f[1 : _n_bio + 1] * _cb[1 : _n_bio + 1]
            )
        else:
            for i in range(1, len(params.FishFrom)):
                grp = params.FishFrom[i]
                out_gear_catch[month, i] = _month_link_f[i] * state[grp] / 12.0
            out_catch[month, 1 : _n_bio + 1] = (
                _month_f[1 : _n_bio + 1] * state[1 : _n_bio + 1] / 12.0
            )
        if _continuous:
            # Continuous path: the month's F times the month-mean biomass, the
            # integral of F x B over the month; EwE's month-end booking above
            # is kept in out_Catch_month_end.
            out_catch_month_end[month] = out_catch[month]
            for i in range(1, len(params.FishFrom)):
                grp = params.FishFrom[i]
                out_gear_catch[month, i] = _month_link_f[i] * _y_mean_full[grp] / 12.0
            out_catch[month, 1 : _n_bio + 1] = (
                _month_f[1 : _n_bio + 1] * _y_mean_full[1 : _n_bio + 1] / 12.0
            )

        # Fleet dynamics step (after catch computation)
        if _fleet_capacity is not None:
            # Accumulate catch into cumulative tracker by fleet and group
            for i in range(1, len(params.FishFrom)):
                gear_group_idx = params.FishThrough[i]
                gear_0based = int(gear_group_idx) - 1
                if _run_gear_lookup:
                    gear_idx = _run_gear_lookup.get(gear_0based, 0)
                else:
                    gear_idx = int(gear_group_idx - params.NUM_LIVING - params.NUM_DEAD)
                fleet_0 = gear_idx - 1
                group_0 = int(params.FishFrom[i]) - 1
                if 0 <= fleet_0 < _n_fd_fleets and 0 <= group_0 < params.NUM_GROUPS:
                    _fleet_cumul_catch[fleet_0, group_0] += out_gear_catch[month, i]

            # Update capacity and effort
            _fleet_capacity, _fleet_effort = _fleet_step_fn(
                _fleet_capacity,
                out_gear_catch[month],
                _fleet_cumul_catch,
                fleet_dynamics,
                params.FishThrough,
                params.FishFrom,
                _run_gear_lookup,
                n_fleets=_n_fd_fleets,
            )

            # Write effort into ForcedEffort for next month: the run's own
            # copy of the matrix (_with_own_effort), not the caller's
            if month < n_months:
                fishing_obj.ForcedEffort[month, 1 : _n_fd_fleets + 1] = _fleet_effort

            # Apply quota caps if TAC is set. The capped FishQ is the run's
            # own, kept in fishing_dict, where the derivative reads it; each
            # cap replaces that array (apply_quota_caps returns a copy), so
            # the caller's params.FishQ, the same array at the run's start,
            # stays as it was
            if fleet_dynamics.tac is not None:
                fishing_dict["FishQ"] = _fleet_quota_fn(
                    fishing_dict["FishQ"],
                    _fleet_cumul_catch,
                    fleet_dynamics.tac,
                    params.FishThrough,
                    params.FishFrom,
                    _run_gear_lookup,
                )

            # Store results — compute revenue/cost/profit for output
            _revenue = np.zeros(_n_fd_fleets)
            for i in range(1, len(params.FishThrough)):
                gear_group_idx = params.FishThrough[i]
                gear_0based = int(gear_group_idx) - 1
                if _run_gear_lookup:
                    gear_idx = _run_gear_lookup.get(gear_0based, 0)
                else:
                    gear_idx = int(gear_group_idx - params.NUM_LIVING - params.NUM_DEAD)
                fleet_0 = gear_idx - 1
                if 0 <= fleet_0 < _n_fd_fleets and i < len(fleet_dynamics.price):
                    _revenue[fleet_0] += (
                        out_gear_catch[month, i] * fleet_dynamics.price[i]
                    )

            _cost = np.zeros(_n_fd_fleets)
            for g in range(_n_fd_fleets):
                _cost[g] = (
                    fleet_dynamics.fixed_cost[g] / 12.0
                    + (fleet_dynamics.variable_cost[g] + fleet_dynamics.sailing_cost[g])
                    * _fleet_capacity[g]
                )

            _fleet_out_effort[month] = _fleet_effort
            _fleet_out_revenue[month] = _revenue
            _fleet_out_cost[month] = _cost
            _fleet_out_profit[month] = _revenue - _cost

        # Last in the month, with every output for it stored: the caller may
        # stop the run here, between months (never inside one).
        if on_month is not None and on_month(month, n_months) is True:
            raise RunCancelled(f"run cancelled after month {month} of {n_months}")

    # Calculate annual values
    annual_biomass = np.zeros((n_years, n_groups))
    annual_catch = np.zeros((n_years, n_groups))
    annual_qb = np.zeros((n_years, n_groups))

    for yr in range(n_years):
        start_m = yr * 12 + 1
        end_m = (yr + 1) * 12 + 1
        annual_biomass[yr] = np.mean(out_biomass[start_m:end_m], axis=0)
        annual_catch[yr] = np.sum(out_catch[start_m:end_m], axis=0)

    # If Qlink accumulation was tracked, ensure shape is set
    if "annual_qlink" not in locals():
        annual_qlink = np.zeros((n_years, len(params.PreyFrom)))

    # If stanza_biomass was not computed (no stanzas), set to None
    if stanza_biomass is None:
        stanza_biomass_out = None
    else:
        stanza_biomass_out = stanza_biomass

    # Ecotracer annual averaging
    _ecotracer_result = None
    if _ecotracer_out is not None:
        from pypath.core.ecotracer import EcotracerResult

        n_eco_groups = _ecotracer_out.shape[1]
        annual_conc = np.zeros((n_years, n_eco_groups))
        for yr in range(n_years):
            start_m = yr * 12 + 1
            end_m = (yr + 1) * 12 + 1
            annual_conc[yr] = np.mean(_ecotracer_out[start_m:end_m], axis=0)

        group_names = [params.spname[i] for i in range(1, n_eco_groups + 1)]
        _ecotracer_result = EcotracerResult(
            out_Conc=_ecotracer_out,
            annual_Conc=annual_conc,
            group_names=group_names,
        )

    # Fleet dynamics annual averaging
    _fleet_result = None
    if _fleet_out_effort is not None:
        from pypath.core.fleet_dynamics import FleetDynamicsResult

        annual_effort = np.zeros((n_years, _n_fd_fleets))
        annual_profit = np.zeros((n_years, _n_fd_fleets))
        for yr in range(n_years):
            start_m = yr * 12 + 1
            end_m = (yr + 1) * 12 + 1
            annual_effort[yr] = np.mean(_fleet_out_effort[start_m:end_m], axis=0)
            annual_profit[yr] = np.sum(_fleet_out_profit[start_m:end_m], axis=0)

        fleet_names = []
        if hasattr(params, "fleet_idx") and params.fleet_idx is not None:
            for fi in params.fleet_idx:
                idx_1based = int(fi) + 1
                if idx_1based < len(params.spname):
                    fleet_names.append(params.spname[idx_1based])
                else:
                    fleet_names.append(f"Fleet{idx_1based}")
        else:
            fleet_names = [f"Fleet{i + 1}" for i in range(_n_fd_fleets)]

        _fleet_result = FleetDynamicsResult(
            out_Effort=_fleet_out_effort,
            out_Revenue=_fleet_out_revenue,
            out_Cost=_fleet_out_cost,
            out_Profit=_fleet_out_profit,
            annual_Effort=annual_effort,
            annual_Profit=annual_profit,
            fleet_names=fleet_names,
        )

    # Create end state
    end_state = RsimState(
        Biomass=state.copy(),
        N=np.zeros(n_groups),
        # the feeding time as updated month by month, not the start value
        Ftime=np.asarray(_ftime_current, dtype=float).copy(),
    )

    # Build predator-prey identifiers for output
    pred_names = np.array(
        [params.spname[params.PreyTo[i]] for i in range(len(params.PreyTo))]
    )
    prey_names = np.array(
        [params.spname[params.PreyFrom[i]] for i in range(len(params.PreyFrom))]
    )

    # Gear catch identifiers
    gear_catch_sp = np.array(
        [params.spname[params.FishFrom[i]] for i in range(len(params.FishFrom))]
    )
    gear_catch_gear = np.array(
        [
            (
                params.spname[params.FishThrough[i]]
                if params.FishThrough[i] < len(params.spname)
                else f"Gear{params.FishThrough[i]}"
            )
            for i in range(len(params.FishThrough))
        ]
    )
    fish_discard = getattr(params, "FishDiscard", None)
    if fish_discard is not None and len(fish_discard) == len(params.FishTo):
        gear_catch_disp = np.where(fish_discard, "Discards", "Landings")
    else:
        # Parameters without the flag: a link to Outside counts as landings
        gear_catch_disp = np.where(params.FishTo == 0, "Landings", "Discards")

    # Return full monthly time series including the initial snapshot (index 0).
    # Tests and downstream code expect the initial state to be included as row 0.

    if solver_info is not None:
        assert rhs is not None
        # every right-hand side evaluation of the run: solver, start checks,
        # quadrature and output rates
        solver_info["rhs_evals"] = int(rhs.evals)
    return RsimOutput(
        notes=list(_run_notes),
        out_Biomass=out_biomass,
        out_Catch=out_catch,
        out_Gear_Catch=out_gear_catch,
        annual_Biomass=annual_biomass,
        annual_Catch=annual_catch,
        annual_QB=annual_qb,
        annual_Qlink=annual_qlink,
        stanza_biomass=stanza_biomass_out,
        out_FishMort=out_fishmort,
        out_Hden=out_hden,
        end_state=end_state,
        crash_year=crash_year,
        crashed_groups=crashed_groups,
        pred=pred_names,
        prey=prey_names,
        Gear_Catch_sp=gear_catch_sp,
        Gear_Catch_gear=gear_catch_gear,
        Gear_Catch_disp=gear_catch_disp,
        start_state=copy.deepcopy(scenario.start_state),
        params={
            "NUM_GROUPS": params.NUM_GROUPS,
            "NUM_LIVING": params.NUM_LIVING,
            "years": n_years,
            # M0 as used by this run, including its small-residual adjustments
            "M0": np.asarray(params_dict["M0"]).copy(),
        },
        ecotracer=_ecotracer_result,
        fleet_dynamics=_fleet_result,
        solver_info=solver_info,
        out_Catch_month_end=out_catch_month_end,
    )


def _build_active_link_matrix(params: RsimParams) -> np.ndarray:
    """Build boolean matrix of active predator-prey links."""
    n = params.NUM_GROUPS + 1
    active = np.zeros((n, n), dtype=bool)
    for i in range(len(params.PreyFrom)):
        prey = params.PreyFrom[i]
        pred = params.PreyTo[i]
        if prey < n and pred < n:
            active[prey, pred] = True
    return active


def _build_link_matrix(params: RsimParams, link_values: np.ndarray) -> np.ndarray:
    """Build matrix from link-based array."""
    n = params.NUM_GROUPS + 1
    matrix = np.zeros((n, n))
    for i in range(len(params.PreyFrom)):
        prey = params.PreyFrom[i]
        pred = params.PreyTo[i]
        if prey < n and pred < n and i < len(link_values):
            matrix[prey, pred] = link_values[i]
    return matrix


def _overlap_settings(params) -> dict:
    """The overlap weights and the handling switch as the consumption kernels
    read them: ``[prey, pred]`` matrices, like VV and DD.

    ``HandleSelf`` and ``ScrambleSelf`` are per-group arrays on RsimParams
    (one weight per predator, as in Rpath): each link takes its predator's.
    ``PredPredWeight`` and ``PreyPreyWeight`` are the pooling weights of the
    two suites. For ``rsim_run`` and, where they change a result, for a run
    on a grid (``pypath.spatial.integration``).
    """
    out = {
        "HandleSelf": (
            _group_link_matrix(params, params.HandleSelf, "HandleSelf")
            if hasattr(params, "HandleSelf")
            else None
        ),
        "ScrambleSelf": (
            _group_link_matrix(params, params.ScrambleSelf, "ScrambleSelf")
            if hasattr(params, "ScrambleSelf")
            else None
        ),
        "HandleSwitch": (
            _build_link_matrix(params, params.HandleSwitch)
            if hasattr(params, "HandleSwitch")
            else None
        ),
    }
    # Build weight matrices (default 1.0 per active link)
    n_pp = params.NUM_GROUPS + 1
    PredPredWeight = np.zeros((n_pp, n_pp))
    PreyPreyWeight = np.zeros((n_pp, n_pp))
    if hasattr(params, "PredPredWeight") and hasattr(params, "PreyPreyWeight"):
        PredPredWeight = _build_link_matrix(params, params.PredPredWeight)
        PreyPreyWeight = _build_link_matrix(params, params.PreyPreyWeight)
    else:
        # Fallback: weight 1.0 for every active link
        for lk in range(len(params.PreyFrom)):
            prey = params.PreyFrom[lk]
            pred = params.PreyTo[lk]
            if prey < n_pp and pred < n_pp:
                PredPredWeight[prey, pred] = 1.0
                PreyPreyWeight[prey, pred] = 1.0
    out["PredPredWeight"] = PredPredWeight
    out["PreyPreyWeight"] = PreyPreyWeight
    return out


def _group_link_matrix(params: RsimParams, values, name: str) -> np.ndarray:
    """``[prey, pred]`` matrix of a per-predator weight (HandleSelf,
    ScrambleSelf) for the consumption kernels.

    ``rsim_params`` builds these as one value per group (length
    ``NUM_GROUPS + 1``, Rpath's ``rep(x, NUM_GROUPS + 1)``), and Rpath's C++
    unrolls them by the link's predator (``Hself = HandleSelf[PreyTo]``,
    ``Sself = ScrambleSelf[PreyTo]``, ``ecosim.cpp``), so every link of a
    predator gets that predator's value. An array of length
    ``len(PreyFrom)`` is taken as one value per link, unchanged, for
    backward compatibility; when both lengths are equal it is read per
    group, with a warning if its values differ (a uniform array gives the
    same matrix either way). Any other length raises ``ValueError``. Cells
    that are not links stay 0.
    """
    n = params.NUM_GROUPS + 1
    prey = np.asarray(params.PreyFrom, dtype=int)
    pred = np.asarray(params.PreyTo, dtype=int)
    values = np.asarray(values, dtype=float)
    if values.ndim == 1 and len(values) == n:
        if len(prey) == n and np.unique(values).size > 1:
            warnings.warn(
                f"{name} has {n} values, both NUM_GROUPS + 1 and the number of "
                "predator-prey links; it is read per group (one value per "
                "predator), as rsim_params builds it, not per link.",
                UserWarning,
                stacklevel=3,
            )
        matrix = np.zeros((n, n))
        ok = (prey < n) & (pred < n)
        matrix[prey[ok], pred[ok]] = values[pred[ok]]
        return matrix
    if values.ndim == 1 and len(values) == len(prey):
        return _build_link_matrix(params, values)
    raise ValueError(
        f"{name} must hold one value per group (length NUM_GROUPS + 1 = {n}) "
        f"or one per predator-prey link (length {len(prey)}); got shape "
        f"{values.shape}"
    )


# With DD this large, Rpath's handling term DD / (DD - 1 + preyYY) is exactly 1
# ("large DD = no handling time effect", Rpath), in every derivative kernel.
_NO_LINK_HANDLING = 1e300


def _handling_matrix(params: RsimParams) -> np.ndarray:
    """The DD matrix the derivative uses.

    Rpath multiplies each link by DD / (DD - 1 + preyYY), so a predator's
    intake from one prey saturates as that prey becomes abundant. EwE6 has no
    per-link term: handling time acts on the predator's total intake,
    Hden = 1 + Htime x sum(a x V), Htime = pred / (CmCo x B0 x QB)
    (cEcoSimModel.Derivt, vb 2896-2969), which at CmCo = 1000 stays within
    0.1 % of its base value unless the predator eats far more per head than at
    base, and is not modelled. Under the EwE rule (LINK_HANDLING_TERM False)
    every link gets a DD so large that the term is 1.
    """
    if getattr(params, "LINK_HANDLING_TERM", True):
        return _build_link_matrix(params, params.DD)
    return _build_link_matrix(params, np.full(len(params.PreyFrom), _NO_LINK_HANDLING))


def _ewe_handling_setup(params, n_groups: int):
    """EwE6 handling-time state for a run, or None when it is off.

    Returns ``(hden0, hden_start, cmco_qb)`` by group: Hden0 = CmCo /
    (CmCo - 1), carried by the base search rates (Dzero); the run's start
    value CmCo / (CmCo + 1) (SetTimeSteps); and CmCo x QB (0 where there is
    no handling). Consumers with QB > 0 and CmCo > 1 only: a producer's
    FtimeQBOpt is its P/B, and EwE's Htime is 0 for it (SimQB = 0);
    mixotrophs (0 < PP < 1) are consumers.
    """
    if not getattr(params, "EWE_HANDLING_TIME", False) or params.CmCo is None:
        return None
    cmco = np.asarray(params.CmCo, dtype=float)[:n_groups]
    qb = np.asarray(params.FtimeQBOpt, dtype=float)[:n_groups]
    consumer = np.zeros(n_groups, dtype=bool)
    consumer[1 : params.NUM_LIVING + 1] = True
    consumer &= np.asarray(params.PP_type, dtype=float)[:n_groups] < 1
    consumer &= (qb > 0) & (cmco > 1.0)
    hden0 = np.ones(n_groups)
    hden0[consumer] = cmco[consumer] / (cmco[consumer] - 1.0)
    hden_start = np.ones(n_groups)
    hden_start[consumer] = cmco[consumer] / (cmco[consumer] + 1.0)
    return hden0, hden_start, np.where(consumer, cmco * qb, 0.0)


class _frozen_hden:
    """Evaluate the derivative without advancing EwE6's Hden: only the
    integration's calls (EwE's Derivt in rk4) update it; PyPath's extra
    evaluations of the same state (feeding time, stanza and fast-group rates)
    must not."""

    def __init__(self, params_dict):
        self.params_dict = params_dict

    def __enter__(self):
        self.params_dict["_hden_frozen"] = True
        return self

    def __exit__(self, *exc):
        self.params_dict.pop("_hden_frozen", None)
        return False


def _risk_qopt(cbase, risk_time, risk0, eaten_of, biomass, mo):
    """EwE6's optimal consumption with the predator effect on feeding time.

    Qmain = (1 - RiskTime) x Cbase and Qrisk = RiskTime x Cbase x risk0, with
    risk0 = StartEatenOf / B0 + mo; Qopt = Qmain + Qrisk / RiskRate, RiskRate
    = EatenOf / B + mo + 1e-10 (cEcoSimModel.vb 3309-3314, 1765-1766). Equals
    Cbase at the base risk and without RiskTime.
    """
    if risk_time <= 0:
        return cbase
    risk_rate = eaten_of / biomass + mo + 1e-10 if biomass > 0 else np.inf
    return (1.0 - risk_time) * cbase + risk_time * cbase * risk0 / risk_rate


def _ftime_update_rpath(
    old_ftime, ftadj, qbopt, food_gain, biomass, lower=0.1, cap=2.0
):
    """Monthly feeding-time update (Rpath ecosim.cpp; EwE6 rk4).

    new_Ftime = L + (1 - L) * old_Ftime * ((1 - adj) + adj * QBopt / (FoodGain/B))

    Rpath: L = 0.1, cap 2. EwE6: L = ForagingTimeLowerLimit (default 0.01)
    and the cap is the group's FtimeMax.
    """
    if food_gain <= 0 or biomass <= 0 or qbopt <= 0:
        return old_ftime
    actual_qb = food_gain / biomass
    new_ftime = lower + (1.0 - lower) * old_ftime * (
        (1.0 - ftadj) + ftadj * qbopt / actual_qb
    )
    return min(new_ftime, cap)


def _compute_Q_matrix(
    params_dict: dict, state: np.ndarray, forcing: dict
) -> np.ndarray:
    """The consumption table of the link output, Ecotracer and the 'rpath'
    rule's feeding-time update.

    Rpath's functional response on every link between groups at ``state``,
    with the predator's feeding time, prey switching, Rpath's prey and
    search forcing and a consumer's imported diet. It is not
    ``deriv_vector``'s consumption: it has no prey feeding time, no overlap
    weights (``ScrambleSelf``, ``HandleSelf``), no ``HandleSwitch``, no EwE
    handling state, EwE prey forcing, link forcing or mediation, no floor on
    the prey term and no link from Outside to a producer. The two agree on
    the links between groups with none of those in play, away from the
    biomass floor.

    Taking the table from the derivative needs one more evaluation a month
    (measured: 15-20 % of a run under the EwE rule set, which steps once a
    month, and 2-5 % under the 'rpath' rule set, which steps four times) or
    the integration's first stage handed through every integration path;
    neither is done here.
    """
    NUM_GROUPS = params_dict["NUM_GROUPS"]
    NUM_LIVING = params_dict["NUM_LIVING"]

    Bbase = params_dict.get("Bbase", state.copy())
    ActiveLink = params_dict.get(
        "ActiveLink", np.zeros((NUM_GROUPS + 1, NUM_GROUPS + 1), dtype=bool)
    )
    VV = params_dict.get("VV", np.zeros((NUM_GROUPS + 1, NUM_GROUPS + 1)))
    DD = params_dict.get("DD", np.ones((NUM_GROUPS + 1, NUM_GROUPS + 1)))
    QQbase = params_dict.get("QQbase", np.zeros((NUM_GROUPS + 1, NUM_GROUPS + 1)))

    Ftime = forcing.get("Ftime", np.ones(NUM_GROUPS + 1))
    ForcedPrey = forcing.get("ForcedPrey", np.ones(NUM_GROUPS + 1))

    BB = state.copy()

    # Ensure VV, DD, and QQbase are full (n x n) matrices. Callers sometimes
    # pass link-based 1-D arrays; convert them using PreyFrom/PreyTo if
    # available, or reshape when sizes match.
    def _ensure_mat(arr, name):
        a = np.asarray(arr)
        n = NUM_GROUPS + 1
        if a.ndim == 2 and a.shape == (n, n):
            return a
        if a.ndim == 1:
            prey_from = params_dict.get("PreyFrom")
            prey_to = params_dict.get("PreyTo")
            if prey_from is not None and prey_to is not None:
                m = np.zeros((n, n))
                for i in range(min(len(a), len(prey_from))):
                    prey = int(prey_from[i])
                    pred = int(prey_to[i])
                    if prey < n and pred < n:
                        m[prey, pred] = a[i]
                return m
            if a.size == n * n:
                return a.reshape((n, n))
        # Fallback: return zero matrix of correct shape
        return np.zeros((n, n))

    VV = _ensure_mat(VV, "VV")
    DD = _ensure_mat(DD, "DD")
    QQbase = _ensure_mat(QQbase, "QQbase")

    # EwE6 prey switching, as in deriv_vector
    _switch_power = params_dict.get("SwitchPower")
    if _switch_power is not None and np.any(np.asarray(_switch_power) > 0):
        from pypath.core.ecosim_deriv import apply_prey_switching

        VV, QQbase = apply_prey_switching(
            state,
            VV,
            QQbase,
            _switch_power,
            params_dict.get("SwitchBbase", Bbase),
            params_dict.get("SwitchA"),
        )

    # Ensure ActiveLink is a boolean matrix; if not, try to build it from
    # PreyFrom/PreyTo arrays when available.
    # If ActiveLink is missing, malformed, or empty, try to build it from
    # PreyFrom/PreyTo arrays.
    if (
        not isinstance(ActiveLink, np.ndarray)
        or ActiveLink.shape != (NUM_GROUPS + 1, NUM_GROUPS + 1)
        or not ActiveLink.any()
    ):
        ActiveLink = np.zeros((NUM_GROUPS + 1, NUM_GROUPS + 1), dtype=bool)
        prey_from = params_dict.get("PreyFrom")
        prey_to = params_dict.get("PreyTo")
        if prey_from is not None and prey_to is not None:
            for i in range(min(len(prey_from), len(prey_to))):
                prey = int(prey_from[i])
                pred = int(prey_to[i])
                if 0 <= prey <= NUM_GROUPS and 0 <= pred <= NUM_GROUPS:
                    ActiveLink[prey, pred] = True

    # preyYY and predYY
    _bbase = np.asarray(Bbase, dtype=float)
    _safe = np.where(_bbase > 0, _bbase, 1.0)
    preyYY = np.zeros(NUM_GROUPS + 1)
    _g = slice(1, NUM_GROUPS + 1)
    preyYY[_g] = np.where(
        _bbase[_g] > 0, BB[_g] / _safe[_g] * np.asarray(ForcedPrey)[_g], 0.0
    )

    predYY = np.zeros(NUM_GROUPS + 1)
    _l = slice(1, NUM_LIVING + 1)
    predYY[_l] = np.where(
        _bbase[_l] > 0, np.asarray(Ftime)[_l] * BB[_l] / _safe[_l], 0.0
    )
    # consumer search-rate forcing, as in deriv_vector
    _forced_search = forcing.get("ForcedSearch")
    if _forced_search is not None:
        _fs = np.asarray(_forced_search, dtype=float)
        _pp = np.asarray(params_dict.get("PP_type", np.zeros(NUM_GROUPS + 1)))
        if _fs.shape[0] == NUM_GROUPS + 1:
            for i in range(1, NUM_LIVING + 1):
                if _pp[i] == 0:
                    predYY[i] *= _fs[i]
    # Multi-stanza groups: same predator term as deriv_vector
    stanza_ratio = forcing.get("StanzaPredRatio")
    if stanza_ratio is not None:
        has_ratio = np.isfinite(stanza_ratio)
        predYY[has_ratio] = Ftime[has_ratio] * stanza_ratio[has_ratio]

    QQ = np.zeros((NUM_GROUPS + 1, NUM_GROUPS + 1))

    # Vectorised over all active (prey, pred) links; same arithmetic order as
    # the per-link loop it replaces, so results are bit-identical.
    _bb = np.asarray(BB, dtype=float)
    _link = (
        np.asarray(ActiveLink[1:, 1 : NUM_LIVING + 1], dtype=bool)
        & (_bb[1:, None] > 0)
        & (_bb[None, 1 : NUM_LIVING + 1] > 0)
        & (QQbase[1:, 1 : NUM_LIVING + 1] > 0)
    )
    _prey, _pred = np.nonzero(_link)
    if _prey.size:
        _prey = _prey + 1
        _pred = _pred + 1
        vv = VV[_prey, _pred]
        dd = DD[_prey, _pred]
        qbase = QQbase[_prey, _pred]
        PYY = preyYY[_prey]
        PDY = predYY[_pred]
        # No special case at DD = 1 or VV = 1: the closed form gives
        # prey-independent (handling-limited) and donor-controlled
        # consumption there, which is what those settings mean in EwE.
        dd_term = dd / np.maximum(dd - 1.0 + np.maximum(PYY, 1e-10), 1e-10)
        vv_term = vv / np.maximum(vv - 1.0 + np.maximum(PDY, 1e-10), 1e-10)
        Q_calc = qbase * PDY * PYY * dd_term * vv_term
        QQ[_prey, _pred] = np.maximum(Q_calc, 0.0)

    # Imported diet, as deriv_vector credits it: QB * import * B, which
    # rsim_params stores as the link from group 0 (QQbase[0, i] at Bbase)
    PP_type = params_dict.get("PP_type", np.zeros(NUM_GROUPS + 1))
    for pred in range(1, NUM_LIVING + 1):
        if PP_type[pred] <= 0 and Bbase[pred] > 0 and QQbase[0, pred] > 0:
            QQ[0, pred] = QQbase[0, pred] / Bbase[pred] * BB[pred]

    return QQ


def _ab_step_compiled(fast, packed, state, derivs_history, params_dict, dt):
    """integrate_ab on the compiled derivative (``fast.deriv``).

    The same arithmetic as :func:`integrate_ab` without its instrumentation,
    which the compiled path refuses.
    """
    from pypath.core.ecosim_deriv import _sanitize_deriv

    deriv_current, _ = fast.deriv(state, packed)
    deriv_current = _sanitize_deriv(deriv_current)
    if len(derivs_history) >= 1:
        new_state = state + (dt / 2.0) * (
            3.0 * deriv_current - _sanitize_deriv(np.asarray(derivs_history[0]))
        )
    else:
        new_state = state + dt * deriv_current
    Bbase = params_dict.get("Bbase", state)
    pos_mask = Bbase[1:] > 0
    new_state[1:] = np.where(
        pos_mask,
        np.clip(new_state[1:], Bbase[1:] * 1e-15, Bbase[1:] * 1e15),
        np.maximum(new_state[1:], 0.0),
    )
    no_integrate = (
        np.asarray(params_dict.get("NoIntegrate", np.zeros(len(new_state)))) != 0
    )
    if np.any(no_integrate) and params_dict.get("Bbase") is not None:
        new_state[no_integrate] = params_dict["Bbase"][no_integrate]
        deriv_current[no_integrate] = 0.0
    return new_state, deriv_current


# The functions as defined in this module, for pypath.core.ecosim_fast: it
# compiles what they compute, and stands aside for the Python path when one
# of them has been replaced (a test's spy, a caller's own version).
_DEFINED_HOOKS = {
    _k: _v
    for _k, _v in list(globals().items())
    if callable(_v)
    and not isinstance(_v, type)
    and getattr(_v, "__module__", None) == __name__
}
