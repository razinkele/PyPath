"""
Spatial-temporal integration for ECOSPACE.

Integrates ECOSPACE spatial dynamics with Ecosim temporal dynamics:
- Spatial derivative calculation (local dynamics + movement)
- RK4 integration extended for spatial state
- Wrapper functions for spatial simulations
- Backward compatibility with non-spatial Ecosim
"""

from __future__ import annotations

import copy
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import TYPE_CHECKING, Callable, Dict, Optional

import numpy as np

from pypath.core._parallel import NUMPY_DEFAULT_ERRSTATE, resolve_n_jobs
from pypath.core._parallel import mp_context as mp_context_for

# Import ecosim_deriv at module level - no circular dependency exists
from pypath.core.ecosim_deriv import (
    _rk4_fast_equilibrium,
    _rk4_fast_mask,
    deriv_vector,
)
from pypath.core.stanzas import (
    RsimStanzaState,
    check_stanza_arrays,
    split_set_pred,
    split_update,
    stanza_group_indices,
)
from pypath.spatial import batched_fast
from pypath.spatial.batched import batch_supported, deriv_batched
from pypath.spatial.batched_fast import (
    deriv_spatial_fast,
    fast_supported,
    spatial_call,
)
from pypath.spatial.calibration import ewe_space_calibration
from pypath.spatial.fishing import SpatialFishing, effort_multipliers

logger = logging.getLogger(__name__)

_MISSING = object()  # stands for a key the caller's params did not have

# Evaluate all patches in one batched computation when supported
# (pypath.spatial.batched); False forces the per-patch path.
USE_BATCHED_DERIV = True
# ... compiled with numba (pypath.spatial.batched_fast) when it is installed
# and PYPATH_FAST_ECOSPACE is not 0; False keeps NumPy's batched derivative.
USE_FAST_BATCHED = batched_fast.ENABLED
# rsim_run_spatial's RK4 months on the compiled derivative directly, with the
# compiled diffusion (pypath.spatial.diffusion_fast): round-off apart from the
# months through deriv_vector_spatial and SciPy's solve. False keeps those.
USE_FAST_MONTH = batched_fast.MONTH_ENABLED


def _diffuse_rows(biomass: np.ndarray, solvers) -> None:
    """Each (row, solver) pair's implicit diffusion step, in place:
    ``biomass[row] = solver.solve(biomass[row])`` (a copy for None), as
    ``implicit_diffusion_step`` does. (The solves are too small for
    threads: split over two they took longer, 2026-11-28.)"""
    for row, lu in solvers:
        if lu is None:
            biomass[row] = np.array(biomass[row], dtype=float)
        else:
            biomass[row] = lu.solve(np.asarray(biomass[row], dtype=float))


def _restore_keys(params: dict, saved: dict) -> None:
    """Put back keys saved as ``{key: value or _MISSING}``; missing ones go."""
    for key, value in saved.items():
        if value is _MISSING:
            params.pop(key, None)
        else:
            params[key] = value


if TYPE_CHECKING:
    from pypath.core.ecosim import RsimOutput, RsimScenario
    from pypath.spatial.ecospace_params import EcospaceParams, EnvironmentalDrivers
    from pypath.spatial.mpa import MPAConfig


def _patch_area_fractions(ecospace, n_patches: int) -> np.ndarray:
    """Each patch's share of the total area (all equal if areas are unknown)."""
    areas = getattr(getattr(ecospace, "grid", None), "patch_areas", None)
    if areas is None or len(areas) != n_patches or not np.all(np.asarray(areas) > 0):
        return np.full(n_patches, 1.0 / n_patches)
    areas = np.asarray(areas, dtype=float)
    return areas / areas.sum()


def _local_deriv(
    state_patch, params, forcing, fishing, t, patch_share, patch_idx, rates=None
):
    """Ecosim derivative of one patch, evaluated on densities when shares are given.

    ``rates``, if given, is filled like ``deriv_vector``'s ``rates`` and holds
    the patch's absolute flows (per patch, not per unit area).
    """
    if patch_share is None:
        return deriv_vector(state_patch, params, forcing, fishing, t=t, rates=rates)
    w = patch_share[patch_idx]
    deriv = w * deriv_vector(
        state_patch / w, params, forcing, fishing, t=t, rates=rates
    )
    if rates is not None:
        for key, value in rates.items():
            rates[key] = value * w
    return deriv


# Keys of the run's params the patch workers do not get: the pool itself and
# the per-patch arrays, whose columns travel with each chunk.
_NOT_FOR_WORKERS = (
    "_patch_pool",
    "_hden_patches",
    "_eat_eff_patches",
    "_nut_scale_patches",
)


def _patch_chunk_derivs(
    state_cols,
    params,
    forcings,
    fishing,
    t,
    shares,
    hden_cols,
    eat_cols,
    bref_cols,
    qq_bases,
    want_rates,
):
    """Local derivatives of a chunk of patches, in a worker process.

    The same calls as the serial loop of ``deriv_vector_spatial``, on the
    worker's own copy of ``params``. Returns the derivative columns, the Hden
    columns (advanced by the calls) and each patch's rates.
    """
    deriv = np.zeros_like(state_cols, dtype=float)
    rates_list = []
    # A worker inherits neither the caller's warning filters nor its
    # np.seterr; it runs with warnings ignored and numpy's defaults.
    with warnings.catch_warnings(), np.errstate(**NUMPY_DEFAULT_ERRSTATE):
        warnings.simplefilter("ignore")
        for j in range(state_cols.shape[1]):
            if hden_cols is not None:
                params["_hden"] = hden_cols[:, j]  # a view, advanced in place
            if eat_cols is not None:
                params["_eat_eff"] = eat_cols[:, j]
            if bref_cols is not None:
                params["B_BaseRef"] = bref_cols[:, j]
                params["Bbase"] = bref_cols[:, j]
                if qq_bases is not None:
                    params["QQbase"] = qq_bases[j]
            rates = {} if want_rates else None
            deriv[:, j] = _local_deriv(
                state_cols[:, j],
                params,
                forcings[j],
                fishing,
                t,
                shares,
                j,
                rates=rates,
            )
            rates_list.append(rates)
    return deriv, hden_cols, rates_list


def _n_patch_workers(scenario, ecospace, n_jobs) -> int:
    """Worker processes for a spatial run's patches; 1 keeps the serial loop.

    ``n_jobs`` is checked as ``resolve_n_jobs`` does and capped at the number
    of patches. A scenario with IBM groups runs serially: their individuals
    live in this process, and a worker's changes to its copy would be lost.
    """
    n_workers = resolve_n_jobs(n_jobs, ecospace.grid.n_patches)
    if n_workers > 1 and getattr(scenario.params, "ibm_groups", None):
        logger.info("n_jobs=%s ignored: IBM groups run in this process only", n_jobs)
        return 1
    return n_workers


def _ecosim_detritus_out(params, forcing, fishing, biomass, hden_start):
    """Ecosim's DetritusOut, which EwE6 Ecospace uses in every cell
    (cEcoSpace.vb:2427, cSpaceSolver.vb:1035).

    As rsim_run: Ecosim's SetTimeSteps Derivt at the start biomass advances
    Hden, and the next Derivt, after FirstTime is armed again (vb 860), fixes
    each detritus pool's export rate. Both start from the month's state with
    its forced biomass, as rsim_run's, and run on a copy of ``params`` whose
    IBM groups are copies too (they step in every derivative).
    """
    ecosim = dict(params)
    ecosim["_detritus_pass_on"] = True  # Ecosim's export rate, with the pass-on
    ecosim.pop("_hden_patches", None)
    ecosim.pop("_mediation_density_scale", None)
    if ecosim.get("ibm_groups"):
        ecosim["ibm_groups"] = copy.deepcopy(ecosim["ibm_groups"])
    state = np.array(biomass, dtype=float)
    forced = np.asarray(forcing.get("ForcedBio", np.zeros(0)), dtype=float)
    if forced.shape == state.shape:
        state[forced > 0] = forced[forced > 0]
    if hden_start is not None:
        ecosim["_hden"] = np.array(hden_start, dtype=float, copy=True)
        deriv_vector(state.copy(), ecosim, forcing, fishing)
    ecosim["_det_out"] = np.full(len(state), np.nan)
    deriv_vector(state.copy(), ecosim, forcing, fishing)
    return ecosim["_det_out"]


def _capacity_matrix(ecospace, mpa_cap_mult, n_rows, n_patches, patch_share):
    """Per-group, per-patch habitat capacity as EwE6 uses it, or None (#58, B4).

    EwE starts a cell at ``B * HabCap * nWaterCells / TotHabCap``: only the
    pattern of a group's capacity matters, normalised to an area-weighted
    mean of 1. EwE's Ecospace always uses HabCap, so the habitat capacity
    always applies; an MPA capacity bonus multiplies it. Row 0 (Outside),
    groups without a capacity row and groups whose capacity is the same in
    every patch stay at 1. Returns None when no group's capacity varies and
    there is no MPA bonus: the run is then the uniform one.
    """
    w = (
        np.asarray(patch_share, dtype=float)
        if patch_share is not None
        else np.full(n_patches, 1.0 / n_patches)
    )
    cap = np.ones((n_rows, n_patches))
    varied = False
    raw = getattr(ecospace, "habitat_capacity", None)
    if raw is not None:
        raw = np.asarray(raw, dtype=float)
        for g in range(min(raw.shape[0], n_rows - 1)):
            row = raw[g]
            if np.all(row == row[0]):
                continue
            mean = float(np.sum(w * row))
            if mean > 0:
                cap[g + 1] = row / mean
                varied = True
    if mpa_cap_mult is not None:
        cap[1:] *= np.asarray(mpa_cap_mult, dtype=float)[np.newaxis, :]
        varied = True
    return cap if varied else None


def _raw_capacity(ecospace, n_rows, n_patches):
    """Each group's habitat capacity per patch as EwE's HabCap, or None.

    Rows by state index: row 0 (Outside) and groups without a capacity row
    are 1. Each row is divided by its maximum, as EwE's normalizeCapacityMap
    does, so it peaks at 1 and a constant row is 1 everywhere (maps read
    from an EwE database already peak at 1). None when no group's capacity
    varies over the patches.
    """
    raw = getattr(ecospace, "habitat_capacity", None)
    if raw is None:
        return None
    raw = np.asarray(raw, dtype=float)
    cap = np.ones((n_rows, n_patches))
    k = min(raw.shape[0], n_rows - 1)
    cap[1 : k + 1] = raw[:k]
    peak = cap.max(axis=1, keepdims=True)
    cap = np.where(peak > 0, cap / np.where(peak > 0, peak, 1.0), 1.0)
    varied = any(not np.all(row == row[0]) for row in cap[1:])
    return cap if varied else None


def _capacity_overlap(cap, patch_share, n_patches):
    """Map-wide mean of c_prey * c_pred for every pair (EwE6 MeanBP)."""
    w = (
        np.asarray(patch_share, dtype=float)
        if patch_share is not None
        else np.full(n_patches, 1.0 / n_patches)
    )
    return (cap * w[np.newaxis, :]) @ cap.T


def _patch_link_factor(cap, overlap, patch_idx):
    """Base-flow factor of one patch: c_prey * c_pred / mean(c_prey * c_pred).

    EwE6 rescales each link's search rate so that map-wide base consumption,
    with prey and predator densities following their habitat, equals the
    Ecopath flow. In the closed-form kernel that is this factor on Q0.
    Pairs whose habitats do not overlap anywhere get 0.
    """
    c = cap[:, patch_idx]
    outer = np.outer(c, c)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(overlap > 0, outer / np.where(overlap > 0, overlap, 1.0), 0.0)


def _spread_over_patches(total, row, patch_share):
    """Split a group's total over the patches by their current share of it.

    A group that is absent everywhere is spread by patch area.
    """
    s = row.sum()
    share = row / s if s > 0 else patch_share
    return total * share


def _patch_stanza_pred_ratios(
    stanzas, sstate, stanza_idx, biomass_spatial, patch_share, capacity=None
):
    """``StanzaPred / baseStanzaPred`` of each stanza group, per patch.

    EwE's Ecospace splits a stanza group's map-wide search index over the cells
    by their share of the group (Walters et al. 2010). ``patch_share`` is the
    patch area fraction when the patch dynamics run on densities, else None.
    Rows of groups without stanzas are NaN, as in ``rsim_run``.
    """
    n_rows, n_patches = biomass_spatial.shape
    ratio = np.full((n_rows, n_patches), np.nan)
    base = np.asarray(stanzas.base_stanza_pred, dtype=float)
    area = (
        np.asarray(patch_share, dtype=float)
        if patch_share is not None
        else np.ones(n_patches)
    )
    for i in stanza_idx:
        if i < len(base) and base[i] > 0:
            row = biomass_spatial[i]
            s = row.sum()
            # the patch's base is its area share times its habitat capacity
            base_share = area * capacity[i] if capacity is not None else area
            share = row / s if s > 0 else base_share / base_share.sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio[i] = np.where(
                    base_share > 0,
                    sstate.stanza_pred[i] / base[i] * share / base_share,
                    0.0,
                )
    return ratio


def deriv_vector_spatial(
    state_spatial: np.ndarray,
    params: Dict,
    forcing: Dict,
    fishing: Dict,
    ecospace: EcospaceParams,
    environmental_drivers: Optional[EnvironmentalDrivers],
    t: float = 0.0,
    dt: float = 1.0 / 12.0,
    mpa_effort_mask: Optional[np.ndarray] = None,
    mpa_cap_mult: Optional[np.ndarray] = None,
    effort_multiplier: Optional[np.ndarray] = None,
    stanza_pred_ratio: Optional[np.ndarray] = None,
    rates_out: Optional[Dict[str, np.ndarray]] = None,
    include_diffusion: bool = True,
    _fast_capture: Optional[dict] = None,
) -> np.ndarray:
    """Calculate spatial derivative (local dynamics + movement).

    For each patch p:
        1. Calculate local Ecosim dynamics (production, predation, fishing, M0)
        2. Apply habitat capacity to the patch's base biomass and flows (always)
        3. Add spatial fluxes (migration/dispersal)

    Parameters
    ----------
    state_spatial : np.ndarray
        Spatial state [n_groups+1, n_patches]
        Index 0 = "Outside" (no dynamics)
        Index 1+ = Living and detritus groups
    params : dict
        Ecosim parameters (from RsimParams)
    forcing : dict
        Environmental forcing (from RsimForcing)
    fishing : dict
        Fishing forcing (from RsimFishing)
    ecospace : EcospaceParams
        Spatial parameters
    environmental_drivers : EnvironmentalDrivers, optional
        Time-varying environmental layers. Not evaluated here; the habitat
        capacity applies with or without them.
    t : float
        Simulation time (years)
    dt : float
        Timestep size (default: 1/12 year = 1 month)
    stanza_pred_ratio : np.ndarray, optional
        Per-patch ``StanzaPredRatio`` [n_groups+1, n_patches] for multi-stanza
        groups (NaN elsewhere); becomes ``forcing["StanzaPredRatio"]`` of each
        patch.
    rates_out : dict, optional
        Arrays [n_groups+1, n_patches] keyed like ``deriv_vector``'s ``rates``
        (e.g. ``"FoodGain"``, ``"LossPropToB"``); each patch writes its own
        column with its absolute flows.
    include_diffusion : bool
        Include diffusion in the movement flux (default). ``rsim_run_spatial``
        leaves it out when it diffuses implicitly after each RK4 step.
    _fast_capture : dict, optional
        Internal (``rsim_run_spatial``'s month): nothing is evaluated and
        None is returned. When the compiled derivative would run, the dict
        gets ``"call"``, its prepared :class:`~pypath.spatial.batched_fast.
        CellCall` (``call.run(state, out)`` gives what this function would
        put in its result before the movement flux, for any state), and
        ``"flux_zero"``, whether that flux would be all zeros; otherwise it
        is left empty.

    Returns
    -------
    np.ndarray
        Spatial derivative [n_groups+1, n_patches]
        deriv[g, p] = rate of change for group g in patch p

    Notes
    -----
    This function extends the standard Ecosim derivative to spatial grids.
    For each patch, the local Ecosim dynamics are calculated independently,
    then spatial fluxes (movement) are added to account for dispersal.

    The habitat capacity (``ecospace.habitat_capacity``) always applies, as
    EwE's Ecospace always uses HabCap. ``environmental_drivers`` no longer
    switches it on.
    """
    from pypath.ibm.base import SpatialContext
    from pypath.spatial.dispersal import (
        calculate_spatial_flux,
        spatial_flux_is_zero,
    )

    _n_groups = state_spatial.shape[0]
    n_patches = state_spatial.shape[1]

    # Initialize derivative
    deriv_spatial = np.zeros_like(state_spatial, dtype=float)

    # Each patch holds its share of the biomass, so it also holds that share
    # of the base biomass and base flows. The local dynamics are therefore
    # evaluated on densities, as in EwE Ecospace: biomass divided by the
    # patch's area fraction, with the whole-model Bbase/QQbase as the base
    # densities. The derivative is scaled back by the area fraction (#51).
    # IBM groups compute their own absolute rates, so they keep the old form.
    patch_share = _patch_area_fractions(ecospace, n_patches)
    _mediation_scale = None
    if params.get("ibm_groups"):
        logger.debug("IBM groups present: patch dynamics not density-scaled")
        # EwE mediation compares a mediator's density with its whole-model
        # base, so it still gets densities: biomass / the patch's area share
        if params.get("EweMediation") is not None:
            _mediation_scale = 1.0 / patch_share
        patch_share = None

    # Per-patch, per-fleet effort scaling. MPA closures and spatial effort
    # allocation both scale a fleet's effort in a patch, so they compose.
    if effort_multiplier is None:
        patch_effort_mask = mpa_effort_mask
    elif mpa_effort_mask is None:
        patch_effort_mask = effort_multiplier
    else:
        patch_effort_mask = mpa_effort_mask * effort_multiplier

    # A fleet mediator's effort. EwE's Ecospace passes the cell's predicted
    # effort, EffortSpace (the month's effort x the cell's share), when it
    # predicts effort, and 1 otherwise (cSpaceSolver.vb:516-528). PyPath's
    # counterpart of predicted effort is the spatial effort allocation: with
    # it each patch's own effort is used (ForcedEffort), without it 1.
    if effort_multiplier is None and params.get("EweMediation") is not None:
        forcing = dict(forcing)
        forcing["MediationEffort"] = np.ones_like(
            np.asarray(
                forcing.get("ForcedEffort", np.ones(params.get("NUM_GEARS", 0) + 1)),
                dtype=float,
            )
        )

    # EwE's relative primary production map: each patch's total nutrient is
    # the map-wide total times its value (cSpaceSolver.vb 570, 860), which
    # the kernel reads as the patch's nutrient forcing
    _nut_scale = params.get("_nut_scale_patches")

    def _patch_forcing(patch_idx):
        """Forcing of one patch: its own effort, stanza consumption index and
        relative primary production."""
        if (
            patch_effort_mask is None
            and stanza_pred_ratio is None
            and _nut_scale is None
        ):
            return forcing
        patch_forcing = forcing.copy()
        if _nut_scale is not None:
            patch_forcing["NutForcing"] = float(_nut_scale[patch_idx])
        if patch_effort_mask is not None:
            patch_effort = forcing["ForcedEffort"].copy()
            n_mask_fleets = patch_effort_mask.shape[1]
            patch_effort[1 : n_mask_fleets + 1] *= patch_effort_mask[patch_idx, :]
            patch_forcing["ForcedEffort"] = patch_effort
        if stanza_pred_ratio is not None:
            patch_forcing["StanzaPredRatio"] = stanza_pred_ratio[:, patch_idx]
        return patch_forcing

    def _store_rates(patch_idx, rates):
        """Write one patch's flows into its column of ``rates_out``."""
        if rates is None:
            return
        for key, out in rates_out.items():
            out[:, patch_idx] = rates[key]

    # Step 1: Calculate local dynamics for each patch
    # Pre-compute habitat capacity modifications if needed
    # Habitat capacity as EwE6 applies it (#58), always (B4): each patch's
    # base biomass is B * c and each link's base flow Q0 * c_prey * c_pred
    # over the map-wide mean of that product (EwE's MeanBP rescaling of the
    # search rates). Map-wide base flows stay Ecopath's, and a group's
    # per-capita rates no longer rise as its own habitat gets poorer.
    capacity = (
        _capacity_matrix(
            ecospace,
            mpa_cap_mult,
            len(params["B_BaseRef"]),
            n_patches,
            patch_share,
        )
        # EwE's base calibration (below) replaces this capacity scaling
        if "B_BaseRef" in params and params.get("_space_cal") is None
        else None
    )
    params_need_modification = capacity is not None

    # EwE's base calibration (rsim_run_spatial sets it): the same calibrated
    # parameters for every patch, and each patch's feeding efficiency (EatEff,
    # its habitat capacity, times any MPA capacity bonus)
    _space_cal = params.get("_space_cal")
    _eat_eff_patches = params.get("_eat_eff_patches")
    _saved_params = None
    if _space_cal is not None:
        _saved_params = {key: params.get(key, _MISSING) for key in _space_cal}
        params.update(_space_cal)
        params_need_modification = False
        if mpa_cap_mult is not None and _eat_eff_patches is not None:
            _eat_eff_patches = _eat_eff_patches.copy()
            _eat_eff_patches[1:] *= np.asarray(mpa_cap_mult, dtype=float)[np.newaxis, :]

    if params_need_modification:
        b_base_ref_original = np.asarray(params["B_BaseRef"], dtype=float)
        b_base_ref_patches = b_base_ref_original[:, np.newaxis] * capacity
        qq_base_original = params.get("QQbase")
        capacity_overlap = (
            _capacity_overlap(capacity, patch_share, n_patches)
            if qq_base_original is not None
            and np.shape(qq_base_original)[0] == len(b_base_ref_original)
            else None
        )

    def _patch_qq_base(patch_idx):
        """Base consumption matrix of one patch under habitat capacity."""
        return qq_base_original * _patch_link_factor(
            capacity, capacity_overlap, patch_idx
        )

    # Build SpatialContext for each IBM group
    ibm_groups = params.get("ibm_groups", {})
    ibm_spatial_contexts = {}
    if ibm_groups:
        ActiveLink = params.get("ActiveLink", None)
        n_state = state_spatial.shape[0]
        adjacency_matrix = ecospace.grid.adjacency_matrix

        for g_idx, _ibm in ibm_groups.items():
            # Use habitat preference for this group, or uniform if unavailable
            hab_idx = g_idx - 1  # Convert 1-based Ecosim index to 0-based
            if hab_idx < ecospace.habitat_preference.shape[0]:
                habitat_qual = ecospace.habitat_preference[hab_idx]
            else:
                habitat_qual = np.ones(n_patches)

            # Compute prey and predator densities using the diet matrix.
            # ActiveLink[prey, pred] is True when pred eats prey.
            if ActiveLink is not None:
                # Use cached masks if available (ActiveLink is static)
                cache_key = "_ibm_masks_%d" % g_idx
                cached = params.get(cache_key)
                if cached is not None:
                    prey_mask, pred_mask = cached
                else:
                    prey_mask = np.zeros(n_state, dtype=bool)
                    for prey in range(1, min(n_state, ActiveLink.shape[0])):
                        if g_idx < ActiveLink.shape[1] and ActiveLink[prey, g_idx]:
                            prey_mask[prey] = True
                    pred_mask = np.zeros(n_state, dtype=bool)
                    for pred in range(1, min(n_state, ActiveLink.shape[1])):
                        if g_idx < ActiveLink.shape[0] and ActiveLink[g_idx, pred]:
                            pred_mask[pred] = True
                    params[cache_key] = (prey_mask, pred_mask)

                food = (
                    state_spatial[prey_mask, :].sum(axis=0)
                    if prey_mask.any()
                    else np.zeros(n_patches)
                )
                pred = (
                    state_spatial[pred_mask, :].sum(axis=0)
                    if pred_mask.any()
                    else np.zeros(n_patches)
                )
            else:
                # Fallback: total living biomass (less informative but safe)
                food = state_spatial[1:, :].sum(axis=0)
                pred = state_spatial[1:, :].sum(axis=0)

            ibm_spatial_contexts[g_idx] = SpatialContext(
                adjacency=adjacency_matrix,
                habitat_quality=habitat_qual,
                food_density=food,
                predator_density=pred,
                n_patches=n_patches,
            )

    # Inject IBM spatial contexts into params for deriv_vector
    for g_idx, ctx in ibm_spatial_contexts.items():
        params["_ibm_spatial_context_%d" % g_idx] = ctx

    # EwE6 handling time: each patch's Hden column (updated in place)
    _hden_patches = params.get("_hden_patches")

    # EcospaceParams.detritus_pass_on reaches each patch's derivative; a value
    # the caller set (rsim_run_spatial does) is kept
    _pass_on_added = "_detritus_pass_on" not in params
    if _pass_on_added:
        params["_detritus_pass_on"] = bool(getattr(ecospace, "detritus_pass_on", False))

    # The loop writes each patch's values into the shared params dict. What
    # was there goes back afterwards and a key the caller did not have is
    # removed, so the dict comes back as it went in (a patch's _hden is a view
    # into its own Hden column). Each patch takes its values from arrays made
    # before the loop, so nothing needs restoring between patches.
    _per_patch_keys = ["_hden", "_eat_eff", "_mediation_density_scale"]
    if params_need_modification:
        _per_patch_keys += ["B_BaseRef", "Bbase", "QQbase"]
    _prior = {key: params.get(key, _MISSING) for key in _per_patch_keys}

    # rsim_run_spatial(n_jobs=...) puts its process pool here. Each worker
    # takes a chunk of patches: the columns it needs travel with the task and
    # the columns it advanced (Hden), with the derivatives and rates, come
    # back. IBM groups keep the serial loop (see _n_patch_workers).
    _pool = params.get("_patch_pool")
    if ibm_spatial_contexts:
        _pool = None
    _batched_ok = (
        USE_BATCHED_DERIV
        and patch_share is not None
        and not ibm_spatial_contexts
        and batch_supported(params, forcing, () if rates_out is None else rates_out)
    )
    try:
        if _fast_capture is not None and not _batched_ok:
            return None
        if _batched_ok:
            # All patches in one array computation, bit-identical to the
            # per-patch loop below (pypath.spatial.batched)
            _w = np.asarray(patch_share, dtype=float)
            _bb_p = _qq_p = None
            if params_need_modification:
                _bb_p = np.ascontiguousarray(b_base_ref_patches.T)
                if capacity_overlap is not None:
                    _qq_p = np.stack([_patch_qq_base(p) for p in range(n_patches)])
            _effort_p = None
            if patch_effort_mask is not None:
                _base_eff = np.asarray(forcing["ForcedEffort"], dtype=float)
                _effort_p = np.tile(_base_eff, (n_patches, 1))
                _n_mask_fleets = patch_effort_mask.shape[1]
                _effort_p[:, 1 : _n_mask_fleets + 1] *= patch_effort_mask
            _eat_gp = None
            if _space_cal is not None and _eat_eff_patches is not None:
                _eat_gp = _eat_eff_patches  # EwE's base calibration (G, P)
            if USE_FAST_BATCHED and fast_supported(params, _eat_gp):
                # The compiled loop (pypath.spatial.batched_fast), its patches
                # over n_jobs threads, on the run's own (groups x patches)
                # arrays: densities, area shares, Hden in place
                _ratio_gp = None
                if stanza_pred_ratio is not None:
                    _ratio_gp = stanza_pred_ratio
                elif forcing.get("StanzaPredRatio") is not None:
                    _ratio_gp = np.tile(
                        np.asarray(forcing["StanzaPredRatio"], dtype=float)[:, None],
                        (1, n_patches),
                    )
                if _fast_capture is not None:
                    _hden_ok = _hden_patches is None or (
                        isinstance(_hden_patches, np.ndarray)
                        and _hden_patches.dtype == np.float64
                        and _hden_patches.flags.c_contiguous
                    )
                    if _hden_ok:
                        _fast_capture["call"] = spatial_call(
                            state_spatial.shape,
                            patch_share,
                            params,
                            forcing,
                            fishing,
                            bbase=_bb_p,
                            qqbase=_qq_p,
                            hden=_hden_patches,
                            patch_effort=_effort_p,
                            stanza_ratio=_ratio_gp,
                            eat_eff=_eat_gp,
                            nut_forcing=_nut_scale,
                            rate_keys=() if rates_out is None else tuple(rates_out),
                            n_threads=1 if _pool is None else int(_pool[1]),
                        )
                        _fast_capture["flux_zero"] = spatial_flux_is_zero(
                            state_spatial.shape[0], ecospace, params, include_diffusion
                        )
                    return None
                deriv_spatial_fast(
                    state_spatial,
                    patch_share,
                    params,
                    forcing,
                    fishing,
                    deriv_out=deriv_spatial,
                    bbase=_bb_p,
                    qqbase=_qq_p,
                    hden=_hden_patches,
                    patch_effort=_effort_p,
                    stanza_ratio=_ratio_gp,
                    eat_eff=_eat_gp,
                    nut_forcing=_nut_scale,
                    rates_out=rates_out,
                    n_threads=1 if _pool is None else int(_pool[1]),
                )
            else:
                # NumPy's (pypath.spatial.batched), patch-major
                if _fast_capture is not None:
                    return None
                _dens = state_spatial.T / _w[:, None]
                _ratio_p = None
                if stanza_pred_ratio is not None:
                    _ratio_p = np.ascontiguousarray(np.asarray(stanza_pred_ratio).T)
                elif forcing.get("StanzaPredRatio") is not None:
                    _ratio_p = np.tile(
                        np.asarray(forcing["StanzaPredRatio"], dtype=float),
                        (n_patches, 1),
                    )
                _hden_p = None
                if _hden_patches is not None:
                    _hden_p = np.ascontiguousarray(_hden_patches.T)
                # each patch's EatEff, as the loop's params["_eat_eff"]
                _eat_p = None
                if _eat_gp is not None:
                    _eat_p = np.ascontiguousarray(np.asarray(_eat_gp, dtype=float).T)
                _d_p, _r_p = deriv_batched(
                    _dens,
                    params,
                    forcing,
                    fishing,
                    bbase=_bb_p,
                    qqbase=_qq_p,
                    hden=_hden_p,
                    patch_effort=_effort_p,
                    stanza_ratio=_ratio_p,
                    eat_eff=_eat_p,
                    nut_forcing=_nut_scale,
                    want_rates=rates_out is not None,
                )
                if _hden_p is not None and not params.get("_hden_frozen", False):
                    _hden_patches[:] = _hden_p.T
                deriv_spatial[:] = (_w[:, None] * _d_p).T
                if rates_out is not None:
                    for _key, _out in rates_out.items():
                        _out[:] = (_r_p[_key] * _w[:, None]).T
        elif _pool is not None:
            executor, n_jobs = _pool
            worker_params = {
                k: v for k, v in params.items() if k not in _NOT_FOR_WORKERS
            }
            _eat = (
                _eat_eff_patches
                if _space_cal is not None and _eat_eff_patches is not None
                else None
            )
            chunks = [c for c in np.array_split(np.arange(n_patches), n_jobs) if len(c)]
            futures = [
                executor.submit(
                    _patch_chunk_derivs,
                    state_spatial[:, ch],
                    worker_params,
                    [_patch_forcing(int(i)) for i in ch],
                    fishing,
                    t,
                    None if patch_share is None else patch_share[ch],
                    None if _hden_patches is None else _hden_patches[:, ch],
                    None if _eat is None else _eat[:, ch],
                    b_base_ref_patches[:, ch] if params_need_modification else None,
                    [_patch_qq_base(int(i)) for i in ch]
                    if params_need_modification and capacity_overlap is not None
                    else None,
                    rates_out is not None,
                )
                for ch in chunks
            ]
            for ch, future in zip(chunks, futures):
                d, h, rates_list = future.result()
                deriv_spatial[:, ch] = d
                if _hden_patches is not None:
                    _hden_patches[:, ch] = h
                for i, rates in zip(ch, rates_list):
                    _store_rates(int(i), rates)
        # Patches run one after another on this thread. The per-patch step is
        # Python (deriv_vector), so threads cannot run patches in parallel
        # under the GIL; a thread pool here only added overhead and was
        # removed after profiling (2026-11-17).
        _loop_start = n_patches if (_batched_ok or _pool is not None) else 0
        for patch_idx in range(_loop_start, n_patches):
            state_patch = state_spatial[:, patch_idx]
            patch_forcing = _patch_forcing(patch_idx)
            rates = {} if rates_out is not None else None
            if _hden_patches is not None:
                params["_hden"] = _hden_patches[:, patch_idx]  # a view
            if _space_cal is not None and _eat_eff_patches is not None:
                params["_eat_eff"] = _eat_eff_patches[:, patch_idx]
            if _mediation_scale is not None:
                params["_mediation_density_scale"] = _mediation_scale[patch_idx]

            if params_need_modification:
                modified = b_base_ref_patches[:, patch_idx]
                params["B_BaseRef"] = modified
                params["Bbase"] = modified
                if capacity_overlap is not None:
                    params["QQbase"] = _patch_qq_base(patch_idx)

            deriv_spatial[:, patch_idx] = _local_deriv(
                state_patch,
                params,
                patch_forcing,
                fishing,
                t,
                patch_share,
                patch_idx,
                rates=rates,
            )
            _store_rates(patch_idx, rates)
    finally:
        # Clean up injected spatial context keys
        for g_idx in ibm_spatial_contexts:
            params.pop("_ibm_spatial_context_%d" % g_idx, None)
        _restore_keys(params, _prior)
        if _pass_on_added:
            params.pop("_detritus_pass_on", None)
        if _saved_params is not None:
            _restore_keys(params, _saved_params)

    # Step 2: Add spatial fluxes (movement/dispersal)
    if spatial_flux_is_zero(
        state_spatial.shape[0], ecospace, params, include_diffusion
    ):
        # no flux to compute: adding 0.0 is adding the zero flux, bit for bit
        deriv_spatial += 0.0
    else:
        spatial_flux = calculate_spatial_flux(
            state_spatial, ecospace, params, t, include_diffusion=include_diffusion
        )

        # Add spatial fluxes to local dynamics
        deriv_spatial += spatial_flux

    return deriv_spatial


def _check_ecospace_rows(ecospace: EcospaceParams, n_groups: int) -> None:
    """Check that the Ecospace arrays have one row per Ecosim group.

    EcospaceParams rows are Ecosim groups 1..n_groups, fleets included: row
    g - 1 is group g (``dispersal.calculate_spatial_flux``), with no
    "Outside" row. Fewer rows would fail inside the run, so they raise.
    More rows are never read, so they only warn: callers that pad an extra
    row still run, but an "Outside" row 0 shifts every group by one.
    """
    rows = int(np.shape(ecospace.habitat_preference)[0])
    if rows == n_groups:
        return
    if rows < n_groups:
        raise ValueError(
            f"EcospaceParams has {rows} group rows but the scenario has "
            f"{n_groups} groups (living, detritus and fleets); row g - 1 must "
            "be Ecosim group g"
        )
    hint = (
        ' An "Outside" row 0 would shift every group by one.'
        if rows == n_groups + 1
        else ""
    )
    logger.warning(
        "EcospaceParams has %d group rows but the scenario has %d groups: "
        "row g - 1 is Ecosim group g, and rows past %d are not used.%s",
        rows,
        n_groups,
        n_groups,
        hint,
    )


# Explicit diffusion on a rook grid is stable for one RK4 step while
# 8 x rate x h <= 2.785 (the RK4 limit on the negative real axis); with
# h = 1/12 year that is about 4.2 per year per cell side, times RK4_STEPS.
_EXPLICIT_STABLE_RATE = 2.785 * 12 / 8


def _moving_rows(ecospace, params, n_groups, fast_mask):
    """Ecosim rows (1-based) that diffuse, with their rates.

    Groups with a positive dispersal rate, except IBM groups (they move
    themselves), groups with an external flux (explicit), and fast-equilibrium
    groups (their biomass is their local equilibrium at every step).
    """
    ibm_groups = params.get("ibm_groups", {}) or {}
    flux = ecospace.external_flux
    external = set(flux.group_indices) if flux is not None else set()
    moving = []
    for row in range(1, n_groups + 1):
        rate = float(ecospace.dispersal_rate[row - 1])
        if rate <= 0 or row in ibm_groups or (row - 1) in external:
            continue
        if fast_mask is not None and fast_mask[row]:
            continue
        moving.append((row, rate))
    return moving


def _warn_explicit_rates(moving, rk4_steps, names) -> None:
    """Name the groups too fast for explicit diffusion at this step size."""
    limit = _EXPLICIT_STABLE_RATE * rk4_steps
    fast = [(row, rate) for row, rate in moving if rate > limit]
    if not fast:
        return
    label = ", ".join(
        f"{names[row] if row < len(names) else f'group {row}'} ({rate:.3g}/yr)"
        for row, rate in fast
    )
    logger.warning(
        "Explicit diffusion (implicit_movement=False) is stable to about %.1f "
        "per year per cell side with %d RK4 step(s) a month; faster: %s. The "
        "run may oscillate or fail; implicit_movement=True is stable.",
        limit,
        rk4_steps,
        label,
    )


def _notes_on_a_grid(scenario) -> list:
    """Notes on what a run on a grid does differently from ``rsim_run`` with
    the same scenario; each is given as a warning too.

    ``rsim_run`` steps an IBM group once a month
    (``pypath.ibm.integration.step_ibm_groups_month``). A run on a grid
    still steps it inside the derivative: at every evaluation, in every
    patch. And with IBM groups the patches do not hold densities, so a
    forced biomass is not held there.
    """
    ibm_groups = getattr(scenario.params, "ibm_groups", None)
    if not ibm_groups:
        return []
    names = list(getattr(scenario.params, "spname", []))

    def _named(rows):
        return [str(names[g]).strip() if g < len(names) else str(g) for g in rows]

    notes = [
        f"The IBM groups {_named(sorted(ibm_groups))} are stepped at every "
        "evaluation of the derivative, in every patch, where rsim_run steps "
        "them once a month: on a grid their biomass is not rsim_run's, on a "
        "single patch either"
    ]
    forced = np.asarray(scenario.forcing.ForcedBio, dtype=float)
    held = [g for g in range(1, forced.shape[1]) if np.any(forced[:, g] > 0)]
    if held:
        notes.append(
            f"Biomass forcing of {_named(held)} is not held in a run on a grid "
            "with IBM groups: the forced value enters the derivative only, "
            "and the output is not the forced series"
        )
    for note in notes:
        warnings.warn(note, UserWarning, stacklevel=3)
    return notes


def _with_notes(output, notes):
    """The output with the run's notes in front of its own."""
    output.notes = list(notes) + list(getattr(output, "notes", None) or [])
    return output


def rsim_run_spatial(
    scenario: RsimScenario,
    method: str = "RK4",
    years: Optional[range] = None,
    ecospace: Optional[EcospaceParams] = None,
    environmental_drivers: Optional[EnvironmentalDrivers] = None,
    *,
    mpa: Optional["MPAConfig"] = None,
    spatial_fishing: Optional["SpatialFishing"] = None,
    initial_state_vector: Optional[np.ndarray] = None,
    store_state_vectors: bool = False,
    implicit_movement: bool = True,
    on_month: Optional[Callable[[int, int], Optional[bool]]] = None,
    n_jobs: int = 1,
    mp_context: Optional[str] = None,
) -> RsimOutput:
    """Run spatial Ecosim simulation.

    Wrapper for Ecosim that extends to spatial grids. The grid is the
    ``ecospace`` argument, else the scenario's own ``ecospace``; a scenario
    with neither is run as standard non-spatial Ecosim.

    Parameters
    ----------
    scenario : RsimScenario
        Simulation scenario (params, forcing, fishing, start state)
    method : str
        Integration method, in any case (default: 'RK4'). A run on a grid
        has RK4 only; without ``ecospace`` the name goes to ``rsim_run``.
        Currently only RK4 is implemented
    years : range, optional
        Years to simulate (default: use scenario years). As in ``rsim_run``
        it must start at ``scenario.start_year`` (the first ``len(years)``
        years are run), else ``ValueError``. Example: range(1, 101) for 100
        years of a scenario starting in year 1
    ecospace : EcospaceParams, optional
        Spatial parameters. Default: the scenario's own ``ecospace`` (an
        EwE database's Ecospace scenario, or one set by hand); when that is
        None too, standard non-spatial Ecosim is run
    environmental_drivers : EnvironmentalDrivers, optional
        Time-varying environmental layers. Not evaluated in the run; the
        habitat capacity (``ecospace.habitat_capacity``) applies with or
        without them (B4).
    mpa : MPAConfig, optional
        Marine protected areas; closes patches to some or all fleets
    spatial_fishing : SpatialFishing, optional
        How fleet effort is distributed across patches. Effort is redistributed
        relative to the grid mean, so total fleet effort is unchanged and
        "uniform" reproduces a run with no spatial fishing (except for EwE
        mediation shapes mediated by a fleet, which follow each patch's effort
        with an allocation and count the fleet at effort 1 without one).
    initial_state_vector : np.ndarray, optional
        Flattened initial coupled state vector with shape
        ``[(n_groups+1) * n_patches]``. If omitted, start biomass is
        distributed by patch area, so every patch starts at the same density.
    store_state_vectors : bool
        If True, stores per-timestep flattened state vectors as
        ``output.out_StateVector`` for coupled workflow diagnostics.
    implicit_movement : bool
        Diffuse implicitly (default): diffusion leaves the RK4 derivative and
        each dispersing group is moved by backward Euler after every RK4 step
        (``dispersal.implicit_diffusion_step``), which is stable at any rate.
        Advection and external fluxes stay in the derivative. Fast-
        equilibrium groups are not moved, as their biomass is set from their
        local equilibrium at every step (EwE rule). ``False`` keeps diffusion
        in the derivative, as before B3; it is stable only to about
        4.2 x RK4_STEPS per year per cell side on a rook grid.
    on_month : callable, optional
        Called as ``on_month(month, n_months)`` once per simulated month, on
        the calling thread, after that month's biomass is stored; ``month``
        counts from 1. Use it to report progress. Returning the bool True
        stops the run with ``RunCancelled`` (any other value, truthy or not,
        lets it go on), as in ``rsim_run``. Without ``ecospace`` it is passed
        to ``rsim_run``.
    n_jobs : int
        Worker processes for the patches' local dynamics. 1 (default) runs
        them one after another in this process. A larger number starts that
        many processes for the run, each taking a share of the patches at
        every derivative evaluation; -1 uses one per CPU this process may
        use. Never more than the number of patches. The results are the
        serial run's, bit for bit. It pays off on grids of a few hundred
        patches with 4 or more workers: the Black Sea test model (304
        patches, 3 years) ran 1.2 times faster with 2 workers, 2.3 with 4
        and 3.1 with 8, on a busy 28-core machine. The workers take a
        second or two to start, and every evaluation hands them the run's
        parameters, so a small grid or a short run gains nothing. Movement,
        stanzas and the month's bookkeeping stay in this process. With IBM
        groups, or without ``ecospace``, the run is serial whatever
        ``n_jobs`` says. In the workers warnings are ignored and numpy's
        default error handling applies: the caller's warning filters and
        ``np.seterr`` do not reach them.
    mp_context : str, optional
        The multiprocessing start method for the workers: "forkserver",
        "spawn" or "fork". None uses forkserver on Linux and spawn on macOS
        and Windows. Call from under ``if __name__ == "__main__":`` in a
        script, as these methods import the main module in each worker.
        Avoid "fork" in a program that runs threads.

    Returns
    -------
    RsimOutput
        Simulation results
        - out_Biomass: Total biomass (summed over patches) for compatibility
        - out_Biomass_spatial: Spatial biomass [n_months, n_groups+1, n_patches] (if spatial)
        - out_Biomass of a group with a forced biomass
          (``scenario.forcing.ForcedBio``): the forced series, as
          ``rsim_run``'s. Each patch holds its area share of it, the one
          density the derivative reads. Not held in a run with IBM groups
          (the run's notes say so)
        - annual_Biomass: each year's mean of the monthly totals, as
          ``rsim_run``'s
        - out_Catch, annual_Catch and out_Gear_Catch: not computed on a grid
          (zeros; open in docs/parity/deviations.md, row B5)
        - annual_Qlink and annual_QB: not computed on a grid (zeros)
        - crash_year and crashed_groups: ``rsim_run``'s rule, applied to
          the biomass summed over patches
        - Other outputs as per standard Ecosim

    Examples
    --------
    >>> # Non-spatial (standard Ecosim): a scenario that carries no grid
    >>> result = rsim_run_spatial(scenario)

    >>> # Spatial ECOSPACE
    >>> from pypath.spatial import EcospaceGrid, EcospaceParams
    >>> grid = EcospaceGrid.from_shapefile('grid.shp')
    >>> ecospace = EcospaceParams(grid, ...)
    >>> result = rsim_run_spatial(scenario, ecospace=ecospace)
    >>> spatial_biomass = result.out_Biomass_spatial  # [n_months, n_groups, n_patches]
    >>> total_biomass = result.out_Biomass  # [n_months, n_groups] (summed over patches)
    """
    context = mp_context_for(mp_context)  # refuses an unknown method
    if ecospace is None:
        ecospace = getattr(scenario, "ecospace", None)
    # biomass forcing of stanza groups cannot hold: dropped, with a warning
    # (as rsim_run)
    from pypath.core.ecosim import (
        _notes_on_unapplied_options,
        _without_stanza_forced_biomass,
    )

    scenario, run_notes = _without_stanza_forced_biomass(scenario)
    run_notes = run_notes + _notes_on_unapplied_options(scenario)
    run = dict(
        scenario=scenario,
        method=method,
        years=years,
        ecospace=ecospace,
        environmental_drivers=environmental_drivers,
        mpa=mpa,
        spatial_fishing=spatial_fishing,
        initial_state_vector=initial_state_vector,
        store_state_vectors=store_state_vectors,
        implicit_movement=implicit_movement,
        on_month=on_month,
    )
    if ecospace is None:
        resolve_n_jobs(n_jobs, 1)  # checked, though nothing runs in workers
        return _with_notes(_run_spatial(**run), run_notes)
    run_notes = run_notes + _notes_on_a_grid(scenario)
    n_workers = _n_patch_workers(scenario, ecospace, n_jobs)
    if n_workers == 1:
        return _with_notes(_run_spatial(**run), run_notes)

    pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=context)
    finished = False
    try:
        output = _run_spatial(**run, patch_pool=(pool, n_workers))
        finished = True
        return _with_notes(output, run_notes)
    except BrokenProcessPool as exc:
        raise BrokenProcessPool(
            "An Ecospace worker process died. It may have run out of memory, "
            "or failed to unpickle the model: a mediation class must be "
            "importable from a module, not defined in a notebook or in "
            "__main__. Try n_jobs=1."
        ) from exc
    finally:
        # After an error or a cancel the tasks in flight are not waited for.
        pool.shutdown(wait=finished, cancel_futures=True)


def _run_spatial(
    scenario,
    method,
    years,
    ecospace,
    environmental_drivers,
    *,
    mpa,
    spatial_fishing,
    initial_state_vector,
    store_state_vectors,
    implicit_movement,
    on_month,
    patch_pool=None,
) -> RsimOutput:
    """``rsim_run_spatial``'s run; ``patch_pool`` is ``(executor, n_workers)``."""
    # Backward compatibility: if no ecospace, use standard Ecosim
    if ecospace is None:
        from pypath.core.ecosim import rsim_run

        return rsim_run(scenario, method=method, years=years, on_month=on_month)

    # Import necessary functions
    from pypath.core.ecosim import (
        DELTA_T,
        STEPS_PER_YEAR,
        RunCancelled,
        _check_run_length,
        _check_run_years,
        rsim_run,
    )
    from pypath.spatial.ecospace_params import SpatialState

    # Validate method (named in any case, as rsim_run takes it)
    if not isinstance(method, str) or method.upper() != "RK4":
        raise ValueError(f"Only RK4 method implemented for spatial, got '{method}'")

    # Setup years range
    if years is None:
        # Default: simulate all years in forcing
        n_months = scenario.forcing.ForcedPrey.shape[0]
        n_years = n_months // STEPS_PER_YEAR
        years = range(scenario.start_year, scenario.start_year + n_years)
    else:
        _check_run_years(scenario, years)
        n_years = len(years)

    n_months = n_years * STEPS_PER_YEAR
    _check_run_length(scenario, n_months)

    # Setup spatial dimensions
    n_patches = ecospace.grid.n_patches
    n_groups = scenario.params.NUM_GROUPS
    _check_ecospace_rows(ecospace, n_groups)

    # Initialize spatial state from either a provided coupled state-vector
    # or uniform expansion of the scenario start biomass.
    initial_biomass = scenario.start_state.Biomass  # [n_groups+1]

    # Habitat capacity: EwE6 starts each cell at B * HabCap normalised to an
    # area-weighted mean of 1 (#58), whether or not drivers are given (B4).
    start_capacity = _capacity_matrix(
        ecospace,
        None,
        n_groups + 1,
        n_patches,
        _patch_area_fractions(ecospace, n_patches),
    )
    if initial_state_vector is None:
        # Each patch starts with its area share of every group, at the density
        # its habitat capacity sets (uniform density without capacity).
        biomass_spatial0 = (
            initial_biomass[:, np.newaxis]
            * _patch_area_fractions(ecospace, n_patches)[np.newaxis, :]
        )
        if start_capacity is not None:
            biomass_spatial0 = biomass_spatial0 * start_capacity
    else:
        state_vec = np.asarray(initial_state_vector, dtype=float).reshape(-1)
        expected_size = (n_groups + 1) * n_patches
        if state_vec.size != expected_size:
            raise ValueError(
                f"initial_state_vector length {state_vec.size} does not match expected {expected_size}"
            )
        if np.any(state_vec < 0):
            raise ValueError("initial_state_vector must be non-negative")
        biomass_spatial0 = state_vec.reshape(n_groups + 1, n_patches)

    # Multi-stanza groups: EwE's default Ecospace stanza model keeps one
    # map-wide age structure per species, advanced each month with the
    # map-averaged consumption and mortality (Walters et al. 2010; #52).
    # Like rsim_run, start it with SplitSetPred and give the patches their
    # share of the derived biomass.
    patch_w = _patch_area_fractions(ecospace, n_patches)
    density_form = not getattr(scenario.params, "ibm_groups", None)
    stanzas_obj = scenario.stanzas
    stanza_state = None
    stanza_idx = np.zeros(0, dtype=int)
    stanza_biomass = None
    if stanzas_obj is not None and getattr(stanzas_obj, "n_split", 0) > 0:
        problems = check_stanza_arrays(stanzas_obj, n_groups)
        if problems:
            logger.warning(
                "Multi-stanza arrays are incomplete; Ecospace runs without the "
                "stanza age structure: %s",
                "; ".join(problems),
            )
        else:
            from pypath.core.ecosim import _stanza_start_consistent

            stanza_state = RsimStanzaState.from_base(stanzas_obj, n_groups)
            stanza_idx = stanza_group_indices(stanzas_obj)
            total0 = biomass_spatial0.sum(axis=1)
            trial = total0.copy()
            split_set_pred(stanzas_obj, stanza_state, trial)
            if _stanza_start_consistent(
                stanza_idx, total0[stanza_idx], trial[stanza_idx], scenario.params
            ):
                biomass_spatial0 = biomass_spatial0.copy()
                for i in stanza_idx:
                    biomass_spatial0[i] = _spread_over_patches(
                        trial[i], biomass_spatial0[i], patch_w
                    )
                stanza_biomass = np.zeros((n_months + 1, n_groups + 1))
                stanza_biomass[0, stanza_idx] = trial[stanza_idx]
            else:
                stanza_state = None
                stanza_idx = np.zeros(0, dtype=int)

    state_spatial = SpatialState(Biomass=biomass_spatial0.copy())

    # Convert scenario to dictionary format for deriv function, with the key
    # names deriv_vector expects, as rsim_run in ecosim.py. What is left out
    # on purpose is said where it would stand.
    from pypath.core.ecosim import (
        _build_active_link_matrix,
        _build_link_matrix,
        _ewe_handling_setup,
        _frozen_hden,
        _handling_matrix,
        _overlap_settings,
    )

    params = scenario.params
    params_dict = {
        "NUM_GROUPS": params.NUM_GROUPS,
        "NUM_LIVING": params.NUM_LIVING,
        "NUM_DEAD": params.NUM_DEAD,
        "NUM_GEARS": params.NUM_GEARS,
        "PB": params.PBopt,
        "QB": params.FtimeQBOpt,
        "M0": params.MzeroMort,
        "Unassim": params.UnassimRespFrac,
        "ActiveLink": _build_active_link_matrix(params),
        "VV": _build_link_matrix(params, params.VV),
        "DD": _handling_matrix(params),
        "QQbase": _build_link_matrix(params, params.QQ),
        "Bbase": params.B_BaseRef,
        "B_BaseRef": params.B_BaseRef,
        "PP_type": params.PP_type,
        "NoIntegrate": params.NoIntegrate,
        "RK4_FAST_EQUILIBRIUM": getattr(params, "RK4_FAST_EQUILIBRIUM", True),
        # EwE arena for prey Ftime / vulnerability forcing, as rsim_run (D1)
        "PREY_FTIME_ARENA": getattr(params, "PREY_FTIME_ARENA", False),
        "MoPred": getattr(params, "MoPred", None),
        "DETRITUS_MO_UNSCALED": getattr(params, "DETRITUS_MO_UNSCALED", False),
        # EwE6 nutrient limitation of primary production (None = off)
        "NutBaseFreeProp": getattr(params, "NutBaseFreeProp", None),
        "UseVarPQ": getattr(params, "UseVarPQ", False),
        "VbK": getattr(params, "VbK", None),
        "AssimEff": getattr(params, "AssimEff", None),
        "SwitchPower": getattr(params, "SwitchPower", None),
        "FishFrom": getattr(params, "FishFrom", np.array([])),
        "FishTo": getattr(params, "FishTo", np.array([])),
        "FishQ": getattr(params, "FishQ", np.array([])),
        "DetFrac": params.DetFrac,
        "DetFrom": params.DetFrom,
        "DetTo": params.DetTo,
        # Same Rpath derivative terms as rsim_run: link-based detritus budget
        # and producers gaining through their link from group 0.
        "DetLinkFrom": params.DetFrom,
        "DetLinkTo": params.DetTo,
        "DetLinkFrac": params.DetFrac,
        # constant detritus import per unit area, as Ecosim's DetInFlow (A2).
        # EwE 6.7.144 Ecospace leaves it out (deviations.md, A2-space).
        "DetInput": getattr(params, "DetInput", None),
        # EwE6 detritus fate between pools (audit P7; None = Rpath links)
        "DetPassedProp": getattr(params, "DetPassedProp", None),
        "DetBA": getattr(params, "DetBA", None),
        # EwE6 migration of living groups, per unit area in each patch
        "Immigration": getattr(params, "Immigration", None),
        "Emig": getattr(params, "Emig", None),
        # EwE6 pred/prey mediation, from each patch's own densities
        "EweMediation": getattr(params, "EweMediation", None),
        # No "_mo_tot": EwE's Ecospace keeps mo in place of moTot, so
        # predation mortality stays additive and a negative mo is kept
        # (cSpaceSolver.vb 1009, 2861)
        "RpathPrimaryProduction": True,
    }
    # The options an Ecosim run hands its derivative beside these, each only
    # where it changes a result. Every scenario stores the overlap weights
    # and the handling switch, at values that change nothing, and the
    # all-patch kernel has no pooling (batched.batch_supported): handed over
    # all the same they would send every run to the patch-by-patch loop.
    _overlap = _overlap_settings(params)
    if any(
        _overlap[key] is not None and np.any(_overlap[key] != 0.0)
        for key in ("HandleSelf", "ScrambleSelf")
    ):
        for key in ("HandleSelf", "ScrambleSelf", "PredPredWeight", "PreyPreyWeight"):
            params_dict[key] = _overlap[key]
    _switch = _overlap["HandleSwitch"]
    if _switch is not None and not np.all(
        np.isin(_switch[params_dict["ActiveLink"]], (0.0, 1.0))
    ):
        # an exponent of 0 or 1 is the kernel's form without the switch
        params_dict["HandleSwitch"] = _switch
    for key in ("MetabolismModel", "MetabolicTemperature", "MetabolicBodyMass"):
        params_dict[key] = getattr(params, key, None)
    if patch_pool is not None:
        params_dict["_patch_pool"] = patch_pool
    # Prey switching normalises by the Ecosim base, not a patch's B * c
    from pypath.core.ecosim import _set_switch_weights

    _set_switch_weights(params_dict, switch_bbase=params.B_BaseRef)

    # EwE's Ecospace base calibration (B5, pypath.spatial.calibration): with a
    # habitat pattern, every group's base is B0 x BRatio and each link's
    # search and vulnerability rates are EwE's AdjustSpaceParsNew, mapped onto
    # the kernel; each patch's feeding efficiency is its habitat capacity
    # (EatEff), and the nutrient pool keeps Ecosim's map-wide base.
    # A capacity that changes by month (ecospace.monthly_capacity) needs the
    # calibrated form also on a uniform base map, where the calibration
    # leaves every parameter as it is.
    # EwE's relative primary production map (ecospace.relative_pp), divided
    # by its area-weighted mean: the patches' total nutrient, relative to the
    # map's. A map that is the same everywhere is no map.
    _relative_pp = getattr(ecospace, "relative_pp", None)
    if _relative_pp is not None:
        _relative_pp = np.asarray(_relative_pp, dtype=float)
        if np.all(_relative_pp == _relative_pp[0]):
            _relative_pp = None
    if _relative_pp is not None:
        if params_dict.get("NutBaseFreeProp") is None:
            raise ValueError(
                "relative_pp scales the nutrient that limits primary "
                "production, which only the EwE rule has: build the scenario "
                "with fast_group_rule='ewe' (NutBaseFreeProp), or leave the "
                "map out"
            )
        if not density_form:
            raise ValueError("relative_pp cannot be used in a run with IBM groups")
        params_dict["_nut_scale_patches"] = _relative_pp / float(
            np.sum(patch_w * _relative_pp) / np.sum(patch_w)
        )
    monthly_capacity = getattr(ecospace, "monthly_capacity", None)
    capacity_rows = []
    if monthly_capacity is not None:
        if not density_form:
            raise ValueError(
                "a monthly capacity cannot be used in a run with IBM groups"
            )
        capacity_rows = monthly_capacity.prepare(
            ecospace,
            n_months,
            n_groups=n_groups,
            stanza_rows=stanza_idx,
            names=list(getattr(scenario.params, "spname", [])),
        )
    _space_bratio = None
    if density_form and (start_capacity is not None or capacity_rows):
        _cap = _raw_capacity(ecospace, n_groups + 1, n_patches)
        if _cap is None and capacity_rows:
            # An MPA capacity bonus acts differently in the two forms (on a
            # uniform map it reshapes the pattern, in the calibrated form
            # it is a feeding efficiency), so bringing the calibrated form
            # in would change what the bonus does.
            if mpa is not None and any(
                float(getattr(zone, "capacity_bonus", 1.0)) != 1.0
                for zone in getattr(mpa, "zones", [])
            ):
                raise ValueError(
                    "a monthly capacity on a uniform base map cannot be combined "
                    "with an MPA capacity bonus: the bonus would act differently "
                    "than without the monthly capacity. Give habitat_capacity a "
                    "map that varies between patches (for instance the time "
                    "mean of the monthly capacity), or put the bonus into the "
                    "monthly capacity"
                )
            _cap = np.ones((n_groups + 1, n_patches))
        if _cap is not None:
            _cal = ewe_space_calibration(
                params_dict["B_BaseRef"],
                params_dict["QQbase"],
                params_dict["VV"],
                _cap,
                patch_w,
            )
            params_dict["_space_cal"] = {
                "B_BaseRef": _cal.bbase,
                "Bbase": _cal.bbase,
                "QQbase": _cal.qq,
                "VV": _cal.vv,
                "_nut_base": np.asarray(params_dict["B_BaseRef"], dtype=float),
            }
            params_dict["_eat_eff_patches"] = np.maximum(_cap, 1e-6)
            _space_bratio = _cal.bratio
    _eat_eff_base = _capacity_peak = None
    if capacity_rows:
        _eat_eff_base = params_dict["_eat_eff_patches"]
        _raw = np.asarray(ecospace.habitat_capacity, dtype=float)
        # the peak of each group's base map: EwE's one-time normalisation
        _capacity_peak = _raw[[r - 1 for r in capacity_rows]].max(axis=1)

    # Pre-compute sparse link arrays for the consumption kernel
    from pypath.core.link_array import ActiveLinkArray

    _links = ActiveLinkArray.from_bool_matrix(params_dict["ActiveLink"])
    params_dict["_link_prey"] = _links.prey
    params_dict["_link_pred"] = _links.pred

    # Include IBM groups in params dict for deriv_vector
    if hasattr(params, "ibm_groups"):
        params_dict["ibm_groups"] = params.ibm_groups

    # EwE6 handling time (D5) as rsim_run applies it, with each patch's own
    # Hden (deriv_vector_spatial hands every patch its column); the run starts
    # from CmCo / (CmCo + 1) and one derivative at the start state.
    _hden_start_pending = False
    _handling = _ewe_handling_setup(params, n_groups + 1)
    if _handling is not None:
        _hden0, _hden_start, _cmco_qb = _handling
        params_dict["_hden0"] = _hden0
        params_dict["_cmco_qb"] = _cmco_qb
        params_dict["_hden_patches"] = np.tile(_hden_start[:, None], (1, n_patches))
        _hden_start_pending = True
    # EwE6 DetritusOut: Ecosim's, shared by every patch (set in month 1)
    _det_out_pending = params_dict["DetPassedProp"] is not None
    # EwE 6.7.144's Ecospace passes no detritus between pools (cSpaceSolver.vb
    # 1519-1526); EcospaceParams.detritus_pass_on restores Ecosim's flow
    params_dict["_detritus_pass_on"] = bool(
        getattr(ecospace, "detritus_pass_on", False)
    )

    # Build fishing dict (constant across timesteps, same as rsim_run)
    fishing_dict = {
        "FishFrom": params.FishFrom,
        "FishThrough": params.FishThrough,
        "FishQ": params.FishQ,
        "FishingMort": np.zeros(n_groups + 1),
    }
    for i in range(1, len(params.FishFrom)):
        grp = int(params.FishFrom[i])
        if grp < n_groups + 1:
            fishing_dict["FishingMort"][grp] += params.FishQ[i]

    forcing = scenario.forcing
    fishing_obj = scenario.fishing

    # Storage for output (n_months + 1 rows: initial state + n_months of simulation)
    n_rows = n_months + 1
    out_Biomass_spatial = np.zeros((n_rows, n_groups + 1, n_patches), dtype=float)
    out_Biomass = np.zeros((n_rows, n_groups + 1), dtype=float)
    out_StateVector = (
        np.zeros((n_rows, (n_groups + 1) * n_patches), dtype=float)
        if store_state_vectors
        else None
    )

    # Initial conditions
    out_Biomass_spatial[0] = state_spatial.Biomass
    out_Biomass[0] = state_spatial.collapse_to_total()
    if out_StateVector is not None:
        out_StateVector[0] = state_spatial.Biomass.reshape(-1)

    # Time integration (RK4)
    current_biomass = state_spatial.Biomass.copy()

    rk4_steps = int(getattr(params, "RK4_STEPS", 4) or 1)
    fast_mask = _rk4_fast_mask(params_dict, n_groups + 1)
    use_fast = bool(np.any(fast_mask))
    SORWT = 0.5

    # B3: the groups that diffuse, implicitly after each RK4 step by default
    from pypath.spatial.dispersal import (
        diffusion_solver,
        movement_capacity,
    )

    moving_rows = _moving_rows(
        ecospace, params_dict, n_groups, fast_mask if use_fast else None
    )
    diffusion_lu: dict = {}  # this run's factorisations (not stored on the grid)
    # the groups whose movement follows a monthly capacity: the month's map
    # by group row, and that month's factorisations
    _month_rows: dict = {}
    _month_lu: dict = {}
    # the moving groups' diffusion solvers; without a monthly capacity the
    # same every month (rate, sub-step and capacity rows are the run's)
    _run_solvers = None
    # the compiled month's diffusion (built from the solvers it was made of)
    _diffusion_batch = _diffusion_src = None
    _n_jobs = 1 if patch_pool is None else int(patch_pool[1])
    _month_lu_index = None

    # EwE's NewMultiStanza model: each life stage's map-wide total is spread
    # by a population index per patch (pypath.spatial.stanza_space)
    stanza_space = None
    if (
        stanza_state is not None
        and density_form
        and getattr(ecospace, "new_multi_stanza", True)
    ):
        from pypath.spatial.stanza_space import StanzaSpaceIndex

        # the index carries diffusion only: a species with a stage moved by
        # an external flux or habitat-directed advection keeps its transport
        # under the patch-share rule
        _flux = ecospace.external_flux
        _flux_rows = (
            {g + 1 for g in _flux.group_indices} if _flux is not None else set()
        )
        _transported = {
            int(r)
            for r in stanza_idx
            if int(r) in _flux_rows
            or (
                ecospace.dispersal_rate[int(r) - 1] > 0
                and ecospace.advection_enabled[int(r) - 1]
                and ecospace.gravity_strength[int(r) - 1] > 0
            )
        }
        stanza_space = StanzaSpaceIndex.from_stanzas(
            stanzas_obj, patch_w, leave_out=_transported
        )
        if _transported:
            logger.info(
                "Stanza groups %s move by external flux or advection; their "
                "species keep the patch-share rule, not EwE's stanza index",
                sorted(_transported),
            )
        index_rates = dict(_moving_rows(ecospace, params_dict, n_groups, None))

        _index_solvers: dict = {}

        def _move_index(row, amounts):
            # the index moves like its stage group, over EwE's monthly step:
            # implicit_diffusion_step, with the row's solver of the run (its
            # rate, step and base capacity row do not change)
            rate = index_rates.get(row, 0.0)
            if rate <= 0:
                return amounts
            if row not in _index_solvers:
                _index_solvers[row] = diffusion_solver(
                    rate,
                    ecospace.grid,
                    ecospace.grid.adjacency_matrix,
                    DELTA_T,
                    cache=diffusion_lu,
                    capacity=movement_capacity(ecospace, row - 1),
                )
            lu = _index_solvers[row]
            amounts = np.asarray(amounts, dtype=float)
            return amounts.copy() if lu is None else lu.solve(amounts)

    # Water flows carrying chosen groups (ecospace.water_transport): checked
    # here, applied once a month after the local step and the diffusion.
    water_transport = getattr(ecospace, "water_transport", None)
    transport_rows = []
    if water_transport is not None:
        transport_rows = water_transport.prepare(
            ecospace,
            n_months,
            fast_rows=np.flatnonzero(fast_mask),
            stanza_rows=stanza_idx,
            ibm_rows=list(params_dict.get("ibm_groups", {}) or {}),
            names=list(getattr(scenario.params, "spname", [])),
            n_groups=n_groups,
        )

    if not implicit_movement:
        _warn_explicit_rates(
            moving_rows, rk4_steps, list(getattr(scenario.params, "spname", []))
        )

    # Ftime is static — snapshot once before the loop
    _ftime_snapshot = scenario.start_state.Ftime.copy()

    for month_idx in range(1, n_rows):
        t = month_idx * DELTA_T

        # Build per-timestep forcing dict (same structure as rsim_run)
        mi = month_idx - 1  # 0-based forcing index
        forcing_dict = {
            "Ftime": _ftime_snapshot,
            "ForcedBio": np.where(forcing.ForcedBio[mi] > 0, forcing.ForcedBio[mi], 0),
            "ForcedMigrate": forcing.ForcedMigrate[mi],
            "ForcedEffort": (
                fishing_obj.ForcedEffort[mi]
                if mi < len(fishing_obj.ForcedEffort)
                else np.ones(params.NUM_GEARS + 1)
            ),
        }
        # Forced biomass replaces the group's state before and after the
        # step, as in rsim_run (EwE6 setForcedBiomass). The derivative reads
        # a forced value as the group's density in every patch, so each patch
        # holds its area share of it. With IBM groups the patches are not
        # densities: the state is left alone, and the run's notes say so.
        _forced_rows = (
            np.nonzero(forcing_dict["ForcedBio"] > 0)[0] if density_form else ()
        )
        for _row in _forced_rows:
            current_biomass[_row] = forcing_dict["ForcedBio"][_row] * patch_w
        _forced_recs = getattr(forcing, "ForcedRecs", None)
        if _forced_recs is not None and mi < len(_forced_recs):
            forcing_dict["ForcedRecs"] = _forced_recs[mi]
        # Ecosim's nutrient forcing does not reach Ecospace: EwE's cell has
        # NutTot x its relative productivity less its biomass as free nutrient
        # (cSpaceSolver.vb 860), whatever Ecosim's NutForcing is.
        # Prey, production, search-rate, mortality and respiration forcing,
        # as in rsim_run (Ecospace used to drop them).
        for _key in (
            "ForcedPrey",
            "ForcedSearch",
            "ForcedMort",
            "ForcedActresp",
            "ForcedSearchLink",
            "ForcedVulLink",
            "ForcedImmig",
        ):
            _arr = getattr(forcing, _key, None)
            if _arr is not None and mi < len(_arr):
                forcing_dict[_key] = _arr[mi]
        if "ForcedSearch" in forcing_dict:
            forcing_dict["PP_forcing"] = forcing_dict["ForcedSearch"]
        # Forced fishing: a forced catch becomes a rate on the map-wide biomass
        from pypath.core.ecosim import _forced_fishing_rate

        _ff_rate, _ff_replace = _forced_fishing_rate(
            fishing_obj, mi // 12, current_biomass.sum(axis=1), params.NUM_GROUPS
        )
        if _ff_rate is not None:
            forcing_dict["ForcedF"] = _ff_rate
            forcing_dict["ForcedFReplace"] = _ff_replace

        # Stanza groups eat in proportion to their age structure's consumption
        # index, split over the patches by their share of the group. Held for
        # the month, as in rsim_run.
        _ratios = None
        if stanza_state is not None:
            _ratios = _patch_stanza_pred_ratios(
                stanzas_obj,
                stanza_state,
                stanza_idx,
                current_biomass,
                patch_w if density_form else None,
                capacity=(
                    None
                    if not density_form
                    else (
                        np.repeat(_space_bratio[:, None], n_patches, axis=1)
                        if _space_bratio is not None
                        else start_capacity
                    )
                ),
            )

        # Spatial effort allocation for this month, from the biomass at the
        # start of the step. Held constant across the RK4 stages, like the MPA
        # mask, so effort does not chase biomass within a single step.
        _effort_mult = None
        if spatial_fishing is not None:
            _effort_mult = effort_multipliers(
                spatial_fishing,
                n_patches,
                params.NUM_GEARS,
                biomass=current_biomass,
                grid=ecospace.grid,
                habitat_preference=ecospace.habitat_preference,
                month=month_idx - 1,
            )

        # MPA effort mask and capacity multiplier for this month
        _mpa_effort_mask = None
        _mpa_cap_mult = None
        if mpa is not None:
            _mpa_effort_mask = mpa.get_effort_mask(
                n_patches, params.NUM_GEARS, month_idx
            )
            _mpa_cap_mult = mpa.get_capacity_multipliers(n_patches, month_idx)

        if capacity_rows:
            # the month's capacity as each patch's feeding efficiency; the
            # other groups keep the base map's
            _eff = _eat_eff_base.copy()
            _eff[capacity_rows] = monthly_capacity.efficiency(
                month_idx - 1, _capacity_peak
            )
            params_dict["_eat_eff_patches"] = _eff
            # movement on the month's map, for the groups that asked for it
            _cap_index = monthly_capacity.month_index(month_idx - 1)
            _month_rows = monthly_capacity.movement_rows(month_idx - 1, _capacity_peak)
            params_dict["_movement_capacity"] = _month_rows
            if _cap_index != _month_lu_index:
                # one month's factorisations at a time: a long series would
                # otherwise keep one per group and month
                _month_lu, _month_lu_index = {}, _cap_index

        _month_kwargs = dict(
            mpa_effort_mask=_mpa_effort_mask,
            mpa_cap_mult=_mpa_cap_mult,
            effort_multiplier=_effort_mult,
            stanza_pred_ratio=_ratios,
        )

        def _f(state, t_eval, dt_eval, rates_out=None):
            return deriv_vector_spatial(
                state,
                params_dict,
                forcing_dict,
                fishing_dict,
                ecospace,
                environmental_drivers,
                t=t_eval,
                dt=dt_eval,
                rates_out=rates_out,
                include_diffusion=not implicit_movement,
                **_month_kwargs,
            )

        # RK4 in RK4_STEPS sub-steps per month, as rsim_run and Rpath do.
        # Fast-equilibrium groups follow EwE6's rk4 in every stage, patch by
        # patch (as integrate_rk4): their stage value is (1 - SorWt) * biomeq
        # + SorWt * B with biomeq from the stage's own gains and losses. In
        # the density form gains, losses and biomass all carry the patch
        # share, so the equilibrium per unit area is unchanged.
        hh = DELTA_T / rk4_steps

        # EwE6's stanza update reads the step's first and last stages
        # (STANZA_STAGE_RATES, as rsim_run): it needs their FoodGain and
        # LossPropToB too.
        use_stanza_stages = stanza_state is not None and bool(
            getattr(params, "STANZA_STAGE_RATES", False)
        )
        _stage_keys = ("TotGain", "TotLoss", "NetGain", "NetLoss")
        if use_stanza_stages:
            _stage_keys = _stage_keys + ("FoodGain", "LossPropToB")

        def _stage_rates():
            if not (use_fast or use_stanza_stages):
                return None
            # NetGain / NetLoss: EwE's fast-group biomeq, as integrate_rk4
            return {key: np.zeros((n_groups + 1, n_patches)) for key in _stage_keys}

        month_start_biomass = current_biomass.copy()
        # DetritusOut first (Ecosim's, from its own copy of the parameters;
        # the patches' Hden is not read), so that the start derivative below
        # can run batched: only its Hden step is kept, which DetritusOut
        # does not change
        if _det_out_pending:
            params_dict["_det_out"] = _ecosim_detritus_out(
                params_dict,
                forcing_dict,
                fishing_dict,
                initial_biomass,
                None if _handling is None else _hden_start,
            )
            _det_out_pending = False
        if _hden_start_pending:
            # EwE6 SetTimeSteps: one Derivt at the start state advances Hden.
            # (EwE's Ecospace start runs a second one, SetBiomassesEcospace's
            # Derivt, cEcoSpace.vb 3155; left out so a uniform map stays
            # Ecosim: it only changes the first months of handling groups.)
            _f(current_biomass, t, hh)
            _hden_start_pending = False
        # each moving group's diffusion solver for the month's sub-steps
        # (its rate, the sub-step and its capacity row do not change in it)
        _month_solvers = [] if _run_solvers is None else _run_solvers
        if implicit_movement and (_run_solvers is None or capacity_rows):
            _month_solvers = []
            for row, rate in moving_rows:
                _month_solvers.append(
                    (
                        row,
                        diffusion_solver(
                            rate,
                            ecospace.grid,
                            ecospace.grid.adjacency_matrix,
                            hh,
                            cache=_month_lu if row - 1 in _month_rows else diffusion_lu,
                            capacity=movement_capacity(ecospace, row - 1, _month_rows),
                        ),
                    )
                )
            if not capacity_rows:
                _run_solvers = _month_solvers
        first_stage = last_stage = None

        # The compiled month: when the compiled derivative runs and the
        # movement flux is zero, the RK4 stages call it directly with the
        # month's prepared inputs (deriv_vector_spatial's own, captured), and
        # the moving groups diffuse in one compiled call. The stage arithmetic
        # is the loop's below; only the diffusion differs, to round-off.
        _month_call = None
        if USE_FAST_MONTH and _month_hooks_intact():
            _cap: dict = {}
            _keys = _stage_keys if (use_fast or use_stanza_stages) else ()
            deriv_vector_spatial(
                current_biomass,
                params_dict,
                forcing_dict,
                fishing_dict,
                ecospace,
                environmental_drivers,
                t=t,
                dt=hh,
                rates_out={key: None for key in _keys} if _keys else None,
                include_diffusion=not implicit_movement,
                _fast_capture=_cap,
                **_month_kwargs,
            )
            if _cap.get("call") is not None and _cap.get("flux_zero"):
                _month_call = _cap["call"]
        if _month_call is not None:
            if implicit_movement and _diffusion_src is not _month_solvers:
                from pypath.spatial.diffusion_fast import DiffusionBatch

                _diffusion_batch = DiffusionBatch(_month_solvers, n_patches)
                _diffusion_src = _month_solvers
            _shape = current_biomass.shape

            def _k(state):
                out = np.empty(_shape)
                rates_arr = _month_call.run(state, out)
                out += 0.0  # the zero movement flux, as deriv_vector_spatial adds it
                return out, (_month_call.rates(rates_arr) if _keys else None)

            current_biomass = np.ascontiguousarray(current_biomass, dtype=float)
            for sub in range(rk4_steps):
                y0 = current_biomass
                k1, r1 = _k(y0)
                if sub == 0:
                    first_stage = r1
                y1 = y0 + k1 * hh / 2
                if use_fast:
                    y1[fast_mask] = _rk4_fast_equilibrium(r1, y0, y0, fast_mask, SORWT)
                k2, r2 = _k(y1)
                y2 = y0 + k2 * hh / 2
                if use_fast:
                    y2[fast_mask] = _rk4_fast_equilibrium(r2, y1, y0, fast_mask, SORWT)
                k3, r3 = _k(y2)
                y3 = y0 + k3 * hh
                if use_fast:
                    y3[fast_mask] = _rk4_fast_equilibrium(r3, y2, y0, fast_mask, SORWT)
                k4, r4 = _k(y3)
                last_stage = r4
                current_biomass = y0 + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                if use_fast:
                    current_biomass[fast_mask] = _rk4_fast_equilibrium(
                        r4, y3, y0, fast_mask, SORWT
                    )
                current_biomass = np.maximum(current_biomass, 0.0)
                if implicit_movement:
                    _diffusion_batch.apply(current_biomass, _n_jobs)
        for sub in range(rk4_steps if _month_call is None else 0):
            t_sub = t + sub * hh
            y0 = current_biomass
            r1 = _stage_rates()
            k1 = _f(y0, t_sub, hh, rates_out=r1)
            if sub == 0:
                first_stage = r1
            y1 = y0 + k1 * hh / 2
            if use_fast:
                y1[fast_mask] = _rk4_fast_equilibrium(r1, y0, y0, fast_mask, SORWT)
            r2 = _stage_rates()
            k2 = _f(y1, t_sub + hh / 2, hh, rates_out=r2)
            y2 = y0 + k2 * hh / 2
            if use_fast:
                y2[fast_mask] = _rk4_fast_equilibrium(r2, y1, y0, fast_mask, SORWT)
            r3 = _stage_rates()
            k3 = _f(y2, t_sub + hh / 2, hh, rates_out=r3)
            y3 = y0 + k3 * hh
            if use_fast:
                y3[fast_mask] = _rk4_fast_equilibrium(r3, y2, y0, fast_mask, SORWT)
            r4 = _stage_rates()
            k4 = _f(y3, t_sub + hh, hh, rates_out=r4)
            last_stage = r4

            # Update: y(t+dt) = y(t) + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
            current_biomass = y0 + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if use_fast:
                current_biomass[fast_mask] = _rk4_fast_equilibrium(
                    r4, y3, y0, fast_mask, SORWT
                )

            current_biomass = np.maximum(current_biomass, 0.0)

            # Diffusion over the same sub-step, by backward Euler (Lie split):
            # implicit_diffusion_step with each group's solver of the month
            if implicit_movement:
                _diffuse_rows(current_biomass, _month_solvers)

        # Prevent negative biomass
        current_biomass = np.maximum(current_biomass, 0.0)

        # The month's water movement, for the groups it carries
        for row in transport_rows:
            current_biomass[row] = water_transport.move(
                current_biomass[row], row - 1, month_idx - 1, DELTA_T, ecospace
            )

        for _row in _forced_rows:  # held after the step too
            current_biomass[_row] = forcing_dict["ForcedBio"][_row] * patch_w

        if stanza_state is not None:
            # Rpath SplitUpdate + SplitSetPred on the map-wide age structure,
            # with the rates rsim_run's RK4 uses: under the EwE rule growth
            # from the step's last stage and survival from its first, over
            # the start-of-month biomass; otherwise the end of the month.
            # With EwE's NewMultiStanza model the patches' rates are averaged
            # by the population index and each stage's new total is spread
            # by it; otherwise the sums over the patches give the age
            # structure biomass-weighted averages and each stage's total is
            # spread by the patches' current shares of it.
            total = current_biomass.sum(axis=1)
            if stanza_space is not None:
                # each patch's loss rates at the start of the month (EwE's
                # FlowoutRate, read before the step's solve)
                if use_stanza_stages:
                    start_loss = first_stage["LossPropToB"]
                else:
                    _start_rates = {"LossPropToB": np.zeros((n_groups + 1, n_patches))}
                    with _frozen_hden(params_dict):
                        _f(month_start_biomass, t, DELTA_T, rates_out=_start_rates)
                    start_loss = _start_rates["LossPropToB"]
                if not stanza_space.started:
                    stanza_space.start(month_start_biomass, start_loss)
                _map_sums = stanza_space.weighted_sums
            else:

                def _map_sums(b, fg, lo):
                    return b.sum(axis=1), fg.sum(axis=1), lo.sum(axis=1)

            if use_stanza_stages:
                b_map, fg_map, lo_map = _map_sums(
                    month_start_biomass,
                    last_stage["FoodGain"],
                    first_stage["LossPropToB"],
                )
            else:
                month_rates = {
                    key: np.zeros((n_groups + 1, n_patches))
                    for key in ("FoodGain", "LossPropToB")
                }
                with _frozen_hden(params_dict):
                    _f(current_biomass, t, DELTA_T, rates_out=month_rates)
                b_map, fg_map, lo_map = _map_sums(
                    current_biomass,
                    month_rates["FoodGain"],
                    month_rates["LossPropToB"],
                )
            split_update(
                stanzas_obj,
                stanza_state,
                b_map,
                fg_map,
                lo_map,
                forced_recs=forcing_dict.get("ForcedRecs"),
                month_index=mi,
            )
            split_set_pred(stanzas_obj, stanza_state, total)
            if stanza_space is not None:
                # EwE spreads by the index read before the step's solve, then
                # advances it from the start of the month
                current_biomass = stanza_space.distribute(total, current_biomass)
                stanza_space.advance(
                    month_start_biomass, start_loss, DELTA_T, move=_move_index
                )
            for i in stanza_idx:
                if stanza_space is None or int(i) not in stanza_space.index:
                    current_biomass[i] = _spread_over_patches(
                        total[i], current_biomass[i], patch_w
                    )
            stanza_biomass[month_idx, stanza_idx] = total[stanza_idx]

        # Store results
        out_Biomass_spatial[month_idx] = current_biomass
        out_Biomass[month_idx] = current_biomass.sum(axis=1)  # Sum over patches
        if out_StateVector is not None:
            out_StateVector[month_idx] = current_biomass.reshape(-1)

        # Last in the month, with its biomass stored: the caller may stop the
        # run here, between months (never inside one), as in rsim_run.
        if on_month is not None and on_month(month_idx, n_months) is True:
            raise RunCancelled(f"run cancelled after month {month_idx} of {n_months}")

    # Create output. Catch is not computed on a grid (deviation B5).
    from pypath.core.ecosim import RsimOutput, RsimState, _crash_floor, _first_crash

    annual_biomass = np.zeros((n_years, n_groups + 1))
    for yr in range(n_years):
        annual_biomass[yr] = np.mean(
            out_Biomass[yr * 12 + 1 : (yr + 1) * 12 + 1], axis=0
        )
    crash_year, crashed_groups = _first_crash(
        out_Biomass,
        _crash_floor(np.asarray(params.B_BaseRef, dtype=float)),
        params.NUM_LIVING,
        scenario.start_year,
    )

    # Create end state
    end_state = RsimState(
        Biomass=out_Biomass[-1],
        N=scenario.start_state.N,  # Placeholder
        Ftime=scenario.start_state.Ftime,  # Placeholder
    )

    # Create output object
    n_fish_links = getattr(params, "NumFishingLinks", 0)
    n_pred_prey = getattr(params, "NumPredPreyLinks", 0)
    output = RsimOutput(
        out_Biomass=out_Biomass,
        out_Catch=np.zeros_like(out_Biomass),
        out_Gear_Catch=np.zeros((n_rows, n_fish_links)),
        annual_Biomass=annual_biomass,
        annual_Catch=np.zeros((n_years, n_groups + 1)),
        annual_QB=np.zeros((n_years, n_groups + 1)),
        annual_Qlink=np.zeros((n_years, n_pred_prey)),
        stanza_biomass=stanza_biomass,
        end_state=end_state,
        crash_year=crash_year,
        crashed_groups=crashed_groups,
        pred=np.array([]),
        prey=np.array([]),
        Gear_Catch_sp=np.array([]),
        Gear_Catch_gear=np.array([]),
        Gear_Catch_disp=np.array([]),
        start_state=scenario.start_state,
        params=params_dict,
    )

    # Add spatial output as new attribute
    output.out_Biomass_spatial = out_Biomass_spatial
    output.state_vector_final = current_biomass.reshape(-1).copy()
    if out_StateVector is not None:
        output.out_StateVector = out_StateVector

    return output


# The functions the compiled month stands in for (see _run_spatial). A caller
# or test that replaces one of them (a spy, its own derivative) gets the
# Python month, which calls it, as ecosim_fast.python_hooks_intact does for
# Ecosim.
_MONTH_HOOKS = (
    "deriv_vector_spatial",
    "deriv_spatial_fast",
    "deriv_batched",
    "deriv_vector",
    "_diffuse_rows",
)
_DEFINED_MONTH_HOOKS = {name: globals()[name] for name in _MONTH_HOOKS}


def _month_hooks_intact() -> bool:
    """Whether this module's derivative and diffusion functions are its own."""
    g = globals()
    return all(g.get(name) is fn for name, fn in _DEFINED_MONTH_HOOKS.items())
