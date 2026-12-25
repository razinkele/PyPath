"""Ecological indicators: flow analysis and ecosystem summary metrics.

Provides Ulanowicz ascendency framework (TST, ascendency, capacity,
overhead, Finn cycling index) and ecosystem summary indicators (MTL catch,
Marine Trophic Index, Shannon diversity, Kempton Q, gross efficiency).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from pypath.core.ecopath import Rpath
    from pypath.core.ecosim import RsimOutput, RsimScenario

logger = logging.getLogger(__name__)


@dataclass
class FlowAnalysis:
    """Results of Ulanowicz flow analysis.

    Attributes
    ----------
    total_system_throughput : float
        Sum of all flows of the flow matrix, imports included (NetIndices'
        ``T..``); ascendency and capacity are computed from it. EwE's
        Statistics TST (consumption + exports + flows to detritus +
        respiration) is :attr:`SystemMaturityIndices.total_system_throughput`.
    ascendency : float
        System organization (bits x flow).
    capacity : float
        Development capacity (upper bound for ascendency).
    overhead : float
        Capacity - Ascendency (resilience reserve).
    relative_ascendency : float
        Ascendency / Capacity [0-1].
    finn_cycling_index : float
        Fraction of the total throughflow that is recycled [0-1] (Finn
        1976; NetIndices' FCI).
    transfer_efficiency : np.ndarray
        Per-trophic-level transfer efficiency array.
    total_throughflow : float
        Sum of the internal compartments' throughflows (NetIndices' TST),
        the denominator of the Finn cycling index.
    total_cycled_throughflow : float
        Throughflow that returns to the compartment it left (Finn 1976;
        NetIndices' TSTC): ``sum((N_jj - 1) / N_jj * T_j)``.
    total_straight_throughflow : float
        Throughflow that does not cycle: total throughflow - cycled
        throughflow (NetIndices' TSTS).
    finn_cycling_index_all_flows : float
        Cycled throughflow / total system throughput, imports included
        (NetIndices' FCIb).
    average_path_length : float
        Total throughflow / total imports (Finn 1976; NetIndices' APL);
        NaN without imports.
    node_cycled_throughflow : np.ndarray
        Each internal compartment's cycled throughflow; the entries sum to
        ``total_cycled_throughflow``, so each one's share is its cycling
        contribution.
    indirect_direct_ratio : float
        Realized indirect / direct flow: flows that pass at least one other
        compartment over flows that go straight, for the model's own imports
        (enaR's ``ID.F``, Borrett & Lau 2014; on indirect effects see Fath &
        Patten 1999). NaN without imports.
    indirect_direct_ratio_output : float
        The same ratio for a unit input to every compartment, output
        oriented: ``sum(N - I - G) / sum(G)`` with ``G`` the flows over the
        source's throughflow (enaR's ``ID.F.O``).
    indirect_direct_ratio_input : float
        The same for the input-oriented matrices, the flows over the
        destination's throughflow (enaR's ``ID.F.I``).
    integral_matrix_defined : bool
        Whether the output-oriented integral flow matrix ``(I - G)^-1``
        was computed. False when numpy could not invert ``I - G`` (exactly
        singular, as for internal flows that lose nothing, a closed loop):
        the cycled throughflow, each compartment's cycled throughflow and
        the Finn cycling indices then hold zeros that are not results, the
        straight throughflow equals the total throughflow, and all three
        indirect / direct ratios are NaN (``GP`` is similar to ``G``, so
        ``I - GP`` is singular too). True whenever there is nothing to
        invert (no internal compartment or no throughflow); a network
        without internal flows has ``G = 0`` and ``N = I``, so its zero
        cycling is real.

    Notes
    -----
    The cycling decomposition, the path length and the indirect / direct
    ratios assume a balanced (steady-state) network, where each
    compartment's inflow equals its outflow, as do NetIndices and enaR.
    For a matrix that is not balanced, every compartment's throughflow is
    taken as its outflow (column sum, sinks included), both for the
    output-oriented ``G`` and for the input-oriented ratio, which then
    divides each flow by the destination's outflow rather than its inflow;
    such values are not defined by the references.
    """

    total_system_throughput: float
    ascendency: float
    capacity: float
    overhead: float
    relative_ascendency: float
    finn_cycling_index: float
    transfer_efficiency: np.ndarray
    total_throughflow: float = 0.0
    total_cycled_throughflow: float = 0.0
    total_straight_throughflow: float = 0.0
    finn_cycling_index_all_flows: float = 0.0
    average_path_length: float = float("nan")
    node_cycled_throughflow: np.ndarray = field(default_factory=lambda: np.array([]))
    indirect_direct_ratio: float = float("nan")
    indirect_direct_ratio_output: float = float("nan")
    indirect_direct_ratio_input: float = float("nan")
    integral_matrix_defined: bool = True


def _group_array(rpath: Rpath, name: str, n: int) -> np.ndarray:
    """A per-group array of the model, zeros if it is missing or short."""
    values = np.asarray(getattr(rpath, name, np.zeros(0)), dtype=float)
    if values.size < n:
        return np.zeros(n)
    return np.nan_to_num(values[:n])


# Rpath fields with one entry per group, in model order
_PER_GROUP_FIELDS = (
    "Group",
    "type",
    "TL",
    "Biomass",
    "PB",
    "QB",
    "EE",
    "GE",
    "M0",
    "BA",
    "Unassim",
    "DetInput",
    "Immigration",
    "Emigration",
    "EmigRate",
    # one row per group; columns are the detritus pools or fleets
    "DetFate",
    "Landings",
    "Discards",
)


def _in_block_order(rpath: Rpath) -> Rpath:
    """The model with its groups in block order: living, detritus, fleets.

    The reorder is stable, so the living groups, the detritus pools and the
    fleets each keep their model order. The columns of ``DC`` (the living
    predators) and of ``DetFate``, ``Landings`` and ``Discards`` (the pools
    and fleets) follow that order already; only rows move, and ``DC``'s
    trailing Import row stays last. A model already in block order comes
    back unchanged (the same object).

    For results with no per-group axis (Finn's cycling index, transfer
    efficiency, the maturity indices); anything indexed by compartment would come back in block
    order, not the model's.
    """
    types = np.asarray(rpath.type, dtype=float)
    block = np.where(types < 2, 0, np.where(types == 2, 1, 2))
    perm = np.argsort(block, kind="stable")
    if np.array_equal(perm, np.arange(perm.size)):
        return rpath
    n = rpath.NUM_GROUPS
    changes = {}
    for name in _PER_GROUP_FIELDS:
        values = getattr(rpath, name, None)
        if values is None or np.shape(values)[:1] != (n,):
            continue  # a field the model leaves empty
        if hasattr(values, "iloc"):
            changes[name] = values.iloc[perm].reset_index(drop=True)
        else:
            changes[name] = np.asarray(values)[perm]
    dc = np.asarray(rpath.DC)
    changes["DC"] = np.vstack([dc[:n][perm], dc[n:]])
    return replace(rpath, **changes)


def _route_detritus(
    first_inflow: np.ndarray,
    eaten: np.ndarray,
    det_fate: np.ndarray,
    compat: str,
) -> np.ndarray:
    """Detritus passed between pools: ``passed[k, j]`` from pool k to pool j.

    Follows the routing the model was balanced with, so the pools' EE come
    out as the model reports them. EwE (``compat="ewe"``, see
    :func:`pypath.core.ecopath.ewe_detritus_fate`) takes the pools in order
    and passes a pool's whole surplus, including what earlier pools passed
    to it; the share a pool keeps is accumulation, not a flow. Rpath passes
    only the first-stage surplus, and a pool's share to itself is a flow
    from the pool to itself.

    ``first_inflow`` includes detritus import: the surplus is computed from
    everything that enters a pool.
    """
    n_dead = len(first_inflow)
    passed = np.zeros((n_dead, n_dead))
    if compat == "ewe":
        inflow = first_inflow.copy()
        for k in range(n_dead):
            surplus = inflow[k] - eaten[k]
            if surplus > 0:
                for j in range(n_dead):
                    if j != k:
                        passed[k, j] = surplus * det_fate[k, j]
                        inflow[j] += passed[k, j]
    else:
        unused = np.maximum(0.0, first_inflow - eaten)
        passed = unused[:, np.newaxis] * det_fate
    return passed


def _build_flow_matrix(rpath: Rpath) -> tuple[np.ndarray, int]:
    """Build extended flow matrix from balanced Ecopath model.

    Returns the flow matrix T and the number of internal compartments.
    T has the internal compartments (living + detritus) and Ulanowicz's
    three boundary nodes: a respiration sink row, an export sink row and
    an import column.

    Flows, ``T[destination, source]``:

    * consumption, ``DC[prey, pred] * Q[pred]``; where a diet's internal
      fractions sum above 1, the excess intake goes to export (logged
      beyond single-precision rounding);
    * a living group's deaths and egestion, ``M0 B + Unassim Q``, to the
      detritus pools in its ``DetFate`` fractions;
    * discards, from the group to the detritus pools in the fractions of
      the fleet's ``DetFate`` row; landings to export;
    * a group or fleet with no detritus fate at all exports its detritus
      (logged), as ``rpath()`` and EwE's Ecopath do, so the pools' inflows
      still match the model's balance;
    * detritus a pool passes on to other pools (the routing of the
      model's ``compat``, see :func:`_route_detritus`);
    * respiration, ``(1 - Unassim) Q - P``, to the respiration sink;
    * to the export sink: landings, emigration (``Emigration`` plus
      ``EmigRate B``), positive biomass accumulation, the share of a
      group's deaths, egestion or discards its fate leaves unrouted, and a
      detritus pool's remainder (inflow, import included, less what is
      eaten and passed on: its export, catch and accumulation).

    From the import column: a producer's production ``PB B`` (a producer
    without a Q/B has no respiration, so this is net primary production), the
    share of a consumer's consumption its diet does not take from internal
    groups (the diet's import row and any shortfall of the column below 1),
    immigration, negative biomass accumulation and detritus import
    (``DetInput``). A producer given a Q/B, whose egestion Ecopath sends to
    detritus, imports what it sends out instead of ``PB B``: production,
    egestion and any positive respiration (its consumption when
    ``(1 - Unassim) Q >= P``). Every compartment of a balanced model then
    balances, unless a flow comes out negative (below).

    Flows that come out negative (``M0 < 0`` where EE > 1, negative
    respiration, a pool eaten beyond its inflow, a diet column summing
    above 1) are left out and logged.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model.

    Returns
    -------
    T : np.ndarray
        Flow matrix of shape (n_internal + 3, n_internal + 3).
        Rows/cols 0..n_internal-1 are internal compartments.
        Row n_internal is the respiration sink.
        Row n_internal+1 is the export sink.
        Column n_internal+2 is the import source.
    n_internal : int
        Number of internal compartments (living + dead groups).

    Raises
    ------
    ValueError
        If the groups are not in block order (living groups, then
        detritus, then fleets), the layout the diet columns and the matrix
        share; Ecosim refuses such models too.
    """
    n_living = rpath.NUM_LIVING
    n_dead = rpath.NUM_DEAD
    n_internal = n_living + n_dead
    types = np.asarray(rpath.type, dtype=float)
    if not (
        np.all(types[:n_living] < 2)
        and np.all(types[n_living:n_internal] == 2)
        and np.all(types[n_internal:] == 3)
    ):
        raise ValueError(
            "Flow analysis needs the groups in block order: living groups, "
            "then detritus, then fleets"
        )
    # +3 for the respiration sink, the export sink and the import source
    n_total = n_internal + 3
    resp_idx = n_internal
    export_idx = n_internal + 1
    import_idx = n_internal + 2
    dead = np.arange(n_living, n_internal)

    T = np.zeros((n_total, n_total))
    negative: list[str] = []
    unrouted: list[str] = []
    over: list[str] = []

    biomass = np.nan_to_num(np.asarray(rpath.Biomass[:n_internal], dtype=float))
    qb = np.nan_to_num(np.asarray(rpath.QB[:n_internal], dtype=float))
    pb = np.nan_to_num(np.asarray(rpath.PB[:n_internal], dtype=float))
    consumption = np.where((qb > 0) & (biomass > 0), qb * biomass, 0.0)
    det_fate = np.nan_to_num(np.asarray(rpath.DetFate, dtype=float))
    fleets = np.where(types == 3)[0]
    landings = np.nan_to_num(np.asarray(rpath.Landings, dtype=float))
    discards = np.nan_to_num(np.asarray(rpath.Discards, dtype=float))

    # Below this a negative flow is rounding (fates summing to 1 plus an
    # ulp, a surplus passed on in split fractions), not an unbalanced model
    tol = 1e-9 * max(1.0, float(consumption.sum() + np.sum(pb * biomass)))

    def _add(dest: int, src: int, flow: float, what: str) -> None:
        if flow > 0:
            T[dest, src] += flow
        elif flow < -tol:
            negative.append(f"{what} of {rpath.Group[src]}")

    # Internal flows: consumption
    # T[pred_idx, prey_idx] = DC[prey, pred] * QB[pred] * B[pred]
    # Rpath arrays are 0-based over NUM_GROUPS, and DC has one column per
    # living predator, so T and rpath share the same index for internal groups.
    # DC's trailing Import row is past n_internal: imports are added below.
    diet = np.nan_to_num(np.asarray(rpath.DC, dtype=float))
    for pred in range(n_living):
        if consumption[pred] <= 0:
            continue
        for prey in range(n_internal):
            dc_frac = diet[prey, pred]
            if dc_frac > 0:
                T[pred, prey] = dc_frac * consumption[pred]

    def _fate(src: int) -> np.ndarray:
        """The source's DetFate row. A row that is all zero (EcoBase imports
        and new models can leave detritus fate empty) sends nothing to the
        pools, so the source's detritus is exported, as in rpath()'s balance
        and EwE's Ecopath; the source is logged."""
        fate = det_fate[src, :n_dead] if src < len(det_fate) else np.zeros(n_dead)
        if n_dead > 0 and fate.sum() == 0:
            if str(rpath.Group[src]) not in unrouted:
                unrouted.append(str(rpath.Group[src]))
        return fate

    # Living groups: deaths and egestion to detritus by DetFate, as rpath()
    # counts them (M0 B + Unassim Q), the unrouted share to export
    m0 = _group_array(rpath, "M0", n_internal)
    unassim = _group_array(rpath, "Unassim", n_internal)
    first_inflow = np.zeros(n_dead)
    for i in range(n_living):
        loss = m0[i] * biomass[i] + unassim[i] * consumption[i]
        if loss < 0:
            if loss < -tol:
                negative.append(f"flow to detritus of {rpath.Group[i]}")
            continue
        fate = _fate(i)
        for k in range(n_dead):
            _add(dead[k], i, loss * fate[k], "flow to detritus")
            first_inflow[k] += max(loss * fate[k], 0.0)
        _add(export_idx, i, loss * (1.0 - fate.sum()), "unrouted detritus")

    # Catch: landings to export; discards to detritus by the fleet's DetFate
    # row (the unrouted share to export). Landings/Discards are
    # (NUM_GROUPS, NUM_GEARS), one column per fleet in group order.
    for i in range(n_living):
        _add(export_idx, i, float(np.sum(landings[i, :])), "landings")
        for f_col in range(discards.shape[1]):
            d = discards[i, f_col]
            if d == 0:
                continue
            fate = _fate(fleets[f_col]) if f_col < len(fleets) else np.zeros(n_dead)
            for k in range(n_dead):
                _add(dead[k], i, d * fate[k], "discards")
                first_inflow[k] += max(d * fate[k], 0.0)
            _add(export_idx, i, d * (1.0 - fate.sum()), "unrouted discards")

    # Respiration of consumers
    for i in range(n_living):
        if consumption[i] > 0:
            resp = (1.0 - unassim[i]) * consumption[i] - pb[i] * biomass[i]
            _add(resp_idx, i, resp, "respiration")

    # Emigration and positive biomass accumulation to export (negative
    # biomass accumulation is an import, not in this matrix)
    emigration = _group_array(rpath, "Emigration", n_internal)
    emig_rate = _group_array(rpath, "EmigRate", n_internal)
    ba = _group_array(rpath, "BA", n_internal)
    for i in range(n_living):
        _add(export_idx, i, emigration[i] + emig_rate[i] * biomass[i], "emigration")
        if ba[i] > 0:
            T[export_idx, i] += ba[i]

    # Detritus: passed between pools, the remainder to export
    if n_dead > 0:
        first_inflow += _group_array(rpath, "DetInput", n_internal)[dead]
        eaten = np.array([T[:n_living, d].sum() for d in dead])
        passed = _route_detritus(
            first_inflow,
            eaten,
            det_fate[dead, :n_dead],
            getattr(rpath, "compat", "rpath"),
        )
        for k in range(n_dead):
            for j in range(n_dead):
                if passed[k, j] > 0:
                    T[dead[j], dead[k]] += passed[k, j]
        inflow = first_inflow + passed.sum(axis=0)
        for k in range(n_dead):
            _add(
                export_idx,
                dead[k],
                inflow[k] - eaten[k] - passed[k, :].sum(),
                "detritus remainder",
            )

    # Imports
    def _import(dest: int, flow: float, what: str) -> None:
        if flow > 0:
            T[dest, import_idx] += flow
        elif flow < -tol:
            negative.append(f"{what} of {rpath.Group[dest]}")

    immigration = _group_array(rpath, "Immigration", n_internal)
    for i in range(n_living):
        if types[i] == 1 and consumption[i] <= 0:
            _import(i, pb[i] * biomass[i], "primary production")
        elif consumption[i] > 0:
            inflow_needed = consumption[i]
            if types[i] == 1:
                # A producer given a Q/B: rpath() sends B QB Unassim of it
                # to detritus and the matrix gives it respiration when that
                # is positive, so it imports what it sends out: production,
                # egestion and respiration (Q when (1 - Unassim) Q >= P)
                production = pb[i] * biomass[i]
                egestion = unassim[i] * consumption[i]
                inflow_needed = (
                    production
                    + egestion
                    + max(consumption[i] - egestion - production, 0.0)
                )
            # What the internal diet does not cover comes from the import;
            # an internal diet above 1 (EwE stores diets in single
            # precision, so by up to ~3e-8) leaves the excess as export
            gap = inflow_needed - float(np.sum(T[i, :n_internal]))
            if gap > 0:
                T[i, import_idx] += gap
            elif gap < 0:
                T[export_idx, i] += -gap
                if -gap > 1e-6 * consumption[i]:
                    over.append(str(rpath.Group[i]))
        _import(i, immigration[i], "immigration")
        if ba[i] < 0:
            T[i, import_idx] += -ba[i]
    if n_dead > 0:
        det_input = _group_array(rpath, "DetInput", n_internal)
        for d in dead:
            _import(d, det_input[d], "detritus import")

    if over:
        logger.warning(
            "Diet of %s takes more than its consumption from internal groups; "
            "the flow matrix exports the excess",
            ", ".join(over),
        )
    if unrouted:
        logger.warning(
            "No detritus fate for %s: their detritus is exported, as in "
            "the model's balance",
            ", ".join(unrouted),
        )
    if negative:
        logger.warning(
            "Flow matrix leaves out negative flows (unbalanced model?): %s",
            "; ".join(negative),
        )

    return T, n_internal


def flow_analysis(rpath: Rpath) -> FlowAnalysis:
    """Compute Ulanowicz flow analysis for a balanced Ecopath model.

    Builds the model's flow matrix and computes the indices from it;
    transfer efficiency comes from the model's trophic levels and diets.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model with computed trophic levels.

    Returns
    -------
    FlowAnalysis
        TST, ascendency, capacity, overhead, relative ascendency,
        Finn cycling index, and per-level transfer efficiency.
    """
    T, n_internal = _build_flow_matrix(rpath)
    result = flow_analysis_from_matrix(T, n_internal)
    if result.total_system_throughput == 0:
        return result
    return replace(result, transfer_efficiency=_transfer_efficiency_from_rpath(rpath))


def flow_analysis_from_matrix(T: np.ndarray, n_internal: int) -> FlowAnalysis:
    """Compute Ulanowicz flow indices from a flow matrix.


    Parameters
    ----------
    T : np.ndarray
        Square flow matrix, ``T[destination, source]`` (the orientation of
        NetIndices' ``Tij``). Rows and columns ``0..n_internal-1`` are the
        internal compartments; the remaining rows and columns are boundary
        nodes (sinks as rows, imports as columns). How boundary flows are
        split into nodes changes ascendency and overhead.
    n_internal : int
        Number of internal compartments.

    Returns
    -------
    FlowAnalysis
        TST (the sum of all entries of ``T``, NetIndices' ``T..``),
        ascendency, capacity, overhead, relative ascendency (all in
        bits x flow, log base 2), the total throughflow, the cycling
        decomposition (Finn cycling index on the throughflow and on all
        flows, cycled and straight throughflow, each compartment's cycled
        throughflow), the average path length and the three indirect /
        direct flow ratios. ``transfer_efficiency`` is empty: it needs
        trophic levels, which a matrix does not carry.

    Raises
    ------
    ValueError
        If ``T`` is not square, has negative entries, or ``n_internal`` is
        outside ``0..T.shape[0]``.
    """
    T = np.asarray(T, dtype=float)
    if T.ndim != 2 or T.shape[0] != T.shape[1]:
        raise ValueError(f"T must be a square matrix, got shape {T.shape}")
    if not 0 <= n_internal <= T.shape[0]:
        raise ValueError(
            f"n_internal must be between 0 and {T.shape[0]}, got {n_internal}"
        )
    if np.any(T < 0):
        raise ValueError("T must not contain negative flows")
    n_total = T.shape[0]

    # Total System Throughput
    tst = np.sum(T)

    if tst == 0:
        return FlowAnalysis(
            total_system_throughput=0.0,
            ascendency=0.0,
            capacity=0.0,
            overhead=0.0,
            relative_ascendency=0.0,
            finn_cycling_index=0.0,
            transfer_efficiency=np.array([]),
            node_cycled_throughflow=np.zeros(n_internal),
        )

    # Marginal totals (T[receiver, sender] convention)
    t_row = np.sum(T, axis=1)  # row sums: total inflow to each destination
    t_col = np.sum(T, axis=0)  # col sums: total outflow from each source

    # Ascendency: A = Σ T[i,j] * log2(T[i,j] * TST / (T_in[i] * T_out[j]))
    # T_in[i] = t_row[i], T_out[j] = t_col[j]
    ascendency = 0.0
    for i in range(n_total):
        for j in range(n_total):
            if T[i, j] > 0 and t_row[i] > 0 and t_col[j] > 0:
                ascendency += T[i, j] * np.log2(T[i, j] * tst / (t_row[i] * t_col[j]))

    # Capacity: C = -Σ T[i,j] * log2(T[i,j] / TST)
    capacity = 0.0
    for i in range(n_total):
        for j in range(n_total):
            if T[i, j] > 0:
                capacity -= T[i, j] * np.log2(T[i, j] / tst)

    overhead = capacity - ascendency
    relative_ascendency = ascendency / capacity if capacity > 0 else 0.0

    total_throughflow = float(np.sum(T[:, :n_internal]))
    # One inverse of I - G serves the cycling indices and the ratios
    throughflow, G, GP, N = _output_leontief(T, n_internal)
    node_cycled = _cycled_from(throughflow, N)
    cycled = _sum_in_order(node_cycled)
    ratios = _indirect_direct_ratios(T, n_internal, G, GP, N)

    return FlowAnalysis(
        total_system_throughput=tst,
        ascendency=ascendency,
        capacity=capacity,
        overhead=overhead,
        relative_ascendency=relative_ascendency,
        finn_cycling_index=_finn_from_cycled(T, n_internal, node_cycled),
        transfer_efficiency=np.array([]),
        total_throughflow=total_throughflow,
        total_cycled_throughflow=cycled,
        total_straight_throughflow=total_throughflow - cycled,
        finn_cycling_index_all_flows=cycled / tst,
        average_path_length=_average_path_length(T, n_internal),
        node_cycled_throughflow=node_cycled,
        indirect_direct_ratio=ratios[0],
        indirect_direct_ratio_output=ratios[1],
        indirect_direct_ratio_input=ratios[2],
        integral_matrix_defined=N is not None or not np.any(throughflow > 0),
    )


def _leontief(G: np.ndarray) -> np.ndarray | None:
    """``(I - G)^-1``, or None if ``I - G`` is singular."""
    try:
        return np.linalg.inv(np.eye(G.shape[0]) - G)
    except np.linalg.LinAlgError:
        return None


def _flow_intensities(
    T: np.ndarray, n_internal: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Throughflow and the direct flow intensities of the internal flows.

    Returns ``(throughflow, G, GP)``: ``G[i, j] = T[i, j] / throughflow[j]``
    (output oriented, share of the source's throughflow) and
    ``GP[i, j] = T[i, j] / throughflow[i]`` (input oriented, share of the
    destination's). A compartment without throughflow gives zeros.
    """
    T_int = T[:n_internal, :n_internal]
    # At steady state inflow = outflow; the outflow (column sums, sinks
    # included) is the throughflow, as in Finn (1976)
    throughflow = np.sum(T[:, :n_internal], axis=0)
    active = throughflow > 0
    G = np.zeros((n_internal, n_internal))
    GP = np.zeros((n_internal, n_internal))
    G[:, active] = T_int[:, active] / throughflow[active]
    GP[active, :] = T_int[active, :] / throughflow[active, None]
    return throughflow, G, GP


def _cycled_from(throughflow: np.ndarray, N: np.ndarray | None) -> np.ndarray:
    """Each compartment's cycled throughflow, ``(N_jj - 1) / N_jj * T_j``.

    Following Finn (1976): with ``N = (I - G)^-1`` the output-oriented
    integral flow matrix, ``1 / N_jj`` is the share of compartment ``j``'s
    throughflow that passes it only once. Zeros if ``N`` is None (singular).
    """
    cycled = np.zeros(throughflow.shape[0])
    if N is None:
        return cycled
    d = np.diag(N)
    ok = (d > 0) & (throughflow > 0)
    cycled[ok] = throughflow[ok] - throughflow[ok] / d[ok]
    return cycled


def _output_leontief(
    T: np.ndarray, n_internal: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """``(throughflow, G, GP, N)``, with ``N = (I - G)^-1`` computed once.

    ``N`` is None if there is no throughflow or ``I - G`` is singular (the
    latter logged once).
    """
    throughflow, G, GP = _flow_intensities(T, n_internal)
    if n_internal == 0 or np.sum(throughflow) == 0:
        return throughflow, G, GP, None
    N = _leontief(G)
    if N is None:
        logger.warning("Singular matrix in Finn cycling calculation, returning 0.0")
    return throughflow, G, GP, N


def _node_cycled_throughflow(T: np.ndarray, n_internal: int) -> np.ndarray:
    """Each compartment's cycled throughflow (see :func:`_cycled_from`)."""
    throughflow, _, _, N = _output_leontief(T, n_internal)
    return _cycled_from(throughflow, N)


def _indirect_direct_ratios(
    T: np.ndarray,
    n_internal: int,
    G: np.ndarray,
    GP: np.ndarray,
    N: np.ndarray | None,
) -> tuple[float, float, float]:
    """Indirect / direct flow: realized, idealized output, idealized input.

    Definitions of enaR's ``enaFlow`` (Borrett & Lau 2014; ``ID.F``,
    ``ID.F.O``, ``ID.F.I``): direct flow is ``G``, indirect flow
    ``N - I - G``; the realized ratio weighs both by the model's imports into
    each compartment, the idealized ones by a unit input to every
    compartment. ``G``, ``GP`` and ``N`` come from :func:`_output_leontief`.
    NaN where the ratio is undefined (no imports, no internal flow, or a
    singular matrix).
    """
    nan = float("nan")
    if n_internal == 0:
        return nan, nan, nan
    imports = np.sum(T[:n_internal, n_internal:], axis=1)
    eye = np.eye(n_internal)

    def ratio(indirect: float, direct: float) -> float:
        return indirect / direct if direct > 0 else nan

    realized = output = inputs = nan
    if N is not None:
        realized = ratio(
            float(np.sum((N - eye - G) @ imports)), float(np.sum(G @ imports))
        )
        output = ratio(float(np.sum(N - eye - G)), float(np.sum(G)))
    NP = _leontief(GP)
    if NP is not None:
        inputs = ratio(float(np.sum(NP - eye - GP)), float(np.sum(GP)))
    return realized, output, inputs


def _sum_in_order(values: np.ndarray) -> float:
    """Sum left to right, as the cycling index has always been summed."""
    total = 0.0
    for v in values:
        total += float(v)
    return total


def _finn_cycling_index_from_matrix(T: np.ndarray, n_internal: int) -> float:
    """Finn cycling index: cycled throughflow / total throughflow.

    Following Finn (1976) / Ulanowicz (1986), with the throughflow of each
    compartment its total outflow and the cycled share ``(N_jj - 1) / N_jj``
    from the output-oriented integral flow matrix (NetIndices' FCI).
    """
    return _finn_from_cycled(T, n_internal, _node_cycled_throughflow(T, n_internal))


def _finn_from_cycled(T: np.ndarray, n_internal: int, cycled: np.ndarray) -> float:
    """Finn cycling index from each compartment's cycled throughflow."""
    # Column sums first, then their total, and the cycled flows summed left
    # to right: the order the index was always computed in, so its value
    # stays bit-identical
    total = np.sum(np.sum(T[:, :n_internal], axis=0))
    if total == 0:
        return 0.0
    return float(_sum_in_order(cycled) / total)


def finn_cycling_index(rpath: Rpath) -> float:
    """Compute Finn Cycling Index for a balanced Ecopath model.

    The Finn Cycling Index (FCI) measures the fraction of the total
    throughflow (the internal compartments' outflows) that is recycled
    (Finn 1976; NetIndices' FCI). Values near 0 indicate linear flow;
    values near 1 indicate high recycling.

    Works in any group order: a model not in block order (living groups,
    then detritus, then fleets) is reordered first, which does not change
    the index.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model.

    Returns
    -------
    float
        Finn Cycling Index in [0, 1].
    """
    T, n_internal = _build_flow_matrix(_in_block_order(rpath))
    return _finn_cycling_index_from_matrix(T, n_internal)


def _transfer_efficiency_from_rpath(rpath: Rpath) -> np.ndarray:
    """Compute per-TL transfer efficiency using integer-bin approach.

    1. Assign integer TL bins: bin[i] = floor(TL[i])
    2. For each level L (from 2 upward):
       - Input = total consumption by groups in bin L
       - Output = total consumption of groups in bin L by groups in bin L+1
       - TE[L] = Output / Input (0.0 if Input = 0)
    3. Return array indexed by TL bin (starting from TL 2)
    """
    n_living = rpath.NUM_LIVING
    n_dead = rpath.NUM_DEAD
    n_internal = n_living + n_dead

    if n_living == 0:
        return np.array([])

    # Assign integer TL bins for living groups
    tl_bins = {}
    for i in range(n_living):
        tl_bin = int(np.floor(rpath.TL[i]))
        if tl_bin not in tl_bins:
            tl_bins[tl_bin] = []
        tl_bins[tl_bin].append(i)

    if not tl_bins:
        return np.array([])

    max_bin = max(tl_bins.keys())
    min_bin = (
        min(b for b in tl_bins.keys() if b >= 2)
        if any(b >= 2 for b in tl_bins)
        else None
    )

    if min_bin is None:
        return np.array([])

    # Compute consumption for each group
    consumption = np.zeros(n_internal)
    for i in range(n_living):
        if rpath.QB[i] > 0 and rpath.Biomass[i] > 0:
            consumption[i] = rpath.QB[i] * rpath.Biomass[i]

    te_values = []
    for level in range(min_bin, max_bin + 1):
        # Input = total consumption by groups in this bin
        groups_in_bin = tl_bins.get(level, [])
        total_input = sum(consumption[g] for g in groups_in_bin)

        # Output = total consumption of groups in this bin by groups in bin+1
        groups_in_next = tl_bins.get(level + 1, [])
        total_output = 0.0
        for pred in groups_in_next:
            if consumption[pred] <= 0:
                continue
            for prey in groups_in_bin:
                dc_frac = rpath.DC[prey, pred]
                if dc_frac > 0:
                    total_output += dc_frac * consumption[pred]

        te = total_output / total_input if total_input > 0 else 0.0
        te_values.append(te)

    return np.array(te_values)


def transfer_efficiency(rpath: Rpath) -> np.ndarray:
    """Compute per-trophic-level transfer efficiency.

    Uses simplified integer-bin approach: groups are binned by
    floor(TL), and efficiency is computed as the ratio of flow
    from level L to level L+1 divided by total input to level L.

    Works in any group order: a model not in block order (living groups,
    then detritus, then fleets) is reordered first, which does not change
    the result.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model.

    Returns
    -------
    np.ndarray
        Transfer efficiency per TL bin (starting from TL 2).
        Empty array if no groups at TL >= 2.
    """
    return _transfer_efficiency_from_rpath(_in_block_order(rpath))


@dataclass
class EcosystemIndicators:
    """Ecosystem summary indicators from balanced Ecopath model.

    Attributes
    ----------
    mtl_catch : float
        Mean trophic level of catch.
    marine_trophic_index : float
        MTL of catch excluding groups with TL < 3.25.
    catch_biomass_ratio : float
        Total catch / total living biomass.
    gross_efficiency : float
        Total catch / net primary production. The production is P/B x B
        of the producers plus the produced share of a mixotroph's, as
        EwE's Ecopath statistics count it.
    shannon_diversity : float
        Shannon H' of biomass (living groups, mixotrophs included),
        natural log.
    kempton_q : float
        Biomass evenness in TL 3-4 range.
    """

    mtl_catch: float
    marine_trophic_index: float
    catch_biomass_ratio: float
    gross_efficiency: float
    shannon_diversity: float
    kempton_q: float


def ecosystem_indicators(rpath: Rpath) -> EcosystemIndicators:
    """Compute ecosystem summary indicators from a balanced Ecopath model.

    Works in any group order: the living groups and the detritus pools are
    picked by type, not as the model's first positions.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model.

    Returns
    -------
    EcosystemIndicators
        Static ecosystem summary metrics.
    """
    types = np.asarray(rpath.type, dtype=float)
    living = np.flatnonzero(types < 2)
    internal = np.flatnonzero(types < 3)

    # Compute catch per group
    # Landings/Discards are (NUM_GROUPS, NUM_GEARS), 0-based: sum all gears.
    catch = np.zeros(internal.size)
    for k, i in enumerate(internal):
        catch[k] = np.sum(rpath.Landings[i, :]) + np.sum(rpath.Discards[i, :])

    total_catch = np.sum(catch)
    tl_internal = np.asarray(rpath.TL)[internal]

    # --- MTL catch ---
    if total_catch > 0:
        mtl_catch = np.sum(tl_internal * catch) / total_catch
    else:
        mtl_catch = np.nan

    # --- Marine Trophic Index (TL >= 3.25 only) ---
    mti_mask = (catch > 0) & (tl_internal >= 3.25)
    mti_catch = catch[mti_mask]
    mti_tl = tl_internal[mti_mask]
    if np.sum(mti_catch) > 0:
        marine_trophic_index = np.sum(mti_tl * mti_catch) / np.sum(mti_catch)
    else:
        marine_trophic_index = np.nan

    # --- Catch/Biomass ratio (living groups only) ---
    living_biomass = np.sum(np.asarray(rpath.Biomass)[living])
    catch_biomass_ratio = total_catch / living_biomass if living_biomass > 0 else np.nan

    # --- Gross efficiency (catch / NPP) ---
    # EwE's calculated primary production: PB x B x the produced share,
    # which is 1 for a producer and the type of a mixotroph
    npp = 0.0
    for i in living:
        if types[i] > 0:
            npp += rpath.PB[i] * rpath.Biomass[i] * types[i]
    gross_efficiency = total_catch / npp if npp > 0 else np.nan

    # --- Shannon diversity (living groups with B > 0) ---
    living_b = []
    for i in living:
        if rpath.Biomass[i] > 0:
            living_b.append(rpath.Biomass[i])

    if len(living_b) > 0:
        living_b = np.array(living_b)
        total_b = np.sum(living_b)
        p = living_b / total_b
        shannon_diversity = -np.sum(p * np.log(p))
    else:
        shannon_diversity = np.nan

    # --- Kempton Q (TL in [3, 4)) ---
    q_biomasses = []
    for i in living:
        if 3.0 <= rpath.TL[i] < 4.0:
            q_biomasses.append(rpath.Biomass[i])

    if len(q_biomasses) >= 4:
        q_biomasses = np.sort(q_biomasses)
        b25 = np.percentile(q_biomasses, 25)
        b75 = np.percentile(q_biomasses, 75)
        s = len(q_biomasses)
        if b75 > b25 and b25 > 0:
            kempton_q = 0.5 * s / (np.log(b75) - np.log(b25))
        else:
            kempton_q = np.nan
    else:
        kempton_q = np.nan

    return EcosystemIndicators(
        mtl_catch=mtl_catch,
        marine_trophic_index=marine_trophic_index,
        catch_biomass_ratio=catch_biomass_ratio,
        gross_efficiency=gross_efficiency,
        shannon_diversity=shannon_diversity,
        kempton_q=kempton_q,
    )


@dataclass
class SystemMaturityIndices:
    """Odum's ecosystem development / maturity indicators.

    Attributes
    ----------
    total_production : float
        Sum of production across all living groups (P = Σ PB×B).
    total_respiration : float
        Respiration of the living groups as PyPath estimates it: for type 1
        (producers) ``PB×B×(1 - EE)``; for every other living type,
        mixotrophs included, ``QB×B×(1 - Unassim) - PB×B`` (never below 0).
        The producer term is PyPath's own, not EwE's. The flow matrix adds
        respiration only for groups with consumption (``QB×B > 0``), so a
        producer without a Q/B gets none there.
    total_biomass : float
        Sum of biomass across all living groups (detritus left out).
    net_production : float
        Total production minus total respiration (P - R).
    pr_ratio : float
        Production / Respiration ratio. Mature ecosystems approach 1.0.
    b_tst_ratio : float
        Total biomass / total system throughput (EwE's, see
        ``total_system_throughput``). Higher in mature ecosystems.
    mean_path_length : float
        Finn's average path length: total throughflow / total imports of
        the flow matrix (NetIndices' APL), the number of compartments a
        unit of inflow passes through before it leaves.
    total_system_throughput : float
        EwE's total system throughput (Ecopath Statistics): consumption +
        exports + flows into detritus + respiration
        (``cCore.LoadEcopathStats``). Unlike the flow matrix's TST it
        counts discards twice (in the catch and as flow to detritus) and
        nets immigration against export.
    """

    total_production: float
    total_respiration: float
    total_biomass: float
    net_production: float
    pr_ratio: float
    b_tst_ratio: float
    mean_path_length: float
    total_system_throughput: float = 0.0


def _average_path_length(T: np.ndarray, n_internal: int) -> float:
    """Finn's average path length: total throughflow / total imports.

    Imports are the flows from boundary columns (past ``n_internal``) into
    internal compartments; NaN if there are none.
    """
    imports = float(np.sum(T[:n_internal, n_internal:]))
    if imports <= 0:
        return np.nan
    return float(np.sum(T[:, :n_internal])) / imports


def ewe_total_system_throughput(rpath: Rpath) -> float:
    """Total system throughput as EwE's Ecopath Statistics report it.

    Consumption + exports + flows into detritus + respiration
    (``cCore.LoadEcopathStats``, ``cEcopathDataStructures.vb:783-899``,
    ``cEcoPathModel.vb:619-720, 899-917``):

    * consumption: ``B QB`` of every living group with ``QB > 0``;
    * respiration: ``Q - P - Unassim Q`` of those groups (0 for producers
      and detritus);
    * exports: a living group's catch (landings and discards) - immigration
      + emigration (``EmigRate B`` where no Emigration flow is entered); a
      detritus pool's inflow - consumption - accumulation - detritus passed
      on, where its fates to other pools sum below 1;
    * flows into detritus: the pools' inflow, detritus import, deaths,
      egestion, discards and detritus passed on included, routed as EwE
      does (:func:`pypath.core.ecopath.ewe_detritus_fate`).

    Checked against EwE 6.7.144 on LT2022 (``tests/data/ewe_oracle/lt2022/
    ecopath_stats.csv``).

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model.

    Returns
    -------
    float
    """
    from pypath.core.ecopath import ewe_detritus_fate

    # Groups by type, so any group order gives the same total
    types = np.asarray(rpath.type, dtype=float)
    n_groups = len(types)
    living = types < 2
    dead = types == 2
    biomass = np.nan_to_num(np.asarray(rpath.Biomass, dtype=float))[living]
    qb = np.nan_to_num(np.asarray(rpath.QB, dtype=float))[living]
    pb = np.nan_to_num(np.asarray(rpath.PB, dtype=float))[living]
    unassim = _group_array(rpath, "Unassim", n_groups)[living]
    consumption = np.where(qb > 0, biomass * qb, 0.0)
    respiration = np.where(
        qb > 0, consumption - biomass * pb - unassim * consumption, 0.0
    )

    landings = np.nan_to_num(np.asarray(rpath.Landings, dtype=float))
    discards = np.nan_to_num(np.asarray(rpath.Discards, dtype=float))
    catch = landings[living].sum(axis=1) + discards[living].sum(axis=1)
    emigration = _group_array(rpath, "Emigration", n_groups)[living]
    emig_rate = _group_array(rpath, "EmigRate", n_groups)[living]
    emigration = np.where(emigration == 0, emig_rate * biomass, emigration)
    immigration = _group_array(rpath, "Immigration", n_groups)[living]
    exports = float(np.sum(catch - immigration + emigration))

    to_detritus = 0.0
    if dead.any():
        fate = ewe_detritus_fate(rpath)
        det_fate = np.nan_to_num(np.asarray(rpath.DetFate, dtype=float))
        exported = det_fate[dead, :].sum(axis=1) < 1
        det_export = (
            fate.input_to_det[dead]
            - fate.det_eaten[dead]
            - fate.ba[dead]
            - fate.passed_on[dead]
        )
        exports += float(np.sum(np.where(exported, det_export, 0.0)))
        to_detritus = float(np.sum(fate.input_to_det[dead]))

    return float(consumption.sum() + exports + to_detritus + respiration.sum())


def system_maturity(rpath: Rpath) -> SystemMaturityIndices:
    """Compute Odum's ecosystem maturity indicators.

    Works in any group order: a model not in block order (living groups,
    then detritus, then fleets) is reordered first; every result is a
    single number, so the reorder does not change it.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model.

    Returns
    -------
    SystemMaturityIndices
    """
    rpath = _in_block_order(rpath)
    n_living = rpath.NUM_LIVING

    # Total production: Σ PB[i] × B[i] for all living groups
    total_production = 0.0
    for i in range(n_living):
        total_production += rpath.PB[i] * rpath.Biomass[i]

    # Total respiration: for each consumer, R = QB×B×(1-Unassim) - PB×B
    # For producers, R = PB×B - net primary production exported
    # Simplified: R = Σ (QB×B - PB×B) for consumers, PB×B×(1-EE) for producers
    # EwE approach: respiration = assimilated consumption - production
    total_respiration = 0.0
    for i in range(n_living):
        if rpath.type[i] == 1:  # producer
            # Producer respiration = production - what's consumed by others
            # Simplification: R = P × (1 - EE) for producers
            total_respiration += rpath.PB[i] * rpath.Biomass[i] * (1.0 - rpath.EE[i])
        else:  # consumer
            # R = assimilated food - production = QB×B×(1-Unassim) - PB×B
            assimilated = rpath.QB[i] * rpath.Biomass[i] * (1.0 - rpath.Unassim[i])
            production = rpath.PB[i] * rpath.Biomass[i]
            resp = assimilated - production
            total_respiration += max(0.0, resp)

    total_biomass = float(np.sum(rpath.Biomass[:n_living]))
    net_production = total_production - total_respiration
    pr_ratio = total_production / total_respiration if total_respiration > 0 else np.nan

    # B/TST with EwE's TST, as EwE's Statistics report it
    tst = ewe_total_system_throughput(rpath)
    b_tst_ratio = total_biomass / tst if tst > 0 else np.nan

    # Finn's average path length from the flow matrix
    T, n = _build_flow_matrix(rpath)
    mean_path_length = _average_path_length(T, n)

    return SystemMaturityIndices(
        total_production=total_production,
        total_respiration=total_respiration,
        total_biomass=total_biomass,
        net_production=net_production,
        pr_ratio=pr_ratio,
        b_tst_ratio=b_tst_ratio,
        mean_path_length=mean_path_length,
        total_system_throughput=tst,
    )


def ecosystem_indicators_timeseries(
    output: RsimOutput,
    scenario: RsimScenario,
    rpath: Rpath,
) -> pd.DataFrame:
    """Compute ecosystem indicators per year from Ecosim output.

    Parameters
    ----------
    output : RsimOutput
        Ecosim simulation output with annual_Biomass and annual_Catch.
    scenario : RsimScenario
        Ecosim scenario for group count validation.
    rpath : Rpath
        Balanced Ecopath model for trophic levels and group types.

    Returns
    -------
    pd.DataFrame
        Columns: year, mtl_catch, marine_trophic_index,
        catch_biomass_ratio, gross_efficiency, shannon_diversity.
        One row per year.
    """
    import pandas as pd

    n_years = output.annual_Biomass.shape[0]
    n_living = rpath.NUM_LIVING
    n_dead = rpath.NUM_DEAD
    n_internal = n_living + n_dead

    # Validate array dimensions match scenario
    if output.annual_Biomass.shape[1] < n_internal + 1:
        logger.warning(
            "annual_Biomass has %d columns but need %d for %d groups",
            output.annual_Biomass.shape[1],
            n_internal + 1,
            n_internal,
        )

    rows = []
    for yr in range(n_years):
        # Two indexing conventions meet here. Ecosim output arrays are
        # 1-based with index 0 = "Outside", while Rpath arrays are 0-based
        # over NUM_GROUPS. Ecopath group g therefore sits at Ecosim index
        # g + 1, and the two are sliced separately rather than together.
        biomass = output.annual_Biomass[yr]  # 1-based (0 = Outside)
        catch_arr = output.annual_Catch[yr]  # 1-based (0 = Outside)

        catch_internal = catch_arr[1 : n_internal + 1]
        tl_internal = rpath.TL[:n_internal]
        total_catch = np.sum(catch_internal)

        # MTL catch
        if total_catch > 0:
            mtl_catch = np.sum(tl_internal * catch_internal) / total_catch
        else:
            mtl_catch = np.nan

        # Marine Trophic Index (TL >= 3.25)
        mti_mask = (catch_internal > 0) & (tl_internal >= 3.25)
        mti_c = catch_internal[mti_mask]
        mti_t = tl_internal[mti_mask]
        if np.sum(mti_c) > 0:
            marine_trophic_index = np.sum(mti_t * mti_c) / np.sum(mti_c)
        else:
            marine_trophic_index = np.nan

        # Catch/Biomass ratio (living groups)
        living_b = np.sum(biomass[1 : n_living + 1])
        catch_biomass_ratio = total_catch / living_b if living_b > 0 else np.nan

        # Gross efficiency (catch / NPP using dynamic biomass)
        # PB is static (from Ecopath); biomass is dynamic (from Ecosim)
        npp = 0.0
        for i in range(n_living):
            if rpath.type[i] == 1:  # producer
                npp += rpath.PB[i] * biomass[i + 1]
        gross_efficiency = total_catch / npp if npp > 0 else np.nan

        # Shannon diversity (living groups with B > 0)
        living_bio = []
        for i in range(n_living):
            if rpath.type[i] in (0, 1) and biomass[i + 1] > 0:
                living_bio.append(biomass[i + 1])

        if len(living_bio) > 0:
            living_bio = np.array(living_bio)
            total_b = np.sum(living_bio)
            p = living_bio / total_b
            shannon_diversity = -np.sum(p * np.log(p))
        else:
            shannon_diversity = np.nan

        rows.append(
            {
                "year": yr,
                "mtl_catch": mtl_catch,
                "marine_trophic_index": marine_trophic_index,
                "catch_biomass_ratio": catch_biomass_ratio,
                "gross_efficiency": gross_efficiency,
                "shannon_diversity": shannon_diversity,
            }
        )

    return pd.DataFrame(rows)
