"""PyPath's flow-analysis indices against NetIndices on its reference networks.

``data/ena_reference/netindices_reference.json`` holds the two example
networks of the R package NetIndices (Takapoto atoll plankton, Cone Spring)
and the indices NetIndices 1.4.4.1 computes for them; the R script beside it
regenerates the file.

These tests feed each network to ``flow_analysis_from_matrix`` in PyPath's
own layout, without the step that builds the flow matrix from an Ecopath
model (``_build_flow_matrix``):

* ``T[destination, source]`` (the same orientation as NetIndices' ``Tij``);
* internal compartments first, then one row per boundary sink (each export
  or dissipation column of the reference network keeps its own row), then,
  when imports are included, one import column.

So they check the formulas, not how an Ecopath model becomes a network.
Ascendency, capacity and overhead depend on how boundary flows are split
into sink rows: merging two kinds of export into one row changes ascendency.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pypath.core.indicators import _average_path_length, flow_analysis_from_matrix

REF = json.loads(
    (
        Path(__file__).parent / "data" / "ena_reference" / "netindices_reference.json"
    ).read_text()
)
RTOL = 1e-10


def _takapoto():
    """Takapoto: Flow[source, destination]; the CO2 row is the import, the
    CO2, Sedimentation and Grazing columns are the sinks."""
    d = REF["takapoto"]
    flow = np.array(d["flow"], dtype=float)
    rows, cols = d["rows"], d["cols"]
    internal = [r for r in rows if r != "CO2"]
    ri = [rows.index(g) for g in internal]
    ci = [cols.index(g) for g in internal]
    t_int = flow[np.ix_(ri, ci)].T
    sinks = [flow[ri, cols.index(s)] for s in ("CO2", "Sedimentation", "Grazing")]
    imports = flow[rows.index("CO2"), ci]
    return t_int, sinks, imports


def _conesprings():
    """Cone Spring: Tij[destination, source]; the Inflows column is the
    import, the Export and Dissipation rows are the sinks."""
    d = REF["conesprings"]
    tij = np.array(d["tij"], dtype=float)
    rows, cols = d["rows"], d["cols"]
    internal = [c for c in cols if c != "Inflows"]
    ri = [rows.index(g) for g in internal]
    ci = [cols.index(g) for g in internal]
    t_int = tij[np.ix_(ri, ci)]
    sinks = [tij[rows.index(s), ci] for s in ("Export", "Dissipation")]
    imports = tij[ri, cols.index("Inflows")]
    return t_int, sinks, imports


NETWORKS = {"takapoto": _takapoto, "conesprings": _conesprings}


def _pypath_matrix(name: str, with_imports: bool):
    t_int, sinks, imports = NETWORKS[name]()
    n, k = t_int.shape[0], len(sinks)
    size = n + k + (1 if with_imports else 0)
    T = np.zeros((size, size))
    T[:n, :n] = t_int
    for s, v in enumerate(sinks):
        T[n + s, :n] = v
    if with_imports:
        T[:n, n + k] = imports
    return T, n


def _flow_analysis(name: str, with_imports: bool):
    return flow_analysis_from_matrix(*_pypath_matrix(name, with_imports))


def _asc(name: str, row: str = "Total") -> dict:
    return next(r for r in REF[name]["asc"] if r["_row"] == row)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_networks_are_balanced(name):
    """Sanity check of the fixture: inflow = outflow for every compartment."""
    t_int, sinks, imports = NETWORKS[name]()
    inflow = t_int.sum(axis=1) + imports
    outflow = t_int.sum(axis=0) + np.sum(sinks, axis=0)
    np.testing.assert_allclose(inflow, outflow, rtol=1e-6)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_ascendency_capacity_overhead_match_netindices(name):
    """With imports as a boundary column, the information indices are
    NetIndices' 'Total' row and TST is NetIndices' T.. (sum of all flows)."""
    res = _flow_analysis(name, with_imports=True)
    ref = _asc(name)
    assert res.total_system_throughput == pytest.approx(
        REF[name]["gen"]["T.."], rel=RTOL
    )
    assert res.ascendency == pytest.approx(ref["Ascendency"], rel=RTOL)
    assert res.capacity == pytest.approx(ref["Capacity"], rel=RTOL)
    assert res.overhead == pytest.approx(ref["Overhead"], rel=RTOL)
    assert res.relative_ascendency == pytest.approx(ref["ACratio"], rel=RTOL)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_ascendency_without_imports_misses_the_import_terms(name):
    """The layout ``_build_flow_matrix`` produces today has no import
    column. Capacity then lacks the import terms, so it is below NetIndices'
    total. This pins the size of the gap that an import node would close."""
    res = _flow_analysis(name, with_imports=False)
    assert res.capacity < _asc(name)["Capacity"]
    assert res.total_system_throughput == pytest.approx(
        REF[name]["gen"]["TST"], rel=RTOL
    )


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_fci_without_imports_is_finns_index(name):
    """Without an import column, sum(T) is the total throughflow, and PyPath's
    FCI is NetIndices' FCI (cycled throughflow / TST, Finn 1976)."""
    res = _flow_analysis(name, with_imports=False)
    assert res.finn_cycling_index == pytest.approx(REF[name]["path"]["FCI"], rel=RTOL)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_fci_with_imports_is_still_finns_index(name):
    """FCI divides cycled throughflow by the total throughflow, not by T..,
    so an import column leaves it Finn's index."""
    res = _flow_analysis(name, with_imports=True)
    assert res.finn_cycling_index == pytest.approx(REF[name]["path"]["FCI"], rel=RTOL)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_total_throughflow_is_netindices_tst(name):
    res = _flow_analysis(name, with_imports=True)
    assert res.total_throughflow == pytest.approx(REF[name]["gen"]["TST"], rel=RTOL)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_average_path_length_is_netindices_apl(name):
    T, n = _pypath_matrix(name, with_imports=True)
    assert _average_path_length(T, n) == pytest.approx(
        REF[name]["path"]["APL"], rel=RTOL
    )


@pytest.mark.parametrize("name", sorted(NETWORKS))
@pytest.mark.parametrize(
    "field, key",
    [
        ("total_cycled_throughflow", "TSTC"),
        ("total_straight_throughflow", "TSTS"),
        ("finn_cycling_index_all_flows", "FCIb"),
        ("average_path_length", "APL"),
    ],
)
def test_cycling_and_path_indices_match_netindices(name, field, key):
    res = _flow_analysis(name, with_imports=True)
    assert getattr(res, field) == pytest.approx(REF[name]["path"][key], rel=RTOL)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_node_cycled_throughflow_sums_to_tstc(name):
    res = _flow_analysis(name, with_imports=True)
    assert np.all(res.node_cycled_throughflow >= 0)
    assert res.node_cycled_throughflow.sum() == pytest.approx(
        REF[name]["path"]["TSTC"], rel=RTOL
    )


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_idealized_output_ratio_is_netindices_id(name):
    """NetIndices' EnvInd ID: sum(N - I - G) / sum(G) with G the internal
    flows over the source's outflow, PyPath's idealized output ratio."""
    res = _flow_analysis(name, with_imports=True)
    assert res.indirect_direct_ratio_output == pytest.approx(
        REF[name]["env"]["ID"], rel=RTOL
    )


def test_merging_sinks_changes_ascendency():
    """Takapoto has two kinds of export (sedimentation, grazing). Merged into
    one sink row, as an Ecopath model's catch and other export would be,
    ascendency no longer matches NetIndices; capacity does."""
    t_int, sinks, imports = _takapoto()
    n = t_int.shape[0]
    T = np.zeros((n + 3, n + 3))
    T[:n, :n] = t_int
    T[n, :n] = sinks[0]
    T[n + 1, :n] = sinks[1] + sinks[2]
    T[:n, n + 2] = imports
    res = flow_analysis_from_matrix(T, n)
    ref = _asc("takapoto")
    assert res.ascendency < ref["Ascendency"] * (1 - 1e-3)
    assert res.capacity == pytest.approx(ref["Capacity"], rel=RTOL)
