"""Cycling decomposition and indirect / direct flow on a network worked by
hand.

Two compartments in a loop, with an import into A and losses from both
(rows and columns: A, B, sink, import; ``T[destination, source]``)::

    import 10 -> A,  A -> B 8,  B -> A 4,  A -> sink 6,  B -> sink 4

Throughflows: T_A = 14, T_B = 8 (total 22); all flows T.. = 32.

Output-oriented ``G = flow / source throughflow``: G_BA = 8/14 = 4/7,
G_AB = 4/8 = 1/2; ``det(I - G) = 1 - 2/7 = 5/7`` and
``N = (I - G)^-1 = [[7/5, 7/10], [4/5, 7/5]]``.

* cycled share of each node ``(N_jj - 1) / N_jj = 2/7``, so the cycled
  throughflow is 2/7 * 14 = 4 for A and 2/7 * 8 = 16/7 for B (TSTC = 44/7),
  FCI = (44/7) / 22 = 2/7, FCIb = (44/7) / 32 = 11/56, APL = 22 / 10;
* idealized output ratio ``sum(N - I - G) / sum(G)``: sum(N) = 43/10,
  sum(G) = 15/14, so (43/10 - 2 - 15/14) / (15/14) = 86/75;
* realized ratio, weighted by the import z = (10, 0): N z = (14, 8),
  G z = (0, 40/7), so (22 - 10 - 40/7) / (40/7) = 11/10;
* input-oriented ``GP = flow / destination throughflow``: GP_BA = 8/8 = 1,
  GP_AB = 4/14 = 2/7, ``NP = [[7/5, 2/5], [7/5, 7/5]]``, sum(NP) = 23/5,
  sum(GP) = 9/7, so (23/5 - 2 - 9/7) / (9/7) = 46/45.

The definitions are enaR's ``enaFlow`` (Borrett & Lau 2014): ``TSTc``, ``FCI``,
``ID.F``, ``ID.F.O`` and ``ID.F.I``.
"""

import numpy as np
import pytest

from pypath.core.indicators import flow_analysis_from_matrix


def _loop():
    T = np.zeros((4, 4))
    T[1, 0] = 8.0  # A -> B
    T[0, 1] = 4.0  # B -> A
    T[2, 0] = 6.0  # A -> sink
    T[2, 1] = 4.0  # B -> sink
    T[0, 3] = 10.0  # import -> A
    return T, 2


def test_cycling_decomposition_by_hand():
    res = flow_analysis_from_matrix(*_loop())
    np.testing.assert_allclose(res.node_cycled_throughflow, [4.0, 16 / 7], rtol=1e-12)
    assert res.total_throughflow == pytest.approx(22.0)
    assert res.total_cycled_throughflow == pytest.approx(44 / 7, rel=1e-12)
    assert res.total_straight_throughflow == pytest.approx(22 - 44 / 7, rel=1e-12)
    assert res.finn_cycling_index == pytest.approx(2 / 7, rel=1e-12)
    assert res.finn_cycling_index_all_flows == pytest.approx(11 / 56, rel=1e-12)
    assert res.average_path_length == pytest.approx(2.2, rel=1e-12)


def test_indirect_direct_ratios_by_hand():
    res = flow_analysis_from_matrix(*_loop())
    assert res.indirect_direct_ratio == pytest.approx(11 / 10, rel=1e-12)
    assert res.indirect_direct_ratio_output == pytest.approx(86 / 75, rel=1e-12)
    assert res.indirect_direct_ratio_input == pytest.approx(46 / 45, rel=1e-12)


def test_chain_has_no_cycling():
    """import -> A -> B -> sink, A also losing to the sink: nothing cycles,
    and B passes nothing on inside the network, so no flow is indirect
    (``N = I + G``)."""
    T = np.zeros((4, 4))
    T[1, 0] = 6.0  # A -> B
    T[2, 0] = 4.0  # A -> sink
    T[2, 1] = 6.0  # B -> sink
    T[0, 3] = 10.0  # import -> A
    res = flow_analysis_from_matrix(T, 2)
    assert res.total_cycled_throughflow == 0.0
    assert res.finn_cycling_index == 0.0
    assert res.indirect_direct_ratio == pytest.approx(0.0, abs=1e-12)
    assert res.indirect_direct_ratio_output == pytest.approx(0.0, abs=1e-12)


def test_three_step_chain_has_indirect_flow():
    """import -> A -> B -> C -> sink, all of it passed on: A's input reaches
    C only through B. Realized: G z = (0, 10, 0) direct, N z - z - G z =
    (0, 0, 10) indirect, ratio 1."""
    T = np.zeros((5, 5))
    T[1, 0] = 10.0  # A -> B
    T[2, 1] = 10.0  # B -> C
    T[3, 2] = 10.0  # C -> sink
    T[0, 4] = 10.0  # import -> A
    res = flow_analysis_from_matrix(T, 3)
    assert res.indirect_direct_ratio == pytest.approx(1.0, rel=1e-12)
    # unit input to each: direct sum(G) = 2, indirect = the one A -> C path
    assert res.indirect_direct_ratio_output == pytest.approx(0.5, rel=1e-12)
    assert res.total_cycled_throughflow == 0.0


def test_without_imports_the_realized_ratio_and_apl_are_nan():
    """A closed loop A <-> B with a sink but no import (not at steady state,
    still computable): the realized ratio and APL need imports."""
    T = np.zeros((3, 3))
    T[1, 0] = 5.0
    T[0, 1] = 3.0
    T[2, 1] = 2.0
    res = flow_analysis_from_matrix(T, 2)
    assert np.isnan(res.indirect_direct_ratio)
    assert np.isnan(res.average_path_length)
    assert not np.isnan(res.indirect_direct_ratio_output)


def test_zero_matrix_keeps_the_defaults():
    res = flow_analysis_from_matrix(np.zeros((3, 3)), 1)
    assert res.total_cycled_throughflow == 0.0
    np.testing.assert_array_equal(res.node_cycled_throughflow, [0.0])
    assert np.isnan(res.indirect_direct_ratio)


def test_singular_matrix_warns_once_and_gives_no_cycling(caplog):
    """A closed loop with no loss (A -> B -> A, nothing leaving) makes
    I - G singular: one warning, no cycled throughflow, NaN ratios."""
    import logging

    T = np.zeros((3, 3))
    T[1, 0] = 5.0
    T[0, 1] = 5.0
    with caplog.at_level(logging.WARNING, logger="pypath.core.indicators"):
        res = flow_analysis_from_matrix(T, 2)
    singular = [r for r in caplog.records if "Singular matrix" in r.getMessage()]
    assert len(singular) == 1
    assert res.total_cycled_throughflow == 0.0
    assert res.finn_cycling_index == 0.0
    assert np.isnan(res.indirect_direct_ratio_output)
    assert res.integral_matrix_defined is False


def test_the_integral_matrix_is_reported_when_it_exists():
    """The flag tells a singular I - G from a real zero cycling."""
    assert flow_analysis_from_matrix(*_loop()).integral_matrix_defined is True
    # one compartment, all of it exported: G = 0, N = I, the zero is real
    T = np.zeros((4, 4))
    T[0, 3] = 10.0
    T[2, 0] = 10.0
    res = flow_analysis_from_matrix(T, 1)
    assert res.total_cycled_throughflow == 0.0
    assert res.integral_matrix_defined is True
    # nothing flows, or no internal compartments: nothing to invert
    assert (
        flow_analysis_from_matrix(np.zeros((3, 3)), 1).integral_matrix_defined is True
    )
    T = np.zeros((2, 2))
    T[0, 1] = 1.0
    assert flow_analysis_from_matrix(T, 0).integral_matrix_defined is True
