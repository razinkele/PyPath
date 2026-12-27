"""
Unit tests for the analysis module.

Tests for Mixed Trophic Impacts, network indices,
and other analysis functions.

Rpath arrays are 0-indexed (``Group[0]`` is the first group) and ``DC`` has
one row per prey group plus a trailing import row, and one column per living
predator. The mocks below follow that layout.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pypath.core.analysis import (
    EcosimSummary,
    NetworkIndices,
    calculate_network_indices,
    check_ecopath_balance,
    check_ecosim_stability,
    export_ecopath_to_dataframe,
    export_ecosim_to_dataframe,
    keystoneness_index,
    mixed_trophic_impacts,
    summarize_ecosim_output,
)
from tests.rpath_mocks import complete_rpath_mock

EXAMPLE_DATA = Path(__file__).parent.parent / "example_model_data"


def _mock_rpath(
    n_living, n_dead, *, dc=None, pb=None, qb=None, biomass=None, tl=None, ee=None
):
    """Build a 0-indexed MagicMock Rpath with consistent array shapes."""
    n = n_living + n_dead
    rpath = MagicMock()
    rpath.NUM_LIVING = n_living
    rpath.NUM_DEAD = n_dead
    rpath.NUM_GROUPS = n
    rpath.NUM_GEARS = 0
    rpath.Group = np.array([f"G{i}" for i in range(n)])
    # The analyses pick living and detritus groups by type, as in Rpath
    rpath.type = np.array([0.0] * n_living + [2.0] * n_dead)
    rpath.DC = (
        np.zeros((n + 1, n_living)) if dc is None else np.asarray(dc, dtype=float)
    )
    rpath.PB = np.ones(n) if pb is None else np.asarray(pb, dtype=float)
    rpath.QB = np.zeros(n) if qb is None else np.asarray(qb, dtype=float)
    rpath.Biomass = np.ones(n) if biomass is None else np.asarray(biomass, dtype=float)
    rpath.TL = np.ones(n) if tl is None else np.asarray(tl, dtype=float)
    rpath.EE = np.full(n, 0.5) if ee is None else np.asarray(ee, dtype=float)
    rpath.Unassim = np.full(n, 0.2)
    # no fleets: catch arrays with a column per gear, here none
    rpath.Landings = np.zeros((n, 0))
    rpath.Discards = np.zeros((n, 0))
    complete_rpath_mock(rpath)
    return rpath


class TestMixedTrophicImpacts:
    """Tests for mixed_trophic_impacts function."""

    def test_mti_returns_square_matrix(self):
        """MTI is square over every group (here no fleets)."""
        rpath = _mock_rpath(
            3,
            1,
            # rows: G0, G1, G2, Detritus, Import; cols: predators G0, G1, G2
            dc=[
                [0, 0.5, 0],  # G0 eaten by G1
                [0, 0, 0.5],  # G1 eaten by G2
                [0, 0, 0],
                [0.5, 0.5, 0],  # Detritus eaten by G0 and G1
                [0, 0, 0],
            ],
            pb=[1.0, 0.5, 0.2, 0],
            qb=[5, 3, 1, 0],
            biomass=[10, 5, 2, 3],
        )

        mti = mixed_trophic_impacts(rpath)

        assert mti.shape == (4, 4)  # n_groups x n_groups

    def test_mti_with_no_diet(self):
        """MTI with zero diet should produce valid matrix."""
        rpath = _mock_rpath(2, 0, pb=[1.0, 0.5], qb=[5, 5], biomass=[1, 1])

        mti = mixed_trophic_impacts(rpath)

        assert mti.shape == (2, 2)
        assert np.all(np.isfinite(mti))


class TestKeystonenessIndex:
    """Tests for keystoneness_index function."""

    def test_returns_array_aligned_with_groups(self):
        """One value per group, in model order (here no fleets)."""
        rpath = _mock_rpath(
            3,
            1,
            dc=[
                [0, 0.5, 0],
                [0, 0, 0.5],
                [0, 0, 0],
                [0.5, 0.5, 0],
                [0, 0, 0],
            ],
            pb=[1.0, 0.5, 0.2, 0],
            qb=[5, 3, 1, 0],
            biomass=[10, 5, 2, 3],
        )

        ks = keystoneness_index(rpath)

        assert len(ks) == 4

    def test_accepts_precomputed_mti(self):
        """Should use provided MTI matrix."""
        rpath = _mock_rpath(2, 0, biomass=[10, 5])
        mti = np.array([[0, 0.5], [0.5, 0]])

        ks = keystoneness_index(rpath, mti=mti)

        assert len(ks) == 2
        # Rarer group (lower biomass proportion) scores higher for equal impact
        assert ks[1] > ks[0]

    def test_libralato_2006_by_hand(self):
        """KS_i = log10(eps_i * (1 - p_i)): eps_i the root of the summed
        squared impacts of i on the other groups, detritus left out; p_i its
        share of the living groups' biomass. Detritus gets none."""
        rpath = _mock_rpath(2, 1, biomass=[6, 2, 100])
        mti = np.array(
            [
                [0.9, -0.3, 0.7],  # self (0.9) and detritus (0.7) left out
                [0.4, -0.5, 0.2],
                [0.1, 0.1, 0.0],
            ]
        )
        ks = keystoneness_index(rpath, mti=mti)
        assert ks[0] == pytest.approx(np.log10(0.3 * (1 - 6 / 8)))
        assert ks[1] == pytest.approx(np.log10(0.4 * (1 - 2 / 8)))
        assert np.isnan(ks[2])

    def test_a_group_with_no_effect_has_no_keystoneness(self):
        rpath = _mock_rpath(2, 0, biomass=[1, 1])
        ks = keystoneness_index(rpath, mti=np.array([[0.0, 0.0], [0.5, 0.0]]))
        assert np.isnan(ks[0]) and np.isfinite(ks[1])


class TestNetworkIndices:
    """Tests for calculate_network_indices function."""

    def test_returns_network_indices_dataclass(self):
        """Should return NetworkIndices dataclass."""
        rpath = _mock_rpath(
            3,
            1,
            dc=[
                [0, 0.3, 0],
                [0, 0, 0.4],
                [0, 0, 0],
                [0.7, 0.6, 0],
                [0, 0, 0],
            ],
            tl=[1.0, 2.0, 3.0, 1.0],
            pb=[1.0, 0.5, 0.2, 0],
            qb=[5, 3, 1, 0],
            biomass=[10, 5, 2, 3],
            ee=[0.9, 0.8, 0.7, 0.5],
        )

        indices = calculate_network_indices(rpath)

        assert isinstance(indices, NetworkIndices)
        assert indices.n_living == 3

    def test_connectance_calculation(self):
        """Connectance should be links / possible_links."""
        rpath = _mock_rpath(
            3,
            0,
            # 2 links in a 3-species system
            dc=[
                [0, 0.5, 0],  # 1 link
                [0, 0, 0.5],  # 1 link
                [0, 0, 0],
                [0, 0, 0],
            ],
            tl=[1.0, 2.0, 3.0],
            pb=[1.0, 0.5, 0.2],
            qb=[5, 3, 1],
            biomass=[10, 5, 2],
            ee=[0.9, 0.8, 0.7],
        )

        indices = calculate_network_indices(rpath)

        assert indices.n_links == 2
        assert indices.connectance == pytest.approx(2 / 9)

    def test_total_biomass(self):
        """Total biomass should sum all groups including detritus."""
        rpath = _mock_rpath(
            3,
            1,
            tl=[1.0, 2.0, 3.0, 1.0],
            pb=[1.0, 0.5, 0.2, 0],
            qb=[5, 3, 1, 0],
            biomass=[10, 5, 2, 3],  # Total = 20
            ee=[0.9, 0.8, 0.7, 0.5],
        )

        indices = calculate_network_indices(rpath)

        assert indices.total_biomass == 20


class TestSummarizeEcosimOutput:
    """Tests for summarize_ecosim_output function."""

    def test_returns_ecosim_summary(self):
        """Should return EcosimSummary dataclass with summary statistics."""
        output = MagicMock()
        output.annual_Biomass = np.random.rand(10, 5)
        output.annual_Biomass[:, 0] = 0
        output.annual_Catch = np.random.rand(10, 5)
        output.annual_Catch[:, 0] = 0

        summary = summarize_ecosim_output(output)

        assert isinstance(summary, EcosimSummary)
        assert summary.years == 10


class TestCheckEcosimStability:
    """Tests for check_ecosim_stability function."""

    def test_uses_current_annual_output_attributes(self):
        """Should read annual_Biomass (not legacy out_Biomass_annual only)."""
        # what the check reads of a scenario: its length, and which of its
        # groups have a biomass
        scenario = SimpleNamespace(
            start_year=1,
            forcing=SimpleNamespace(ForcedPrey=np.ones((24, 3))),
            params=SimpleNamespace(
                NUM_LIVING=2, NUM_DEAD=0, spname=["Outside", "A", "B"]
            ),
        )
        output = MagicMock()
        output.annual_Biomass = np.array(
            [
                [0.0, 10.0, 5.0],
                [0.0, 9.8, 5.1],
            ]
        )

        with patch("pypath.core.ecosim.rsim_run", return_value=output):
            result = check_ecosim_stability(scenario, burn_years=1)

        assert result["is_stable"] is True
        assert result["crashed_groups"] == []


class TestCheckEcopathBalance:
    """Tests for check_ecopath_balance function."""

    def test_balanced_model(self):
        """Balanced model should pass checks."""
        rpath = _mock_rpath(
            2,
            0,
            biomass=[10.0, 5.0],
            pb=[1.0, 0.5],
            qb=[0, 3.0],
            ee=[0.9, 0.8],
            tl=[1.0, 2.0],
        )
        rpath.DC[0, 1] = 1.0  # Consumer eats producer
        rpath.Group = np.array(["Producer", "Consumer"])

        result = check_ecopath_balance(rpath)

        assert result["is_balanced"] is True
        assert result["diet_issues"] == []
        assert result["messages"] == ["Model is properly balanced"]

    def _respiration_case(self, pb, group_type=0.0):
        rpath = _mock_rpath(
            2, 0, biomass=[10.0, 5.0], pb=[1.0, pb], qb=[0, 3.0], ee=[0.9, 0.8]
        )
        rpath.DC[0, 1] = 1.0
        rpath.Group = np.array(["Producer", "Consumer"])
        rpath.type = np.array([1.0, group_type])
        return rpath

    def test_negative_respiration_is_reported_by_name(self):
        """Production above assimilated food leaves a negative respiration."""
        # Assimilated food is 3.0 x (1 - 0.2) = 2.4 per biomass; P/B is 2.7.
        result = check_ecopath_balance(self._respiration_case(pb=2.7))

        assert result["respiration_issues"] == [1]
        # Like the GE check, it is reported without failing the mass balance.
        assert result["is_balanced"] is True
        assert any(
            "Consumer" in m and "respiration" in m and "-0.3" in m
            for m in result["messages"]
        )

    def test_respiration_of_zero_or_more_is_accepted(self):
        for pb in (2.4, 1.0):
            result = check_ecopath_balance(self._respiration_case(pb=pb))
            assert result["respiration_issues"] == []
            assert result["is_balanced"] is True

    def test_mixotroph_respiration_counts_only_production_from_food(self):
        """A half-producer needs food for half its production only."""
        # (1 - 0.5) x 2.7 = 1.35 is below the assimilated 2.4.
        result = check_ecopath_balance(self._respiration_case(pb=2.7, group_type=0.5))
        assert result["respiration_issues"] == []

    def test_reports_issues_by_group_name(self):
        """EE > 1 and an incomplete diet are reported using group names."""
        rpath = _mock_rpath(
            2,
            0,
            biomass=[10.0, 5.0],
            pb=[1.0, 0.5],
            qb=[0, 3.0],
            ee=[1.5, 0.8],
            tl=[1.0, 2.0],
        )
        rpath.DC[0, 1] = 0.5  # diet sums to 0.5
        rpath.Group = np.array(["Producer", "Consumer"])

        result = check_ecopath_balance(rpath)

        assert result["is_balanced"] is False
        assert result["ee_issues"] == [0]
        assert result["diet_issues"] == [1]
        assert any(m.startswith("Producer: EE") for m in result["messages"])
        assert any(m.startswith("Consumer: Diet sum") for m in result["messages"])

    def test_allows_partial_diet_when_enabled(self):
        """Partial diet columns are warnings only when allow_partial_diet=True."""
        rpath = _mock_rpath(
            2,
            0,
            biomass=[10.0, 5.0],
            pb=[1.0, 0.5],
            qb=[0, 3.0],
            ee=[0.9, 0.8],
            tl=[1.0, 2.0],
        )
        rpath.DC[0, 1] = 0.7  # diet sums to 0.7
        rpath.Group = np.array(["Producer", "Consumer"])

        result = check_ecopath_balance(rpath, allow_partial_diet=True)

        assert result["is_balanced"] is True
        assert result["diet_issues"] == []
        assert result["diet_warnings"] == [1]
        assert any("partial diet allowed" in m for m in result["messages"])

    def test_strict_partial_diet_marks_unbalanced(self):
        """Strict mode treats incomplete diets as balance failures."""
        rpath = _mock_rpath(
            2,
            0,
            biomass=[10.0, 5.0],
            pb=[1.0, 0.5],
            qb=[0, 3.0],
            ee=[0.9, 0.8],
            tl=[1.0, 2.0],
        )
        rpath.DC[0, 1] = 0.7
        rpath.Group = np.array(["Producer", "Consumer"])

        result = check_ecopath_balance(rpath, allow_partial_diet=False)

        assert result["is_balanced"] is False
        assert result["diet_issues"] == [1]
        assert result["diet_warnings"] == []


class TestExportEcopathToDataframe:
    """Tests for export_ecopath_to_dataframe function."""

    def test_returns_dict_of_dataframes(self):
        """Should return dictionary of DataFrames keyed by group name."""
        rpath = _mock_rpath(
            3,
            1,
            biomass=[10, 5, 2, 3],
            pb=[1.0, 0.5, 0.2, 0],
            qb=[0, 3, 1, 0],
            ee=[0.9, 0.8, 0.7, 0.5],
            tl=[1.0, 2.0, 3.0, 1.0],
        )
        rpath.DC[0, 1] = 1.0

        result = export_ecopath_to_dataframe(rpath)

        assert isinstance(result, dict)
        assert "groups" in result
        assert list(result["groups"]["Group"]) == ["G0", "G1", "G2", "G3"]
        assert list(result["groups"]["Type"]) == ["Living"] * 3 + ["Detritus"]
        assert result["diet"].shape == (4, 3)
        assert list(result["flows"]["From"]) == ["G0"]
        assert list(result["flows"]["To"]) == ["G1"]


class TestExportEcosimToDataframe:
    """Tests for export_ecosim_to_dataframe function."""

    def test_returns_dict_of_dataframes(self):
        """Should return dictionary of DataFrames."""
        output = MagicMock()
        output.annual_Biomass = np.random.rand(10, 5)
        output.annual_Catch = np.random.rand(10, 5)
        output.out_Biomass = None

        result = export_ecosim_to_dataframe(output)

        assert isinstance(result, dict)
        assert "biomass_annual" in result
        assert "catch_annual" in result


class TestNetworkIndicesDataclass:
    """Tests for NetworkIndices dataclass."""

    def test_fields(self):
        """NetworkIndices should have all required fields."""
        ni = NetworkIndices(
            n_groups=10,
            n_living=8,
            n_links=20,
            connectance=0.25,
            linkage_density=2.5,
            omnivory_index=0.3,
            system_omnivory=0.4,
            mean_trophic_level=2.5,
            max_trophic_level=4.0,
            total_biomass=100.0,
            total_throughput=500.0,
            transfer_efficiency=0.1,
        )

        assert ni.n_groups == 10
        assert ni.n_living == 8
        assert ni.connectance == 0.25

    def test_default_values(self):
        """NetworkIndices should have sensible defaults."""
        ni = NetworkIndices()

        assert ni.n_groups == 0
        assert ni.n_living == 0
        assert ni.connectance == 0.0
        assert ni.finn_cycling_index == 0.0


@pytest.mark.skipif(
    not (EXAMPLE_DATA / "model.csv").exists(), reason="example model data missing"
)
class TestRealModel:
    """Regression tests against a real balanced Rpath (0-indexed arrays)."""

    @pytest.fixture(scope="class")
    def model(self):
        from pypath.core.ecopath import rpath
        from pypath.core.params import read_rpath_params

        params = read_rpath_params(
            str(EXAMPLE_DATA / "model.csv"), str(EXAMPLE_DATA / "diet.csv")
        )
        return rpath(params)

    def test_mti_and_keystoneness_shapes(self, model):
        n = model.NUM_LIVING + model.NUM_DEAD
        mti = mixed_trophic_impacts(model)
        ks = keystoneness_index(model, mti)
        assert mti.shape == (n, n)
        assert np.all(np.isfinite(mti))
        assert len(ks) == n
        living = np.asarray(model.type)[:n] < 2
        assert np.all(np.isfinite(ks[living]))
        assert np.all(np.isnan(ks[~living]))

    def test_balance_check_runs(self, model):
        result = check_ecopath_balance(model)
        assert isinstance(result["is_balanced"], bool)
        assert isinstance(result["messages"], list)

    def test_network_indices_run(self, model):
        indices = calculate_network_indices(model)
        n = model.NUM_LIVING + model.NUM_DEAD
        assert indices.n_groups == n
        assert indices.total_biomass == pytest.approx(float(np.sum(model.Biomass[:n])))
        assert 0 <= indices.connectance <= 1

    def test_export_uses_group_names(self, model):
        dfs = export_ecopath_to_dataframe(model)
        n = model.NUM_LIVING + model.NUM_DEAD
        assert list(dfs["groups"]["Group"]) == [str(g) for g in model.Group[:n]]
        assert dfs["diet"].shape == (n, model.NUM_LIVING)


def test_keystoneness_leaves_fleets_out_of_the_overall_effect():
    """KS1's overall effect runs over the other living groups only."""
    rpath = MagicMock()
    rpath.type = np.array([0.0, 1.0, 3.0])
    rpath.Biomass = np.array([1.0, 1.0, 0.0])
    mti = np.array([[0.0, 0.3, 0.4], [0.4, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ks = keystoneness_index(rpath, mti=mti)
    assert ks[0] == pytest.approx(np.log10(0.3 * 0.5))  # 0.4 on the fleet left out
    assert np.isnan(ks[2])
