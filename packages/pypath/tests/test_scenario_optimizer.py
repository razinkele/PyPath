"""Tests for Phase 1C.3 scenario optimization utilities."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from pypath.analysis.scenario_optimizer import (
    ObjectiveSpec,
    ScenarioCandidate,
    ScenarioOptimizer,
    make_spatial_management_evaluator,
)


def test_scenario_optimizer_rank_respects_goal_direction():
    objectives = [
        ObjectiveSpec("benefit", weight=1.0, goal="maximize"),
        ObjectiveSpec("cost", weight=0.5, goal="minimize"),
    ]

    values = {
        "A": {"benefit": 10.0, "cost": 5.0, "collapse_risk": 0.2},
        "B": {"benefit": 9.0, "cost": 1.0, "collapse_risk": 0.1},
    }

    optimizer = ScenarioOptimizer(objectives, evaluator=lambda c: values[c.name])
    ranked = optimizer.rank(
        [
            ScenarioCandidate(name="A", controls={"effort_scale": 1.0}),
            ScenarioCandidate(name="B", controls={"effort_scale": 0.8}),
        ]
    )

    assert ranked[0].name == "B"
    assert ranked[0].aggregate_score > ranked[1].aggregate_score


def test_scenario_optimizer_infeasible_penalty_applied():
    objectives = [
        ObjectiveSpec("benefit", weight=1.0, goal="maximize", min_value=0.0),
        ObjectiveSpec("risk", weight=1.0, goal="minimize", max_value=0.3),
    ]

    values = {
        "safe": {"benefit": 2.0, "risk": 0.2, "collapse_risk": 0.2},
        "unsafe": {"benefit": 100.0, "risk": 0.9, "collapse_risk": 0.9},
    }

    optimizer = ScenarioOptimizer(objectives, evaluator=lambda c: values[c.name])
    ranked = optimizer.rank(
        [
            ScenarioCandidate(name="unsafe", controls={}),
            ScenarioCandidate(name="safe", controls={}),
        ]
    )

    assert ranked[0].name == "safe"
    assert ranked[0].feasible is True
    assert ranked[1].feasible is False


def test_optimize_grid_enumerates_all_combinations():
    objectives = [ObjectiveSpec("score", weight=1.0, goal="maximize")]

    optimizer = ScenarioOptimizer(
        objectives,
        evaluator=lambda c: {
            "score": c.controls["x"] - c.controls["y"],
            "collapse_risk": 0.0,
        },
    )

    ranked = optimizer.optimize_grid(
        {"x": [1.0, 2.0], "y": [0.0, 1.0]}, name_prefix="grid"
    )
    assert len(ranked) == 4
    assert ranked[0].controls == {"x": 2.0, "y": 0.0}


def test_spatial_management_evaluator_runs(spatial_scenario, single_patch_ecospace):
    scenario, _ = spatial_scenario
    evaluator = make_spatial_management_evaluator(
        scenario,
        single_patch_ecospace,
        years=range(1, 3),
    )

    metrics = evaluator(
        ScenarioCandidate(name="baseline", controls={"effort_scale": 1.0})
    )

    assert set(metrics.keys()) == {
        "final_biomass",
        "mean_biomass",
        "catch_total",
        "collapse_risk",
    }
    assert np.isfinite(metrics["final_biomass"])
    assert 0.0 <= metrics["collapse_risk"] <= 1.0


def test_the_spatial_evaluator_gives_no_catch_figure(
    spatial_scenario, single_patch_ecospace
):
    """A run on a grid computes no catch (docs/parity/deviations.md, row B5),
    and the evaluator summed that run's empty table into a catch of 0."""
    scenario, _ = spatial_scenario
    evaluator = make_spatial_management_evaluator(
        scenario, single_patch_ecospace, years=range(1, 3)
    )

    metrics = evaluator(ScenarioCandidate(name="base", controls={"effort_scale": 1.0}))

    assert math.isnan(metrics["catch_total"])
    assert np.isfinite(metrics["final_biomass"])


class _Run:
    """What the evaluator reads of a run."""

    def __init__(self, out_biomass):
        self.out_Biomass = np.asarray(out_biomass, dtype=float)


def test_the_spatial_evaluator_counts_living_groups_only(
    spatial_scenario, single_patch_ecospace, monkeypatch
):
    """The run's table has a column for the detritus pool and one for the
    fleet after the living groups. Neither is biomass that can collapse: a
    detritus pool that empties and a fleet's column of zeros made one group
    in five of what is one living group in three."""
    scenario, _ = spatial_scenario
    assert (scenario.params.NUM_LIVING, scenario.params.NUM_DEAD) == (3, 1)
    #        Outside  Phyto  Zoo  Fish   Det  Fleet
    table = [
        [1.0, 10.0, 5.0, 2.0, 100.0, 0.0],
        [1.0, 10.0, 5.0, 1.0, 50.0, 0.0],
        [1.0, 12.0, 6.0, 0.2, 0.0, 0.0],
    ]
    monkeypatch.setattr(
        "pypath.spatial.integration.rsim_run_spatial", lambda *a, **k: _Run(table)
    )
    evaluator = make_spatial_management_evaluator(scenario, single_patch_ecospace)

    metrics = evaluator(ScenarioCandidate(name="c", controls={}))

    assert metrics["collapse_risk"] == pytest.approx(1 / 3)
    assert metrics["final_biomass"] == pytest.approx(12.0 + 6.0 + 0.2)
    assert metrics["mean_biomass"] == pytest.approx((17.0 + 16.0 + 18.2) / 3)


def test_the_spatial_evaluator_s_biomass_is_the_living_groups_of_its_run(
    spatial_scenario, single_patch_ecospace
):
    """On this model the detritus pool was 95 % of the figure."""
    from pypath.spatial.integration import rsim_run_spatial

    scenario, _ = spatial_scenario
    living = slice(1, scenario.params.NUM_LIVING + 1)
    run = rsim_run_spatial(
        copy.deepcopy(scenario),
        ecospace=copy.deepcopy(single_patch_ecospace),
        years=range(1, 3),
    )
    evaluator = make_spatial_management_evaluator(
        scenario, single_patch_ecospace, years=range(1, 3)
    )

    metrics = evaluator(ScenarioCandidate(name="c", controls={}))

    assert metrics["final_biomass"] == pytest.approx(run.out_Biomass[-1, living].sum())
    assert metrics["mean_biomass"] == pytest.approx(
        run.out_Biomass[:, living].sum(axis=1).mean()
    )


def test_an_objective_that_is_not_a_number_is_refused():
    def evaluator(candidate):
        return {"catch_total": float("nan"), "final_biomass": 3.0}

    optimizer = ScenarioOptimizer(
        [ObjectiveSpec("final_biomass"), ObjectiveSpec("catch_total")], evaluator
    )

    with pytest.raises(ValueError, match="catch_total.*plan A"):
        optimizer.evaluate(ScenarioCandidate(name="plan A", controls={}))


def test_a_metric_that_is_not_a_number_is_no_obstacle_when_nobody_asks_for_it():
    def evaluator(candidate):
        return {"catch_total": float("nan"), "final_biomass": candidate.controls["x"]}

    optimizer = ScenarioOptimizer([ObjectiveSpec("final_biomass")], evaluator)

    ranked = optimizer.optimize_grid({"x": [1.0, 3.0, 2.0]})

    assert [s.objectives["final_biomass"] for s in ranked] == [3.0, 2.0, 1.0]


def test_an_infinite_objective_is_still_ranked():
    """An evaluator may use infinity as a penalty: only NaN is refused."""

    def evaluator(candidate):
        x = candidate.controls["x"]
        return {"yield": float("-inf") if x == 2.0 else x}

    optimizer = ScenarioOptimizer([ObjectiveSpec("yield")], evaluator)

    ranked = optimizer.optimize_grid({"x": [1.0, 2.0, 3.0]})

    assert [s.controls["x"] for s in ranked] == [3.0, 1.0, 2.0]
