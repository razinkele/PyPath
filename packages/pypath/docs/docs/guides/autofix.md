# Autofix: Diagnosing Ecosim Crashes, and What the Repair Changes

When an Ecosim run crashes (groups going to zero) or explodes (biomass
growing without bound), the `autofix` module looks for the usual causes in
the balanced model and the scenario's parameters. It can also change the
parameters. This page describes both, and what the change does to a run.

!!! warning "The repair breaks a healthy model"
    `autofix_parameters` caps `QQ` at 3. `QQ` holds each feeding link's flow
    at balance (t/km2 per year), so the cap takes away most of the food on
    every link that carries more than 3, and the scenario leaves the balance
    it was built from. The three example models shipped with PyPath stay
    within 1 % of their start for ten years when left alone. After the
    repair, every living group of two of them, and more than half of the
    third's, end the ten years below half their start (see
    [What the repair changes](#what-the-repair-changes)). Use the diagnosis
    freely; treat the repair as an experiment, and compare the run with the
    one before it.

## Diagnosing Crash Causes

`diagnose_crash_causes` inspects the balanced Ecopath model and the Ecosim
parameters:

```python
from pypath import rpath
from pypath.core.autofix import diagnose_crash_causes
from pypath.examples import example_ecosim_scenario, load_example_model

model = rpath(load_example_model("Central_Baltic"))
scenario = example_ecosim_scenario("Central_Baltic", years=range(1, 11))

diagnosis = diagnose_crash_causes(model, scenario.params)
for kind in ("critical", "warnings", "recommendations"):
    print(kind, len(diagnosis[kind]))
for issue in diagnosis["critical"] + diagnosis["warnings"]:
    print(issue["type"], "-", issue["message"], "-", issue["fix"])
```

The report has three lists. A group in it is numbered as in Ecosim: 1 is the
model's first group.

### Critical Issues

Problems very likely to cause crashes:

| Type | Meaning |
|------|---------|
| `ee_too_high` | Ecotrophic efficiency above 1: more of the group is eaten and caught than it produces |
| `incomplete_diet` | A consumer's diet sums to less than 0.9 (for a mixotroph, of the part it feeds for) |

### Warnings

Problems that may cause instability under certain conditions:

| Type | Meaning |
|------|---------|
| `low_biomass` | A group's balanced biomass is below 0.001 |
| `high_vulnerability` | A link's vulnerability (`VV`) is above 10: strong top-down control |
| `unrealistic_qb_pb` | Q/B over P/B is outside 2 to 20, that is, gross efficiency P/Q is outside 0.05 to 0.5 |

### Recommendations

| Type | Meaning |
|------|---------|
| `high_qq` | A link's `QQ` is above 5. `QQ` is the link's flow at balance, so this lists every link that carries more than 5 t/km2 per year: on its own it says nothing against the model |

## What the Repair Changes

`autofix_parameters` returns a changed copy of the parameters and a record of
what it did:

```python
import copy

from pypath import rsim_run
from pypath.core.autofix import autofix_parameters

fixed_params, result = autofix_parameters(model, scenario.params)

print(f"Success: {result.success}")
print(f"Changes: {len(result.fixes_applied)}")
for fix in result.fixes_applied[:5]:
    print(f"  {fix}")

# Compare a run before the changes with one after them
before = rsim_run(scenario)
changed = copy.deepcopy(scenario)
changed.params = fixed_params
after = rsim_run(changed)

living = slice(1, scenario.params.NUM_LIVING + 1)
kept = before.out_Biomass[-1, living] / before.out_Biomass[0, living]
left = after.out_Biomass[-1, living] / after.out_Biomass[0, living]
print(f"untouched: {kept.min():.3f} to {kept.max():.3f} of the start")
print(f"repaired:  {(left < 0.5).sum()} of {left.size} groups below half")
```

For this example: 145 changes; untouched, every living group ends the ten
years between 0.991 and 1.004 of its start; after the repair all 20 are below
half.

On the three shipped examples, each run for ten years with the default
method:

| Example | Changes | `QQ` capped | `DD` reset | Biomass raised | Living groups below half their start |
|---------|---------|-------------|------------|----------------|--------------------------------------|
| Central Baltic | 145 | 46 | 98 | 1 | all 20 |
| Curonian Lagoon | 80 | 15 | 64 | 1 | all 18 |
| Lithuanian coast | 302 | 17 | 281 | 4 | more than half of 43 |

Taken one at a time:

- **The cap on `QQ` alone gives the same collapse.**
- **The `DD` reset alone leaves these runs where they were.** `DD` is the
  handling time of a link, 1000 by default, and at balance its term in the
  consumption equation is 1 whatever `DD` is. Set to 2 it changes how
  consumption answers once biomasses have moved: a predator's intake then
  rises less than in proportion to its prey.
- **The raised biomass alone moves the groups it touches.** A reference
  biomass is the group's balanced biomass; a run measures the group against
  it. Raised from below 0.001 to 0.001, it sends one group of the Central
  Baltic example to about half its start, one of the Curonian Lagoon's to
  about 0.8, and in the Lithuanian coast example moves eight groups by more
  than 1 %.

| Step | What it changes | `aggressive=True` |
|------|-----------------|-------------------|
| Vulnerability | `VV` above 5 is set to 5 | above 3, to 3 |
| Low biomass | a reference biomass (`B_BaseRef`) between 0 and 0.001 is raised to 0.001 | the same |
| Base flows | `QQ` above 3 is set to 3 | above 2, to 2 |
| Handling time | `DD` above 5 is set to 2, and below 0.5 to 1; the default of 1000 is therefore set to 2 on every link | the same |

An EE above 1 cannot be mended in the Ecosim parameters: it is listed in
`result.warnings`, `result.success` is then False, and the model needs
rebalancing.

`autofix_parameters(model, scenario.params, aggressive=True)` uses the lower
caps.

## Diagnosis and Repair in One Call

`validate_and_fix_scenario` runs the diagnosis and, when it finds a critical
issue or a warning (a recommendation is not enough), applies the repair to
the scenario it is given. Pass `auto_fix=False` to have the report only:

```python
from pypath.core.autofix import validate_and_fix_scenario

checked, report = validate_and_fix_scenario(
    copy.deepcopy(scenario), model, auto_fix=False, verbose=False
)
print(report["valid"], len(report["issues"]), len(report["fixes"]))
```

`report["valid"]` is False while a critical issue is left; `report["issues"]`
lists the critical ones and `report["fixes"]` the changes made.

## API Reference

See [Core API: Autofix](../api/core.md#autofix-stability-diagnostics) for
complete function signatures and parameter details.
