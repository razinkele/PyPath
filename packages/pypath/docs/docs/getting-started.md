# Getting Started with PyPath

## Installation

Install PyPath from conda (Python 3.11 or later):

```bash
micromamba create -n pypath -c razinka -c conda-forge python=3.12 pypath-ewe numba
micromamba activate pypath
```

`numba` is optional; with it Ecosim runs are compiled (a few options still use the Python step, such as immigration forcing (`ForcedImmig`) and the older `rsim_run(mediation=...)` functions; runs with IBM groups compile the step but not the month loop). Do not use
`pip install pypath-ewe`: PyPI only has an early 0.3.0 build. See
[Installation](installation.md) for the optional packages, the web app and
installing from source.

## Your First Model

### 1. Create Parameters

A model is a table of groups, a diet matrix and what the fleets take. The
example has a producer, two consumers, a detritus pool and one fleet:

```python
import numpy as np

from pypath import create_rpath_params

params = create_rpath_params(
    groups=["Phytoplankton", "Zooplankton", "Small Fish", "Detritus", "Fleet"],
    types=[1, 0, 0, 2, 3],  # 1=producer, 0=consumer, 2=detritus, 3=fleet
)

# One value per group, in the order of `groups`; np.nan where a group has none.
params.model["Biomass"] = [10.0, 5.0, 2.0, 100.0, np.nan]  # t/km2
params.model["PB"] = [200.0, 50.0, 1.0, np.nan, np.nan]  # production / biomass, per year
params.model["QB"] = [np.nan, 150.0, 5.0, np.nan, np.nan]  # consumption / biomass
params.model["Unassim"] = [0.0, 0.2, 0.2, 0.0, np.nan]  # share of the food not assimilated
# Where dead matter, egested food and discards go: all of it to Detritus.
params.model["Detritus"] = [1.0, 1.0, 1.0, 0.0, 1.0]

# Who eats whom: a column per consumer, each summing to 1 over its prey.
# The rows are Phytoplankton, Zooplankton, Small Fish, Detritus, Import.
params.diet["Zooplankton"] = [0.9, 0.0, 0.0, 0.1, 0.0]
params.diet["Small Fish"] = [0.0, 1.0, 0.0, 0.0, 0.0]

# The fleet lands 0.5 t/km2 of Small Fish a year.
params.model["Fleet"] = [0.0, 0.0, 0.5, 0.0, np.nan]
```

The ecotrophic efficiency (EE), the share of a group's production that the
model uses, is left empty. Of biomass, P/B and EE give two for each living
group and Ecopath works out the third; every consumer also needs its Q/B.

### 2. Balance the Model (Ecopath)

```python
from pypath import rpath

model = rpath(params)
print(model.summary())
```

The summary lists each group's trophic level and the EE that Ecopath worked
out: 0.34 for Phytoplankton, 0.04 for Zooplankton and 0.25 for Small Fish. An
EE above 1 would mean more of a group is eaten and caught than it produces.

### 3. Run Dynamic Simulation (Ecosim)

```python
from pypath import rsim_scenario, rsim_run

scenario = rsim_scenario(model, params, years=range(1, 51))
output = rsim_run(scenario)

# Monthly biomass: a row for the start and one per month, a column per group
print(output.out_Biomass.shape)  # (601, 6)
```

Column 0 of every output table is a placeholder called "Outside"; the groups
follow from column 1 in the model's order (`scenario.params.spname` has the
names). `output.annual_Biomass` and `output.annual_Catch` hold a row per year.
With nothing changed, the run stays at the balanced biomass.

### 4. Choosing an Integration Method

PyPath has two monthly integration methods, RK4 and Adams-Bashforth:

```python
# Runge-Kutta 4 (default): the method of EwE 6, and one of Rpath's two
output_rk4 = rsim_run(scenario, method="RK4")

# Adams-Bashforth 2-step: Rpath's other method
output_ab = rsim_run(scenario, method="AB")
```

The `AB` method follows Rpath's Adams-Bashforth run: the 2-step formula,
with Rpath's biomass bounds and its fast equilibrium for NoIntegrate groups
(detritus, fast-turnover species). Use it to compare with an Rpath run made
with `method = "AB"`. EwE 6 integrates with RK4 only, so compare with EwE on
the default.

It also has continuous solvers from SciPy: `method="lsoda"` (the choice for
stiff models), `"dop853"`, `"radau"` or `"bdf"`. Their settings go in
`solver_options`, and the run reports on them in `output.solver_info`.

### Which rules the run follows

A model read from an EwE database follows EwE's conventions
(`compat="ewe"`); one built in Python or from CSV files follows Rpath's
(`compat="rpath"`). The rule for fast-turnover groups in Ecosim follows the
same choice. To set it yourself:

```python
scenario_ewe = rsim_scenario(
    model, params, years=range(1, 51), fast_group_rule="ewe"
)
```

### 5. Pre-Balance Diagnostics

Before balancing, the pre-balance (PREBAL) checks look at the entered values
across trophic levels:

```python
from pypath.analysis.prebalance import (
    generate_prebalance_report,
    print_prebalance_summary,
)

report = generate_prebalance_report(params)
print_prebalance_summary(report)
```

## Loading Existing Models

### From the examples shipped with PyPath

```python
from pypath.examples import list_example_models, load_example_model

for example in list_example_models():
    print(example.name, "-", example.title)

baltic = load_example_model("central_baltic")
```

See [Example Models](examples/example-models.md).

### From EcoBase

<!-- not run: needs the network (EcoBase's web service) -->

```python
from pypath import search_ecobase_models, get_ecobase_model, ecobase_to_rpath

results = search_ecobase_models("Baltic Sea")
model_data = get_ecobase_model(model_id=123)
ecobase_params = ecobase_to_rpath(model_data)
```

### From EwE Database (.eweaccdb)

Load Ecopath parameters and optionally create a ready-to-run Ecosim
scenario with all scenario settings (vulnerability overrides, foraging
time adjustments, time series, forcing functions):

<!-- not run: needs an EwE database of your own -->

```python
from pypath import read_ewemdb, rpath, rsim_run
from pypath.io.ewemdb import ecosim_scenario_from_ewemdb

# Option A: Load just Ecopath parameters
ewe_params = read_ewemdb("path/to/model.eweaccdb")
ewe_model = rpath(ewe_params)

# Option B: Load a complete Ecosim scenario (recommended for EwE models),
# by its number or its name in the database
ewe_scenario = ecosim_scenario_from_ewemdb("path/to/model.eweaccdb", scenario=1)
ewe_output = rsim_run(ewe_scenario)  # RK4, as EwE 6 integrates
```

`ecosim_scenario_from_ewemdb` reads the scenario's vulnerability matrix,
foraging time adjustments, forced biomass time series, fishing effort, and
environmental forcing directly from the database. This is the recommended
way to reproduce EwE simulation results.

### From CSV Files

`write_rpath_params` saves a model as CSV files in Rpath's layout, and
`read_rpath_params` reads such files:

```python
from pypath import read_rpath_params, write_rpath_params

# Writes tutorial_model.csv, tutorial_diet.csv and tutorial_pedigree.csv
write_rpath_params(params, "tutorial", ".")

again = read_rpath_params(
    model_file="tutorial_model.csv",
    diet_file="tutorial_diet.csv",
    pedigree_file="tutorial_pedigree.csv",  # optional
)
```

A model with multi-stanza groups also has `stanza_group_file` and
`stanza_file`.

## Exporting Models to EwE Format

Export your model as a CSV bundle, which works on any system:

```python
from pypath.io.ewe_writer import write_ewemdb

write_ewemdb(params, "my_model.ewecsv.zip", backend="csv")
```

or as a native EwE 6.6+ database for the EwE desktop application. That needs
Windows and the Access ODBC driver:

<!-- not run: needs Windows and the Access ODBC driver -->

```python
write_ewemdb(params, "my_model.eweaccdb")

# Include Ecosim scenarios
write_ewemdb(params, "my_model.eweaccdb", scenarios=[scenario])
```

## Applying Fishing Pressure

`adjust_fishing` changes what a scenario forces. `ForcedEffort` is a fleet's
effort relative to the balanced model (1 everywhere at first), by month:

```python
from pypath import adjust_fishing

# Double the fleet's effort from year 10 to year 30
adjust_fishing(
    scenario, parameter="ForcedEffort", group="Fleet",
    sim_year=range(10, 31), value=2.0,
)

fished = rsim_run(scenario)
```

Small Fish falls from 2.0 to about 1.2 t/km2 while the effort is doubled and
returns to 2.0 once it is back at 1. `"ForcedFRate"` sets a group's fishing
mortality by year instead, and `"ForcedCatch"` its catch.

## Adjusting Vulnerability

Vulnerability parameters control the functional response shape:

- `v = 1.0`: pure donor-controlled (prey availability limits consumption)
- `v = 2.0`: mixed control (default)
- `v > 10`: approaching recipient-controlled (predator abundance drives consumption)

```python
from pypath import set_vulnerability

# Make Zooplankton highly vulnerable to Small Fish predation
set_vulnerability(scenario, predator="Small Fish", prey="Zooplankton", value=5.0)

steeper = rsim_run(scenario)
```

With the higher vulnerability Small Fish compensates less for the same
fishing: it falls to about 0.4 t/km2 by year 30.

## Plotting Results

```python
import matplotlib.pyplot as plt

# Biomass relative to the start, for the living groups
names = scenario.params.spname
for column in range(1, scenario.params.NUM_LIVING + 1):
    series = fished.out_Biomass[:, column]
    plt.plot(series / series[0], label=names[column])

plt.xlabel("Month")
plt.ylabel("Biomass relative to the start")
plt.legend()
plt.title("Ecosim Biomass Trajectories")
plt.show()
```

## Development Setup

```bash
git clone https://github.com/razinkele/PyPath.git
cd PyPath
pip install -e "packages/pypath[all]"
pytest packages/pypath/tests -q -m "not integration and not slow"
```

The web app needs one more step before it installs from source: see
[Installation](installation.md#from-source).

## Diagnosing Unstable Models

If a simulation crashes or gives unrealistic results, `diagnose_crash_causes`
looks at the balanced model and the scenario's parameters for the usual
causes:

```python
from pypath.core.autofix import diagnose_crash_causes

diagnosis = diagnose_crash_causes(model, scenario.params)
for issue in diagnosis["critical"] + diagnosis["warnings"]:
    print(issue["type"], "-", issue["message"])
```

The same module can change the parameters for you (`autofix_parameters`).
Read the [Autofix Guide](guides/autofix.md) first: it also changes values
that come from the balance, so a run after it starts from another model.

## What's New

See [What's new since 1.0](whats-new.md) for what was added after 1.0, and
the [changelog](https://github.com/razinkele/PyPath/blob/main/packages/pypath/CHANGELOG.md)
for each release.

## Next Steps

- [Basic Model Example](examples/basic-model.md) — Detailed walkthrough
- [EwE Database Loading](examples/ewe-database.md) — Load native EwE models
- [Spatial Modeling](examples/spatial.md) — Ecospace setup
- [Individual-Based Model](examples/ibm.md) — IBM coupling
- [Autofix Guide](guides/autofix.md) — Crash diagnostics, and what the repair changes
- [API Reference](api/core.md) — Full API docs
- [Time Series & Calibration](api/core.md#time-series-calibration) — Fitting to observed data
- [Mediation Functions](api/core.md#mediation-functions) — Trophic mediation
- [Monte Carlo & Sensitivity](api/core.md#monte-carlo-sampling) — Uncertainty analysis

