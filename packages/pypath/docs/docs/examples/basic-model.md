# Basic Model Example

This guide walks through creating, balancing, and simulating a simple
Ecopath with Ecosim model using the PyPath API.

## Creating Model Parameters

Use `create_rpath_params` to define your food web structure. Each group
needs a name and a type code:

- `0` = consumer (heterotroph)
- `1` = producer (autotroph)
- `2` = detritus
- `3` = fleet (fishing gear)

```python
from pypath import create_rpath_params, rpath, rsim_scenario, rsim_run

# Define a simple 5-group food web
params = create_rpath_params(
    groups=["Phytoplankton", "Zooplankton", "Small Fish", "Detritus", "Fleet"],
    types=[1, 0, 0, 2, 3],
)
```

`params.model` is a table with a row per group, in the order given, and
`params.diet` a table with a row per prey and a column per living group.

## Setting Ecopath Parameters

Fill in the model table with biomass, production and consumption for each
group. Row numbers follow the order defined in `groups` above.

```python
# Biomass (t/km2)
params.model.loc[0, "Biomass"] = 10.0   # Phytoplankton
params.model.loc[1, "Biomass"] = 5.0    # Zooplankton
params.model.loc[2, "Biomass"] = 2.0    # Small Fish
params.model.loc[3, "Biomass"] = 100.0  # Detritus

# Production/Biomass ratios (yr-1)
params.model.loc[0, "PB"] = 200.0  # Phytoplankton: high turnover
params.model.loc[1, "PB"] = 50.0   # Zooplankton
params.model.loc[2, "PB"] = 1.0    # Small Fish: low turnover

# Consumption/Biomass ratios (yr-1, consumers only)
params.model.loc[1, "QB"] = 150.0  # Zooplankton
params.model.loc[2, "QB"] = 5.0    # Small Fish

# Share of the food that is not assimilated (consumers only)
params.model.loc[1, "Unassim"] = 0.2
params.model.loc[2, "Unassim"] = 0.2
```

Ecotrophic efficiency (EE), the fraction of a group's production that is
eaten or caught in the system, is left empty here: with biomass and P/B
given, Ecopath works it out. Give EE in place of the biomass (or of P/B) for
a group whose biomass (or P/B) is the unknown. Every consumer needs its Q/B.

## Where Dead Matter Goes

The model table has a column for each detritus group. It holds the share of
each group's dead matter and egested food that goes to that pool; a fleet's
row holds the share of its discards.

```python
params.model.loc[[0, 1, 2], "Detritus"] = 1.0  # the three living groups
params.model.loc[3, "Detritus"] = 0.0          # Detritus keeps what it has
params.model.loc[4, "Detritus"] = 1.0          # the fleet's discards
```

Without it the detritus pool receives nothing: `rpath` warns, and in a
simulation the pool empties.

## Setting the Diet Matrix

The diet matrix defines who eats whom. Each column is a predator, each
row is a prey (the last row is food imported from outside the system).
Column values should sum to 1.0.

```python
# Rows: Phytoplankton, Zooplankton, Small Fish, Detritus, Import
# Zooplankton eats 90% phytoplankton and 10% detritus
params.diet["Zooplankton"] = [0.9, 0.0, 0.0, 0.1, 0.0]

# Small Fish eats 100% zooplankton
params.diet["Small Fish"] = [0.0, 1.0, 0.0, 0.0, 0.0]
```

## Setting the Catch

Each fleet has a column of landings (t/km2 per year) and one of discards
(`"Fleet.disc"`):

```python
params.model.loc[2, "Fleet"] = 0.5  # the fleet lands Small Fish
```

## Balancing the Model (Ecopath)

The `rpath()` function solves the mass-balance equations, filling in
the missing parameter of each group.

```python
model = rpath(params)
print(model)            # Groups and status
print(model.summary())  # Trophic level, biomass, P/B, Q/B, EE per group
```

A balanced model has every EE between 0 and 1. Here they come out as 0.34
(Phytoplankton), 0.04 (Zooplankton) and 0.25 (Small Fish).

## Running a Dynamic Simulation (Ecosim)

Create a scenario from the balanced model and run a 50-year simulation.

```python
# Create a 50-year Ecosim scenario
scenario = rsim_scenario(model, params, years=range(1, 51))

# Run with RK4 (the default) or with Rpath's Adams-Bashforth method ("AB")
output = rsim_run(scenario)

# Monthly biomass: 601 rows (the start and 600 months), 6 columns
print(output.out_Biomass.shape)
```

Column 0 of an output table is a placeholder called "Outside"; the groups
follow from column 1 (`scenario.params.spname` lists the names).
`output.annual_Biomass` and `output.annual_Catch` have a row per year. With
nothing changed the run stays at the balanced biomass.

`method="AB"` follows Rpath's Adams-Bashforth run: the 2-step formula,
Rpath's biomass bounds, and its fast equilibrium for NoIntegrate groups
(detritus, fast-turnover species). Use it to compare with an Rpath run made
with `method = "AB"`. EwE 6 integrates with RK4 only, so compare with EwE on
the default.

## Applying Fishing Pressure

Use `adjust_fishing` to change what the scenario forces. `"ForcedEffort"` is
a fleet's effort relative to the balanced model, by month; `"ForcedFRate"` a
group's fishing mortality, and `"ForcedCatch"` its catch, by year.

```python
from pypath import adjust_fishing

# Double the fleet's effort from year 10 to year 30
adjust_fishing(
    scenario, parameter="ForcedEffort", group="Fleet",
    sim_year=range(10, 31), value=2.0,
)

fished = rsim_run(scenario)
```

Small Fish falls from 2.0 to about 1.2 t/km2 while the effort is doubled, and
recovers afterwards.

## Adjusting Vulnerability

Vulnerability parameters control the functional response shape:

- `v = 1.0`: pure donor-controlled (prey availability limits consumption)
- `v = 2.0`: mixed (default)
- `v > 10`: approaching recipient-controlled (predator abundance drives
  consumption)

```python
from pypath import set_vulnerability

# Make Zooplankton highly vulnerable to Small Fish predation
set_vulnerability(scenario, predator="Small Fish", prey="Zooplankton", value=5.0)

steeper = rsim_run(scenario)
```

Both groups are named; `set_handling_time` takes the same arguments.

## Loading from EcoBase

Download published models from the EcoBase online repository:

<!-- not run: needs the network (EcoBase's web service) -->

```python
from pypath import search_ecobase_models, get_ecobase_model, ecobase_to_rpath

# Search for Baltic Sea models
results = search_ecobase_models("Baltic Sea")
print(results)

# Download and convert a specific model
model_data = get_ecobase_model(model_id=123)
ecobase_params = ecobase_to_rpath(model_data)
```

## Loading from EwE Database

Read models from EwE's native Access database format. For the full guide,
see [EwE Database Loading](ewe-database.md).

<!-- not run: needs an EwE database of your own -->

```python
from pypath import read_ewemdb, rpath

# Option A: Load just Ecopath parameters
ewe_params = read_ewemdb("path/to/model.eweaccdb")
ewe_model = rpath(ewe_params)
```

For Ecosim simulations, load a complete scenario with all EwE settings
(vulnerability overrides, foraging time adjustments, time series, forcing):

<!-- not run: needs an EwE database of your own -->

```python
from pypath.io.ewemdb import ecosim_scenario_from_ewemdb
from pypath import rsim_run

# Option B: Load a ready-to-run Ecosim scenario, by its number or name
ewe_scenario = ecosim_scenario_from_ewemdb("path/to/model.eweaccdb", scenario=1)
ewe_output = rsim_run(ewe_scenario)  # RK4, as EwE 6 integrates
```

## Diagnosing Unstable Models

If groups crash or biomass explodes, look at what the diagnosis finds:

```python
from pypath.core.autofix import diagnose_crash_causes

diagnosis = diagnose_crash_causes(model, scenario.params)
for issue in diagnosis["critical"] + diagnosis["warnings"]:
    print(issue["type"], "-", issue["message"])
```

The module can also change the parameters (`autofix_parameters`). See the
[Autofix Guide](../guides/autofix.md) before using it: it changes values that
come from the balance too.

## Saving to and Loading from CSV Files

`write_rpath_params` writes a model as CSV files in Rpath's layout and
`read_rpath_params` reads such files:

```python
from pypath import read_rpath_params, write_rpath_params

# Writes basic_model.csv, basic_diet.csv and basic_pedigree.csv
write_rpath_params(params, "basic", ".")

again = read_rpath_params(
    model_file="basic_model.csv",
    diet_file="basic_diet.csv",
    pedigree_file="basic_pedigree.csv",  # optional
)
```

A model with multi-stanza groups has two more files, read with
`stanza_group_file` and `stanza_file`.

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
