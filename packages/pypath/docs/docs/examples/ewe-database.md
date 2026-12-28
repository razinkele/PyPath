# Loading Native EwE Databases

This guide shows how to load and run models from Ecopath with Ecosim's
native `.eweaccdb` database format. This is the recommended workflow
when working with existing EwE models.

## Prerequisites

Loading an EwE database needs a way to read Microsoft Access files:

- **Windows**: the Access ODBC driver (it comes with Microsoft Access or the
  Access Database Engine) and the `pyodbc` package (`pip install "pypath-ewe[ewedb]"`)
- **Linux/macOS**: Install `mdbtools` (`conda install -c conda-forge mdbtools`, `apt install mdbtools` or `brew install mdbtools`)

A model converted to SQLite needs neither (see [EwE databases in SQLite](#ewe-databases-in-sqlite)).

## Quick Start: One-Line Scenario Loading

The fastest way to get a running Ecosim simulation from an EwE database:

```python
from pypath import rsim_run
from pypath.io.ewemdb import ecosim_scenario_from_ewemdb

# Load scenario 16 (calibrated) with its Ecosim settings
scenario = ecosim_scenario_from_ewemdb("LT2022_model.eweaccdb", scenario=16)
output = rsim_run(scenario)

# Annual biomass: a row for each year, a column for each group after "Outside"
print(output.annual_Biomass.shape)
```

`ecosim_scenario_from_ewemdb` reads from the database in a single call:

- Ecopath parameters (biomass, diet, stanzas)
- Ecopath mass-balance (calls `rpath()` internally)
- Ecosim scenario settings (time span, integration step)
- Vulnerability matrix overrides per predator-prey link
- Foraging time adjustments per group
- The fleets' effort shapes
- Environmental forcing functions

The series of a time-series dataset that drive a run in EwE (forced
biomass, effort, fishing mortality) are applied when you name the dataset,
`timeseries_dataset=ID` (an ID of the `EcosimTimeSeriesDataset` table). The
scenario tables do not say which dataset was loaded in EwE.

`rsim_run` integrates with RK4 by default, as EwE 6 does.

## Step-by-Step: Ecopath Only

If you only need Ecopath (no Ecosim):

```python
from pypath import read_ewemdb, rpath

# Load just Ecopath parameters
params = read_ewemdb("model.eweaccdb")

# Balance the model
model = rpath(params)

# Inspect results
print(f"Groups: {model.NUM_GROUPS}")
print(f"Living: {model.NUM_LIVING}")
for i in range(model.NUM_GROUPS):
    print(f"  {model.Group[i]:20s}  B={model.Biomass[i]:.4f}  EE={model.EE[i]:.4f}")
```

## Exploring Database Contents

### List Available Tables

```python
from pypath.io.ewemdb import list_ewemdb_tables

tables = list_ewemdb_tables("model.eweaccdb")
print(f"{len(tables)} tables found")
for t in sorted(tables):
    print(f"  {t}")
```

### Read Any Table

```python
from pypath.io.ewemdb import read_ewemdb_table

# List available Ecosim scenarios
scenarios = read_ewemdb_table("model.eweaccdb", "EcosimScenario")
print(scenarios[["ScenarioID", "ScenarioName", "TotalTime"]])

# Read the vulnerability matrix for scenario 16
vv = read_ewemdb_table("model.eweaccdb", "EcosimScenarioForcingMatrix")
print(f"{len(vv)} predator-prey vulnerability entries")

# Read time series data
ts = read_ewemdb_table("model.eweaccdb", "EcosimTimeSeries")
print(f"{len(ts)} time series records")
```

### Get Model Metadata

```python
from pypath.io.ewemdb import get_ewemdb_metadata

meta = get_ewemdb_metadata("model.eweaccdb")
print(f"Model: {meta.get('name', 'unknown')}")
print(f"Description: {meta.get('description', '')}")
```

## Running Multiple Scenarios

EwE databases often contain multiple Ecosim scenarios (e.g., uncalibrated
baseline, calibrated fit, management projections):

```python
from pypath.io.ewemdb import ecosim_scenario_from_ewemdb, read_ewemdb_table
from pypath import rsim_run

# List scenarios
scenarios_df = read_ewemdb_table("model.eweaccdb", "EcosimScenario")
print(scenarios_df[["ScenarioID", "ScenarioName"]])

# Run scenario 1 (baseline, uncalibrated)
scen1 = ecosim_scenario_from_ewemdb("model.eweaccdb", scenario=1)
out1 = rsim_run(scen1)

# Run scenario 16 (calibrated)
scen16 = ecosim_scenario_from_ewemdb("model.eweaccdb", scenario=16)
out16 = rsim_run(scen16)

# Compare results
print(f"Scenario 1  crashed groups: {out1.crashed_groups}")
print(f"Scenario 16 crashed groups: {out16.crashed_groups}")
```

## Diagnosing Unstable Scenarios

If a scenario produces crashes or explosive biomass, ask the diagnosis what
it sees in the model and the scenario:

```python
from pypath import read_ewemdb, rpath, rsim_scenario
from pypath.core.autofix import diagnose_crash_causes

# Load and balance
params = read_ewemdb("model.eweaccdb")
model = rpath(params)

# Build an Ecosim scenario
scenario = rsim_scenario(model, params, years=range(1, 51))

# Diagnose potential issues
report = diagnose_crash_causes(model, scenario.params)
for issue in report["critical"]:
    print(f"CRITICAL: {issue['type']}: {issue['message']}")
for issue in report["warnings"]:
    print(f"WARNING:  {issue['type']}: {issue['message']}")
```

The module's repair, `autofix_parameters`, is not a step to add here: it
changes a healthy scenario too, and a scenario it has changed no longer
starts from the model's balance. Read
[Autofix & Crash Diagnosis](../guides/autofix.md) before using it.

## Comparing with Observed Time Series

A database's time-series datasets hold the observations a scenario was
fitted to. `read_timeseries` reads a dataset and gives each series its
group, by position in the model:

```python
import numpy as np

from pypath import rsim_run
from pypath.io.ewemdb import ecosim_scenario_from_ewemdb, read_timeseries

# Run the scenario under the drivers of time-series dataset 35
scenario = ecosim_scenario_from_ewemdb(
    "model.eweaccdb", scenario=16, timeseries_dataset=35
)
output = rsim_run(scenario)
names = scenario.params.spname

# The dataset's observed biomass series, one value for each year
for series in read_timeseries("model.eweaccdb", dataset=35).observed_biomass:
    if series.group_idx is None:
        continue
    group = series.group_idx + 1  # the group's number in Ecosim
    simulated = output.annual_Biomass[:, group]
    n = min(len(series.values), len(simulated))
    observed = series.values[:n]
    seen = np.isfinite(observed) & (observed > 0)  # a 0 marks a year without data
    if seen.sum() >= 3:
        r = np.corrcoef(observed[seen], simulated[:n][seen])[0, 1]
        print(f"{names[group]:25s} {seen.sum():3d} years  r = {r:5.2f}")
```

In the tables themselves a series is tied to its group through
`EcosimTimeSeriesGroup`, by the group's ID, which is not its position in the
model (see [Common EwE Database Tables](#common-ewe-database-tables)).

## Exporting Models Back to EwE Format

`write_ewemdb` writes a model's tables in the layout of an EwE 6.6+
database.

### Round-Trip: Read, Modify, Write

```python
from pypath.io.ewe_writer import write_ewemdb
from pypath.io.ewemdb import read_ewemdb

# Load existing model
params = read_ewemdb("original_model.eweaccdb")

# Modify parameters
params.model.loc[0, "Biomass"] = 12.5  # Adjust the first group's biomass

# Write back to EwE format
write_ewemdb(params, "modified_model.eweaccdb")
```

With an Access ODBC driver (Windows) this writes an Access database, for the
EwE 6.6+ desktop application to open. Without one it writes the CSV bundle
described next, under the name you gave, and that is not a database: on
Linux and macOS, ask for the bundle and name it as one.

### Export to CSV Bundle (Cross-Platform)

If you don't have the Access ODBC driver (Linux/macOS), use the CSV
bundle format:

```python
write_ewemdb(params, "my_model.ewecsv.zip", backend="csv")
```

The CSV bundle is a ZIP file containing one CSV per EwE table.

### Export with Ecosim Scenarios

```python
from pypath import rpath, rsim_scenario

model = rpath(params)
scenario = rsim_scenario(model, params, years=range(1, 51))

write_ewemdb(params, "with_ecosim.ewecsv.zip", scenarios=[scenario], backend="csv")
```

## EwE databases in SQLite

The EwE repository's `mdb2sqlite` tool copies an Access database into SQLite
with mdb-tools. `access_to_sqlite` runs the same commands; it needs mdb-tools
once, for the conversion (1.0.1 or later also copies the primary keys and
indexes):

```python
from pypath.io import access_to_sqlite, read_ewemdb

path = access_to_sqlite("model.eweaccdb")   # writes model.sqlite beside it
params = read_ewemdb(path)
```

Every EwE reader in `pypath.io.ewemdb` (`read_ewemdb`,
`ecosim_scenario_from_ewemdb` and the others) recognises a SQLite file by its
header and reads it as it reads the Access original, with no mdb-tools or
ODBC driver. `list_sqlite_tables` and `read_sqlite_table` read single
tables.

## Common EwE Database Tables

| Table | Contents |
|-------|----------|
| `EcopathGroup` | Group names, types, biomass, PB, QB, EE |
| `EcopathDietComp` | Diet composition matrix |
| `EcopathStanza` / `StanzaLifeStage` | Multi-stanza group definitions |
| `EcosimScenario` | Scenario names, time spans, settings |
| `EcosimScenarioForcingMatrix` | Vulnerability overrides per pred-prey link (Ecosim `GroupID`s) |
| `EcosimScenarioGroup` | Per-group Ecosim settings (FtimeAdjust, etc.); maps Ecosim `GroupID` to `EcopathGroupID` |
| `EcosimTimeSeries` | Observed time series for calibration |
| `EcosimTimeSeriesGroup` | Time series to group mapping |
| `EcosimShape` / `EcosimShapeTime` | Forcing function shapes |
| `EcosimScenarioPredPreyShape` | Which shape acts on which link, and how (`FunctionType`: 1 search rate, 2 vulnerability, 6 production rate, 8 other mortality, ...) |
| `EcosimShapeFishRate` | Fishing effort time series |

Groups are identified by ID in every scenario table. EwE assigns IDs in
creation order, which is not the model order (`EcopathGroup.Sequence`), so
PyPath resolves them through `EcopathGroup.GroupID` → group name. A
production-rate shape on a producer scales its production only
(`ForcedSearch` on that group); a vulnerability shape scales a prey's
availability (`ForcedPrey`). Stanza growth uses `EcopathGroup.vbK` of the
leading life stage's group, as EwE6 does.

## Curonian Lagoon End-to-End Example

A runnable Curonian workflow example is included at:

- `examples/curonian_model_workflow_example.py`

It auto-selects an available Curonian/LT2022 database, picks a likely
Ecosim scenario, and reports PASS/WARN/FAIL diagnostics for:

- Ecopath balance (with partial-diet aware checks)
- EwE parity for PB/QB/EE/Trophic Level
- Ecosim stability run
- Calibration smoke test (when time series exist)

```bash
python examples/curonian_model_workflow_example.py
python examples/curonian_model_workflow_example.py --scenario 16 --verbose
```

Use `--strict-biomass` if you want biomass parity mismatches treated as
hard failures instead of warnings.

## EwE-F Models

[EwE-F](https://doi.org/10.5194/gmd-8-2687-2015), the Fortran implementation
of Ecopath with Ecosim, keeps a model in CSV files named by a namelist
(`*_filenames.nml`). `read_ewef` reads the Ecopath part and
`ecosim_scenario_from_ewef` builds an Ecosim scenario from the Ecopath and
Ecosim inputs:

```python
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run
from pypath.io import ecosim_scenario_from_ewef, read_ewef

params = read_ewef("ecopath-f/testcases/Black_Sea")       # or the .nml file
model = rpath(params)
scenario = ecosim_scenario_from_ewef(
    "ecopath-f/testcases/Black_Sea", "ecosim-f/testcases/Black_Sea", years=range(1, 11)
)
output = rsim_run(scenario)
```

For the Black Sea test case (`tests/data/ewef/Black_Sea`) PyPath reproduces
EwE-F's Ecopath biomass and EE to within 1e-5, for its 20 living groups and
its two detritus pools. One difference is known:

- **Multi-stanza Q/B**: PyPath ends the plus group where 99.999 % of the
  cumulative biomass is reached (Rpath); EwE-F uses its own maximum age. The
  juvenile anchovy Q/B differs by 3e-5.

Settings PyPath does not apply are reported in a warning: an initial feeding
time other than 1, the predator effect on feeding time, density-dependent
catchability, a `relax` other than 0.5, more than one step per month and
fishing forcing of type 4 or 5. Handling time (QBmax/QBo), nutrient
limitation and rate forcing are applied. Diet links without a vulnerability
keep the default vulnerability, as in EwE 6.

`Data/BlackSea_EwEF_testcase.eweaccdb` is the same model as an EwE 6
database; read through `read_ewemdb` it gives the same Ecopath balance and the
same Ecosim settings.

## Next Steps

- [Basic Model Example](basic-model.md) — Create a model from scratch
- [Spatial Modeling](spatial.md) — Extend to Ecospace
- [IBM Example](ibm.md) — Add individual-based groups
- [API Reference: I/O](../api/io.md) — Full ewemdb API docs
- [API Reference: Autofix](../api/core.md#autofix-stability-diagnostics) — Crash diagnostics
