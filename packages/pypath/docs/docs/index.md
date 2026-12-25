# PyPath EwE

**Python implementation of Ecopath with Ecosim (EwE) for food web modeling.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Conda](https://img.shields.io/conda/vn/razinka/pypath-ewe?label=conda%20razinka)](https://anaconda.org/razinka/pypath-ewe)

PyPath provides a complete Python implementation of the EwE framework,
with an Ecosim engine matching the
[Rpath](https://github.com/NOAA-EDAB/Rpath) C++ reference implementation.

## Installation

PyPath is installed from conda (the PyPI packages are frozen at an early
0.3.0 build):

```bash
micromamba create -n pypath -c razinka -c conda-forge python=3.12 pypath-ewe
micromamba activate pypath
```

Conda packages have no extras: add `numba` for the compiled engine, and
`geopandas`, `plotly` and others for maps, interactive plots and species data.
[Installation](installation.md) lists them, with the web app and installing
from source.

## Quick Example

```python
from pypath import rpath, rsim_run
from pypath.examples import example_ecosim_scenario, load_example_model

# One of the models shipped with PyPath: the Central Baltic Sea, 22 groups
params = load_example_model("Central_Baltic")

# Balance it (Ecopath)
model = rpath(params)
print(model.summary())

# Run 50 years with the example's own Ecosim settings (Ecosim)
scenario = example_ecosim_scenario("Central_Baltic", years=range(1, 51))
output = rsim_run(scenario)
print(output.annual_Biomass[-1])  # the last year's mean biomass per group
```

[Getting Started](getting-started.md) builds a model of your own from
scratch.

## Recent developments

The current release is listed on [anaconda.org](https://anaconda.org/razinka/pypath-ewe).
Since 1.0, PyPath has gained:

- **EwE parity by model origin:** EwE's or Rpath's rules, chosen from where the model came from (`compat`, `fast_group_rule`), with EwE 6 options, multi-stanza dynamics, migration and mediation.
- **Continuous solvers and a compiled engine:** `lsoda`, `dop853`, `radau` and `bdf` beside RK4 and Adams-Bashforth, with numba-compiled Ecosim and Ecospace loops.
- **Ecospace linked to hydrodynamic models:** SHYFEM meshes and box models, water transport, monthly habitat capacity.
- **EwE databases in SQLite and EwE-F models:** read without Access or ODBC, and Fortran EwE cases as examples.
- **Individual-based models coupled monthly,** including visiting stocks and temperature-dependent appetite.
- **New analyses:** ecological network analysis (ascendency, Finn's cycling, indirect / direct flow, EwE's TST; see [Ecological Network Analysis](guides/network-analysis.md)), keystoneness (Libralato et al., 2006) and a link to SESPy.

See [What's new since 1.0](whats-new.md) for the full summary.

### Loading EwE Database Models

<!-- not run: needs an EwE database of your own -->

```python
from pypath.io.ewemdb import ecosim_scenario_from_ewemdb
from pypath import rsim_run

# Load a complete scenario with all EwE settings, by its number or name
scenario = ecosim_scenario_from_ewemdb("model.eweaccdb", scenario=1)
output = rsim_run(scenario)  # RK4, as EwE 6 integrates
```

## Key Features

| Feature | Description |
|---------|-------------|
| **Ecopath** | Mass-balance food web modeling with multi-stanza support |
| **Ecosim** | Dynamic simulation using foraging arena theory (RK4, Adams-Bashforth and continuous solvers; numba-compiled when numba is installed, EwE mediation included on RK4 and AB; runs with IBM groups compile the step but keep the month loop in Python) |
| **Ecospace** | Spatially-explicit modeling on regular grids, grids of polygons read from a GIS file (irregular cells, or the hexagons the app draws) and SHYFEM meshes, with EwE's movement and habitat rules and water transport |
| **IBM** | Individual-based groups coupled to Ecosim monthly (Wisconsin bioenergetics, temperature-dependent appetite, size-structured predation, visiting stocks) |
| **Autofix** | Crash diagnostics for a model and its scenario, and a parameter repair to try with care (its [guide](guides/autofix.md) says what it changes) |
| **Forcing** | Biomass, mortality, recruitment, search rate, migration and prey availability prescribed by month (`adjust_forcing`) |
| **Prey switching** | EwE's switching power per predator (`SwitchPower`) |
| **Optimization** | Parameter calibration with differential evolution |
| **Data Import/Export** | Native EwE 6.6+ databases (.eweaccdb) read & write, EwE databases in SQLite, EwE-F models, EcoBase, CSV, WoRMS/OBIS/FishBase/SeaLifeBase, EMODnet, SHYFEM |
| **Time Series & Calibration** | SS fitting against observed biomass, catch, effort, fishing mortality |
| **Mediation Functions** | Trophic mediation: modify vulnerability based on third-party group biomass |
| **Monte Carlo / Pedigree** | Pedigree-based uncertainty analysis with Morris and Sobol sensitivity |
| **Contaminant tracer** | Simplified contaminant tracking through the food web, coupled to Ecosim dynamics (not a port of EwE's Ecotracer) |
| **Fleet Dynamics** | Profit-driven effort allocation, quota management, MSE framework |
| **Ecological Indicators** | Ascendency, Finn Cycling Index, transfer efficiency, system maturity, keystoneness |
| **Value Chain Economics** | Round-trip I/O for all 21 EwE value chain tables |

## Ecosim Engine

The Ecosim derivative engine implements the full Rpath foraging arena
functional response, including:

- **HandleSelf/ScrambleSelf suite pooling** — competition among predators
  sharing the same prey or handling time
- **HandleSwitch exponent** — prey switching (predators target abundant prey)
- **Adams-Bashforth 2-step integration** — matches Rpath's AB2 with 1-month
  RK4 warmup
- **Dynamic foraging time** — Rpath Ftime formula with 0.1 floor and 2.0 cap
- **Fast equilibrium** — NoIntegrate groups track dynamic equilibrium via
  `biomeq = TotGain / (TotLoss / B)` with SORWT=0.5 smoothing
- **Forcing** — the ForcedPrey, ForcedSearch, ForcedMort and ForcedBio arrays
  act in every month of the run

## Packages

This library is part of the PyPath monorepo:

- **pypath-ewe** — Core algorithms (this package)
- **[pypath-shiny](https://github.com/razinkele/PyPath)** — Interactive web frontend

## Web Frontend

The Shiny app is the conda package `pypath-shiny`, which brings `pypath-ewe`
with it:

```bash
micromamba create -n pypath -c razinka -c conda-forge python=3.12 pypath-shiny
micromamba activate pypath
pypath-shiny  # serves http://localhost:8000
```
