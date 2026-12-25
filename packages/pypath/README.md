# pypath-ewe

Python implementation of Ecopath with Ecosim (EwE) for food web modeling.

**pypath-ewe** provides a complete Python implementation of the Rpath ecosystem modeling approach, including:

- **Ecopath** -- mass-balance parameterization of food web models
- **Ecosim** -- time-dynamic simulation with forcing functions and fishing scenarios
- **Ecospace** -- spatially explicit ecosystem modeling with habitat maps and dispersal
- **Time Series & Calibration** -- SS fitting against observed biomass, catch, effort data
- **Mediation Functions** -- trophic mediation via third-party group biomass
- **Monte Carlo / Pedigree** -- uncertainty analysis with pedigree-based sampling
- **Contaminant tracer** -- simplified contaminant tracking coupled to Ecosim dynamics (not a port of EwE's Ecotracer)
- **Fleet Dynamics** -- profit-driven effort allocation and quota management
- **Ecological Network Analysis** -- ascendency, Finn's cycling indices, average path length, indirect/direct flow ratios, EwE's total system throughput and B/TST, transfer efficiency ([guide](https://razinkele.github.io/PyPath/guides/network-analysis/))
- **Stanza groups** -- multi-stanza (age-structured) population modeling
- **EwE I/O** -- parity-audited against a frozen 84-table target set (see `docs/parity/ewe_parity_matrix.csv`)
- **EcoBase** -- import models from online databases
- **Species Data** -- WoRMS, OBIS, FishBase integration

## Installation

The package is published on the `razinka` conda channel (Python 3.11 or
later); its dependencies come from conda-forge:

```bash
micromamba create -n pypath -c razinka -c conda-forge python=3.12 pypath-ewe numba
micromamba activate pypath
```

`numba` is optional: with it Ecosim and Ecospace run compiled. Do not use
`pip install pypath-ewe`: PyPI only has 0.3.0, a very early build.

Conda packages have no extras. Add what you use from conda-forge:
`geopandas folium shapely` for maps and GIS grids, `plotly networkx` for
interactive plots, `pyworms pyobis requests pyarrow` for species data,
`mdbtools` to read EwE Access databases on Linux and macOS. The
[installation page](https://razinkele.github.io/PyPath/installation/) has the
full table and the install from source.

## Quick Start

```python
from pypath import rpath, rsim_run
from pypath.examples import example_ecosim_scenario, load_example_model

# One of the models shipped with the package: the Central Baltic Sea
params = load_example_model("Central_Baltic")
model = rpath(params)  # balance it (Ecopath)
print(model.summary())

# 50 years with the example's own Ecosim settings
scenario = example_ecosim_scenario("Central_Baltic", years=range(1, 51))
output = rsim_run(scenario)
print(output.annual_Biomass[-1])
```

[Getting Started](https://razinkele.github.io/PyPath/getting-started/) builds
a model from scratch.

## Documentation

Full documentation: <https://razinkele.github.io/PyPath/>

## License

MIT
