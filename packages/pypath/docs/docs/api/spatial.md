# Spatial API Reference (Ecospace)

Ecospace extends Ecosim into two-dimensional space, simulating biomass
dynamics across a grid of interconnected patches. Each patch runs its own
Ecosim-like derivative computation while species disperse, advect, and
respond to spatially varying habitat and environmental conditions.

## Functional Development Workflows

| Workflow | Primary API Entry Points | Typical Outcome |
|----------|--------------------------|-----------------|
| **Coupled state-vector initialization** | `build_initial_state_vector()` | Convert total-biomass vectors into patch-resolved coupled vectors |
| **End-to-end coupled run** | `run_coupled_simulation()`, `rsim_run_spatial()` | Spatially explicit Ecosim-Ecospace simulation with optional vector roundtrip |
| **Patch-level custom derivatives** | `deriv_vector_spatial()` | Direct access to local+movement derivative calculations for custom integrators |
| **Spatial policy controls** | `rsim_run_spatial(..., mpa=..., spatial_fishing=...)` | Marine protected area closures and fleet redistribution |
| **Habitat from the environment** | `capacity_from_layers()`, `MonthlyCapacity.from_layers()` | A habitat capacity map, or one per month, from environmental layers and response functions |

### Coupled run pattern

```python
from pypath.spatial import build_initial_state_vector
from pypath.spatial.integration import rsim_run_spatial

initial = build_initial_state_vector(
    total_biomass=scenario.start_state.Biomass,
    n_patches=ecospace.grid.n_patches,
    habitat_capacity=ecospace.habitat_capacity,
)

result = rsim_run_spatial(
    scenario,
    ecospace=ecospace,
    initial_state_vector=initial.values,
    store_state_vectors=True,
)

# New coupled outputs
spatial_biomass = result.out_Biomass_spatial
state_history = result.out_StateVector
state_final = result.state_vector_final
```

## Core Data Structures

Parameters defining the spatial grid, habitat maps, dispersal rates, and
environmental layers.

::: pypath.spatial.ecospace_params
    options:
      show_root_heading: true

## Grid Creation & GIS Utilities

Functions for building regular, hexagonal, and irregular grids, plus
coordinate transforms and shapefile integration via pyogrio.

::: pypath.spatial.gis_utils
    options:
      show_root_heading: true

## Finite-Element Meshes

Grids from a triangle mesh (SHYFEM's `.grd`): one patch per element, or one
per zone of elements, with areas, borders and depth from the mesh. See the
[worked example](../examples/hydrodynamic-link.md).

::: pypath.spatial.mesh
    options:
      show_root_heading: true

## Fields Given per Zone

Box-model output as monthly layers on a grid, and a habitat capacity made
from layers and response functions.

::: pypath.spatial.zone_fields
    options:
      show_root_heading: true

## Capacity by Month

A habitat capacity for every month of a run for chosen groups, as the
month's feeding efficiency per patch; the base map keeps the calibration.

::: pypath.spatial.monthly_capacity
    options:
      show_root_heading: true

## Water Transport

Monthly water flows between zones carrying chosen groups.

::: pypath.spatial.transport
    options:
      show_root_heading: true

## Connectivity

Patch-to-patch connectivity matrices (adjacency, distance weighting)
used by the dispersal and movement algorithms.

Key functions:

- `build_adjacency_from_gdf()` — build adjacency matrix from GeoDataFrame
- `haversine_distance()` — great circle distance in km
- `validate_adjacency_symmetry()` — check matrix is symmetric
- `get_connectivity_graph_stats()` — graph statistics (degree, isolated patches)
- `find_k_nearest_neighbors()` — k-NN for each patch

::: pypath.spatial.connectivity
    options:
      show_root_heading: true

## Dispersal

Diffusion-based and advection-based dispersal of biomass between
patches each timestep.

::: pypath.spatial.dispersal
    options:
      show_root_heading: true

## Habitat Suitability

Habitat preference and capacity functions that modulate local carrying
capacity and foraging efficiency per species per patch.

::: pypath.spatial.habitat
    options:
      show_root_heading: true

## Environmental Drivers

Spatially and temporally varying environmental layers (temperature,
salinity, depth). A run does not read them itself: `rsim_run_spatial` takes
`environmental_drivers` and does not evaluate it. Make a habitat capacity
from the layers with `capacity_from_layers` (one map) or
`MonthlyCapacity.from_layers` (a map per month); see the
[spatial example](../examples/spatial.md#step-5-a-map-that-is-not-uniform).

::: pypath.spatial.environmental
    options:
      show_root_heading: true

## External Flux

Boundary conditions for open systems: immigration, emigration, and
nutrient loading at grid edges.

::: pypath.spatial.external_flux
    options:
      show_root_heading: true

## Spatial Fishing

Spatially explicit fishing effort and catch allocation across patches.

::: pypath.spatial.fishing
    options:
      show_root_heading: true

## Spatial Integration

The main simulation runner that couples Ecosim derivatives with spatial
dispersal, habitat effects, and optional IBM groups across the grid.

::: pypath.spatial.integration
    options:
      show_root_heading: true


## Ecospace Calibration

EwE's Ecospace base calibration (`AdjustSpaceParsNew`), mapped onto the
consumption kernel: the search and vulnerability rates for groups spread by
habitat capacity.

::: pypath.spatial.calibration
    options:
      show_root_heading: true


## Multi-stanza Distribution

EwE's NewMultiStanza model: a population index per patch and life stage that
spreads each stage's map-wide total and weights the age structure's update.
`EcospaceParams.new_multi_stanza` switches it.

::: pypath.spatial.stanza_space
    options:
      show_root_heading: true

## Advanced Movement

Higher-level movement utilities for behavioral migration, ontogenetic shifts,
and predator-avoidance flows.

::: pypath.spatial.movement
    options:
      show_root_heading: true

## Larval Dispersal

Larval advection, settlement, and source-sink connectivity helpers.

::: pypath.spatial.larval_dispersal
    options:
      show_root_heading: true

## Spatial Forcing

Patch-resolved forcing fields for upwelling, latitudinal temperature gradients,
and oxygen-minimum zone masks.

::: pypath.spatial.forcing
    options:
      show_root_heading: true

## Ecological Interactions

Spatial predator-prey and metapopulation interaction helpers.

::: pypath.spatial.ecological_interactions
    options:
      show_root_heading: true


## Coupled Ecosim-Ecospace State Vector

Unified state-vector helpers for coupled simulations, including vector
roundtrip conversions and runtime wrappers.

::: pypath.spatial.coupling
    options:
      show_root_heading: true
