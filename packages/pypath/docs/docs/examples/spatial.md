# Spatial Modeling (Ecospace)

This guide sets up and runs a spatial Ecospace simulation: a balanced model,
a grid, the maps that say where each group does well, the run and its
results. Every block runs as it stands, one after another.

## Prerequisites

Ecospace needs the core `pypath-ewe` package; maps and GIS grids need
`geopandas`, `shapely` and `folium`, and shapefile-based grids `pyogrio`
(see [Installation](../installation.md)):

```bash
micromamba install -c razinka -c conda-forge pypath-ewe numba geopandas shapely folium pyogrio
```

## Step 1: A Balanced Model and Its Scenario

The model of the [Basic Model](basic-model.md) page, a column at a time:

```python
import numpy as np

from pypath import create_rpath_params, rpath, rsim_scenario

params = create_rpath_params(
    groups=["Phytoplankton", "Zooplankton", "Small Fish", "Detritus", "Fleet"],
    types=[1, 0, 0, 2, 3],
)
params.model["Biomass"] = [10.0, 5.0, 2.0, 100.0, np.nan]
params.model["PB"] = [200.0, 50.0, 1.0, np.nan, np.nan]
params.model["QB"] = [np.nan, 150.0, 5.0, np.nan, np.nan]
params.model["Unassim"] = [0.0, 0.2, 0.2, 0.0, np.nan]
params.model["Detritus"] = [1.0, 1.0, 1.0, 0.0, 1.0]
params.model.loc[2, "Fleet"] = 0.5
params.diet["Zooplankton"] = [0.9, 0.0, 0.0, 0.1, 0.0]
params.diet["Small Fish"] = [0.0, 1.0, 0.0, 0.0, 0.0]

model = rpath(params)
years = range(1, 11)
scenario = rsim_scenario(model, params, years=years)
```

## Step 2: A Grid

### Regular Grid

`create_regular_grid` cuts a box of longitudes and latitudes into cells:

```python
from pypath.spatial import create_regular_grid

# 5 x 4 cells between 20 and 21 E and between 55 and 55.6 N
grid = create_regular_grid(bounds=(20.0, 55.0, 21.0, 55.6), nx=5, ny=4)

print(grid.n_patches)           # 20
print(grid.patch_centroids[0])  # longitude and latitude of the first cell
```

The bounds are `(min_lon, min_lat, max_lon, max_lat)`. Cells are numbered
row by row from the south-west corner: here cells 0 to 4 are the southern
row and 15 to 19 the northern one.

### A Chain of Patches

For tests and transects, a line of patches, each joined to the next:

```python
from pypath.spatial import create_1d_grid

chain = create_1d_grid(n_patches=10)
```

### From a GIS File

`load_spatial_grid` reads polygons from a shapefile, GeoJSON or GeoPackage;
two polygons that share a border are neighbours:

<!-- not run: needs geopandas and a polygon file of your own -->

```python
from pypath.spatial import load_spatial_grid

area_grid = load_spatial_grid("study_area.geojson", id_field="id")
```

The library has no function that draws a hexagonal grid. The app's Ecospace
page draws one inside a boundary you give it.

For a hydrodynamic model's mesh, see
[Ecospace on a Hydrodynamic Model's Boxes](hydrodynamic-link.md).

## Step 3: Ecospace Parameters

Each group has a row in the Ecospace arrays and each patch a column. The
rows are the scenario's groups in order, fleets included, with no row for
"Outside": row 0 is the first group.

```python
from pypath.spatial import EcospaceParams

group_names = list(scenario.params.spname[1:])  # the rows, in order
n_groups = scenario.params.NUM_GROUPS            # 5
n_patches = grid.n_patches

ecospace = EcospaceParams(
    grid=grid,
    habitat_preference=np.ones((n_groups, n_patches)),
    habitat_capacity=np.ones((n_groups, n_patches)),
    dispersal_rate=np.full(n_groups, 1.0),
    advection_enabled=np.zeros(n_groups, dtype=bool),
    gravity_strength=np.zeros(n_groups),
)
```

- `habitat_capacity` says where a group does well, from 0 (not at all) to 1.
  Only its pattern over the map matters: a capacity of 0.5 everywhere gives
  the same run as 1 everywhere.
- `dispersal_rate` is a rate per year. Two neighbouring patches exchange a
  group at the rate times the difference of its density in the two, weighted
  by their geometry (the length of their border over the distance between
  their centres). Patches at the same density exchange nothing, and a rate
  of 0 keeps a group where it is.
- `habitat_preference`, `advection_enabled` and `gravity_strength` belong to
  habitat-directed movement: a group with `advection_enabled` and a
  `gravity_strength` above 0 moves towards patches of higher preference.
  Spatial fishing can also allocate effort by preference.

## Step 4: Run

```python
from pypath.spatial import rsim_run_spatial

result = rsim_run_spatial(scenario, ecospace=ecospace, years=years)

print(result.out_Biomass_spatial.shape)  # (121, 6, 20): month, group, patch
print(result.out_Biomass.shape)          # (121, 6): the whole map
```

As in an Ecosim run, row 0 is the start, and column 0 of the groups is
"Outside": Small Fish is group 3.

`out_Biomass` is the biomass of the whole map, in t/km2. A patch's value in
`out_Biomass_spatial` is the patch's part of it: the patches of a group add
up to the map's value. Divide by the patch's share of the map's area for the
density inside the patch:

```python
area_share = grid.patch_areas / grid.patch_areas.sum()

fish = result.out_Biomass_spatial[-1, 3, :]   # Small Fish, last month
print(fish.sum(), result.out_Biomass[-1, 3])  # the same number: 2.0
print(fish / area_share)                      # t/km2 in each patch: 2.0
```

With every map uniform, as here, the run stays at the balanced model: every
group keeps its Ecopath biomass in every patch.

## Step 5: A Map That Is Not Uniform

Where a group does well usually follows the environment. A layer holds an
environmental variable for each patch, a response function says how well a
group does at each value, and `capacity_from_layers` makes the capacity map
from the two.

Here the water is 14 degrees in the southern row and 8 in the northern one,
and Small Fish does best at 12:

```python
from dataclasses import replace

from pypath.spatial import (
    EnvironmentalLayer,
    capacity_from_layers,
    create_gaussian_response,
)

latitude = grid.patch_centroids[:, 1]
temperature = np.interp(latitude, [latitude.min(), latitude.max()], [14.0, 8.0])
layer = EnvironmentalLayer(name="temperature", units="celsius", values=temperature)

capacity = capacity_from_layers(
    {"temperature": layer},
    {"Small Fish": {"temperature": create_gaussian_response(12.0, 3.0)}},
    group_names=group_names,
)
print(capacity[2].reshape(4, 5)[:, 0].round(2))  # Small Fish, south to north

warm_south = replace(ecospace, habitat_capacity=capacity)
result = rsim_run_spatial(scenario, ecospace=warm_south, years=years)

fish = result.out_Biomass_spatial[-1, 3, :] / area_share
print(fish.reshape(4, 5)[:, 0].round(1))  # t/km2 by row, south to north
```

The capacity of Small Fish by row is 0.64, 1, 0.64 and 0.17. After ten
years its density by row is about 2.1, 3.2, 2.1 and 0.6 t/km2: most where
the temperature suits it, least in the cold north. Over the whole map it
holds 0.98 of its Ecopath biomass. A group without a response keeps a
capacity of 1 everywhere.

!!! note "Layers reach a run through the capacity map"
    A run does not read environmental layers itself. `rsim_run_spatial` has
    an `environmental_drivers` argument and does not evaluate it: a run with
    it is the run without it. Make a capacity from the layers, as above. For
    a capacity that changes from month to month, see `MonthlyCapacity` in
    [Ecospace on a Hydrodynamic Model's Boxes](hydrodynamic-link.md).

### Salinity from a File

`SalinityLoader` gives each patch the value of the nearest point of a table
with `lon`, `lat` and `salinity` columns, as a layer:

```python
import tempfile
from pathlib import Path

from pypath.io.marine_data import SalinityLoader

# A small table to read, written in a folder of its own.
# For your own observations, give the path of your file.
table = Path(tempfile.mkdtemp()) / "salinity_sample.csv"
table.write_text("lon,lat,salinity\n20.1,55.1,6.8\n20.9,55.1,7.1\n20.5,55.5,7.4\n")
salinity = SalinityLoader.load_from_csv(table, grid)
print(salinity.values.round(1))
```

`SalinityLoader.load_from_netcdf(path, grid, variable="so")` reads a NetCDF
file's surface layer, averaged over time; it needs `xarray`.

## Connectivity

Look at how the patches are joined before a run:

```python
from pypath.spatial import (
    get_connectivity_graph_stats,
    haversine_distance,
    validate_adjacency_symmetry,
)

assert validate_adjacency_symmetry(grid.adjacency_matrix)

stats = get_connectivity_graph_stats(grid.adjacency_matrix)
print(f"Patches: {stats['n_nodes']}, borders: {stats['n_edges']}")    # 20, 31
print(f"Neighbours: {stats['min_degree']} to {stats['max_degree']}")  # 2 to 4
print(f"Patches with no neighbour: {stats['isolated_patches']}")      # []

# Great-circle distance between two points: lon, lat, lon, lat
print(f"{haversine_distance(20.0, 55.0, 21.5, 56.3):.1f} km")  # 172.5 km
```

## Step 6: Plot the Result

```python
import matplotlib.pyplot as plt

plt.bar(range(n_patches), fish)
plt.xlabel("Patch")
plt.ylabel("Biomass (t/km2)")
plt.title("Small Fish after ten years")
plt.show()
```

## IBM Groups

Run individual-based groups (see the [IBM Example](ibm.md)) with `rsim_run`.
It steps an IBM group once a month. A run on a grid steps it at every
evaluation of the derivative, in every patch, so it is not the monthly model
that `rsim_run` runs.

See the [Spatial API Reference](../api/spatial.md) for all spatial modules.
