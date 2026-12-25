# Installation

PyPath is published as two conda packages on the
[`razinka` channel](https://anaconda.org/razinka): **pypath-ewe** (the
library) and **pypath-shiny** (the web app). Both are `noarch` and need
Python 3.11 or later. Their other dependencies come from
[conda-forge](https://conda-forge.org/).

!!! warning "Install from conda, not PyPI"
    The PyPI packages `pypath-ewe` and `pypath-shiny` are frozen at 0.3.0, a
    very early build. `pip install pypath-ewe` therefore installs a version
    without most of what these pages describe. Use the conda packages below,
    or install from the Git repository (see [From source](#from-source)).

## Conda (recommended)

Any conda front end works: [micromamba](https://mamba.readthedocs.io/),
mamba or conda. Name both channels in this order, `razinka` first:

```bash
# the library
micromamba create -n pypath -c razinka -c conda-forge python=3.12 pypath-ewe

# the library and the web app (pypath-shiny brings pypath-ewe with it)
micromamba create -n pypath -c razinka -c conda-forge python=3.12 pypath-shiny

micromamba activate pypath
```

With conda or mamba, replace `micromamba` with `conda` or `mamba`. To add
PyPath to an environment you already have:

```bash
conda install -c razinka -c conda-forge pypath-ewe
```

To upgrade later:

```bash
micromamba update -n pypath -c razinka -c conda-forge pypath-ewe pypath-shiny
```

Check what you got:

```bash
python -c "import pypath; print(pypath.__version__)"
```

If the solver offers an older version than the latest on
[anaconda.org/razinka](https://anaconda.org/razinka/pypath-ewe), a cached
channel index is out of date. Run `conda clean --index-cache` (or
`micromamba clean --index-cache`) and try again.

### Optional features

Conda packages have no extras such as pip's `pypath-ewe[spatial]`. The
`pypath-ewe` package installs only numpy, pandas, scipy and matplotlib. Add
the packages for the features you use, all from conda-forge:

| Feature | pip extra | Conda packages |
|---|---|---|
| Compiled Ecosim and Ecospace loops ([numba](https://numba.pydata.org/)); without it the same calculation runs in Python, more slowly | `numba` | `numba` |
| Ecospace maps and GIS grids | `spatial` | `geopandas folium shapely` (and `pyogrio` for shapefiles) |
| Gridded spatial data (EMODnet and others) | `spatial-data` | `geopandas shapely requests rasterio` |
| Interactive plots and food-web networks | `interactive` | `plotly networkx` |
| Species data from WoRMS, OBIS, FishBase and SeaLifeBase | `biodata` | `pyworms pyobis requests pyarrow` |
| Reading EwE Access databases (`.ewemdb`, `.eweaccdb`) on Linux and macOS | — | `mdbtools` |
| Reading and writing EwE Access databases through ODBC (Windows; also needs the Microsoft Access Database Engine driver, installed separately) | `ewedb` | `pyodbc` |

For example, a full analysis environment:

```bash
micromamba create -n pypath -c razinka -c conda-forge python=3.12 \
    pypath-ewe numba geopandas folium shapely plotly networkx \
    pyworms pyobis requests pyarrow mdbtools
```

`pypath-shiny` already brings the spatial and interactive packages.

### EwE databases without Access

On Linux and macOS PyPath reads EwE Access databases with
[mdb-tools](https://github.com/mdbtools/mdbtools) (`mdbtools` on
conda-forge). A model converted to SQLite needs neither mdb-tools nor an ODBC
driver: see [EwE databases in SQLite](examples/ewe-database.md#ewe-databases-in-sqlite).

## The web app

```bash
micromamba activate pypath
pypath-shiny
```

The app listens on port 8000 of every network interface
(<http://localhost:8000> on the same machine).

## From source

For development, or to run unreleased code. The library:

```bash
git clone https://github.com/razinkele/PyPath.git
cd PyPath
pip install -e "packages/pypath[all]"
pytest packages/pypath/tests -q -m "not integration and not slow"
```

The web app needs [shiny-deckgl](https://github.com/razinkele/shiny_deckgl)
1.16.1 or later for its maps, and PyPI stops at 1.12.0, so
`pip install -e packages/pypath-shiny` alone finds no version it can use.
Install shiny-deckgl first, in one of two ways, and then the app:

```bash
# from the razinka conda channel, which has the current release
micromamba install -c razinka -c conda-forge "shiny-deckgl>=1.16.1"

# or with pip, from the tagged source
pip install "shiny-deckgl @ git+https://github.com/razinkele/shiny_deckgl@v1.16.1"

pip install -e "packages/pypath-shiny[dev]"
```

The Results page's interactive food-web network is optional: the `network`
extra (`packages/pypath-shiny[dev,network]`) installs `pyvis-optimized` for
it. That package installs as the module `pyvis`, so do not install it beside
the original `pyvis`.

Inside a conda environment, install the dependencies with conda first and
then the two packages with `pip install -e ... --no-deps`, so that pip does
not replace conda's numpy, scipy or numba.
