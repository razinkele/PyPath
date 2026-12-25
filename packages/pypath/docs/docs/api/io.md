# I/O API Reference

Import and export functions for loading Ecopath models from various
sources: EcoBase online repository, EwE Access databases, CSV files,
and external biological/environmental data services.

## EcoBase

Search, download, and convert models from the EcoBase online repository
of published Ecopath models.

::: pypath.io.ecobase
    options:
      show_root_heading: true

## EwE Database (.eweaccdb)

Read Ecopath with Ecosim models stored in Microsoft Access database
format (`.eweaccdb` / `.ewemdb`).

Key functions:

- `read_ewemdb()` — load Ecopath parameters (biomass, diet, stanzas)
- `read_ewemdb_table()` — read any raw table from the database
- `list_ewemdb_tables()` — list all tables in an EwE database
- `get_ewemdb_metadata()` — retrieve model metadata
- `ecosim_scenario_from_ewemdb()` — load an Ecosim scenario with its
  vulnerability overrides, foraging time adjustments, effort shapes and
  environmental forcing from a specific EwE scenario ID, and with the driver
  series of a time-series dataset (forced biomass, effort, fishing mortality)
  when `timeseries_dataset` names one

See the [EwE Database Loading example](../examples/ewe-database.md) for
a complete walkthrough.

::: pypath.io.ewemdb
    options:
      show_root_heading: true

### EwE Database Export

Export PyPath models back to native EwE 6.6+ format. An exported Access
database uses the EwE 6.6+ schema (column names, table names, integer enum
fields), for the EwE desktop application to open. The CSV bundle holds the
same tables as CSV files in a ZIP; it is not a database.

- `write_ewemdb(params, path)` — Auto-detects best backend
- `write_ewemdb(params, path, backend="access")` — Force Access (.eweaccdb)
- `write_ewemdb(params, path, backend="csv")` — Force CSV bundle (.ewecsv.zip)
- `write_ewemdb(params, path, scenarios=[scen1])` — Include Ecosim scenarios
- `write_ewemdb(params, path, ecospace=ecospace)` — Include Ecospace spatial data
- `write_ewemdb(params, path, source_db="ref.eweaccdb")` — Use existing DB as template

**Backends:**

| Backend | Extension | Requires | Platform |
|---------|-----------|----------|----------|
| `access` | `.eweaccdb` | pyodbc + Access ODBC driver | Windows |
| `csv` | `.ewecsv.zip` | None | Cross-platform |
| `auto` | Either | Auto-detects ODBC | Any |

Without the driver, `auto` writes the CSV bundle under the name it was
given, whatever the extension.

**Example:**

```python
from pypath.io.ewe_writer import write_ewemdb

# Export Ecopath model (auto-detects backend)
write_ewemdb(params, "my_model.eweaccdb")

# With Ecosim scenarios
write_ewemdb(params, "my_model.eweaccdb", scenarios=[scenario1])

# Cross-platform CSV fallback
write_ewemdb(params, "my_model.ewecsv.zip", backend="csv")

# Round-trip: read -> modify -> write back
from pypath.io.ewemdb import read_ewemdb
params = read_ewemdb("original.eweaccdb")
# ... modify params ...
write_ewemdb(params, "modified.eweaccdb")
```

### Specialized EwE Readers

Additional functions for reading specific EwE subsystem data:

- `read_timeseries()` — time series data (biomass, catch, effort, fishing mortality)
- `read_mediation()` — mediation shapes and link assignments
- `read_pedigree()` — data quality pedigree values
- `read_ecotracer()` — contaminant tracking parameters
- `read_fleet_dynamics()` — fleet economic scenario parameters
- `read_ecospace()` — Ecospace spatial parameters (16 tables)
- `read_mpa_config()` — MPA zone configuration
- `read_taxonomy()` — taxonomy species records and group assignments
- `read_value_chain()` — value chain economics (21 c-prefix tables)

## Biological Data (WoRMS/OBIS/FishBase)

Integration with marine biological databases: WoRMS for taxonomy,
OBIS for occurrence records, and FishBase/SeaLifeBase for species
parameters (growth, mortality, diet).

::: pypath.io.biodata
    options:
      show_root_heading: true

## Marine Environmental Data (EMODnet)

Download and process marine environmental layers (bathymetry,
temperature, salinity, substrate) from the EMODnet Web Coverage
Service for use as Ecospace habitat and environmental inputs.

::: pypath.io.marine_data
    options:
      show_root_heading: true

## SHYFEM

Read SHYFEM's finite-element grid (`.grd`) and the output of its box model
(`boxes_2d.txt`): box means and the flows through the sections between
boxes.

::: pypath.io.shyfem
    options:
      show_root_heading: true

## AQUABC

Read the link flows, boxes and bathymetry of an AQUABC input folder.

::: pypath.io.aquabc
    options:
      show_root_heading: true

## Utilities

Shared I/O helper functions: CSV reading, unit conversions, and data
validation.

::: pypath.io.utils
    options:
      show_root_heading: true
