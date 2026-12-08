# What's new since 1.0

A summary by theme of pypath-ewe 1.1 to 1.37 and the matching pypath-shiny
releases. Each release's own entries are in the
[changelog](https://github.com/razinkele/PyPath/blob/main/packages/pypath/CHANGELOG.md).
To install the current version, see [Installation](installation.md).

## Installation

- Releases are published as conda packages on the `razinka` channel; the
  PyPI packages stay at 0.3.0 ([Installation](installation.md)).
- Python 3.11 or later is required (Python 3.10 was dropped in 1.9.0).

## EwE parity

- **Two rule sets, chosen by the model's origin (1.5–1.8).** A model read
  from an EwE database carries `compat="ewe"`, and one built from CSV files
  carries `compat="rpath"`. Ecosim's fast-group rule follows the same choice
  unless you name it with `rsim_scenario(..., fast_group_rule="ewe" | "rpath")`.
- **EwE 6 options in Ecosim (1.2):** prey switching (`SwitchPower`, which
  replaces the deprecated `DietRewiring`), MoPred, variable P/Q,
  feeding-time limits, producers' maximum relative P/B, and forced fishing
  mortality and catches.
- **Multi-stanza dynamics (1.2):** the age structure is coupled to biomass,
  with a warning when a stanza's biomass does not match its age structure.
- **Ecopath (1.6):** biomass accumulation rate solved with the balance;
  migration of living groups and detritus; other mortality sets EE as in EwE.
- **Mediation (1.6):** EwE's predator/prey mediation functions, with fleet
  effort as a possible mediator, and non-additive predation mortality.
- **Rpath 1.2.0 catch (1.29):** under the Rpath rule the catch is booked on
  the log-mean biomass, as Rpath 1.2.0 does.

## Ecosim solvers and speed

- **Continuous solvers (1.7):** besides RK4 and Adams-Bashforth, `rsim_run`
  takes `method="lsoda"`, `"dop853"`, `"radau"` or `"bdf"`, with options in
  `solver_options` and diagnostics in the output's `solver_info`.
- **Stopping a run (1.7):** `rsim_run(..., on_month=...)` calls a function
  after every month; returning `True` stops the run with `RunCancelled`.
  `rsim_run_spatial` has the same hook (1.13).
- **Compiled loops (1.9–1.26):** with [numba](https://numba.pydata.org/)
  installed, Ecosim's months (RK4 and AB), the continuous solvers' right-hand
  side and Ecospace's cells and months run compiled. The results match
  the Python path, exactly in most cases and otherwise to round-off or the
  solver's tolerance. See
  [Performance Benchmarks](guides/performance-benchmarks.md).
- **More options compiled (1.33.1–1.33.4):** UseVarPQ, a metabolic
  model, prey switching with link forcing, link forcing in the compiled month
  loop, EwE mediation (RK4 and AB; the continuous solvers interpolate it in
  Python) and IBM groups no longer fall back to the Python step. A 10-year
  Central Baltic run with UseVarPQ, the metabolic model, prey switching with
  link forcing or EwE mediation takes 17 to 26 times less time than on the
  Python step; with a stub IBM group, whose month loop stays in Python, about
  2.6 times less (a real IBM adds its own Python time). A few options still
  use the Python step, such as immigration forcing (`ForcedImmig`) and the
  older `rsim_run(mediation=...)` functions.
- **Parallel work:** Monte Carlo, sensitivity analysis (`n_jobs`),
  `fit_to_timeseries(..., workers=)` and Ecospace runs
  (`rsim_run_spatial(..., n_jobs=)`) can use several processes.

## Ecospace

- **EwE's Ecospace rules (1.6):** capacity-weighted movement, habitat
  capacity, the base calibration and nutrient rule, stanza distribution
  (NewMultiStanza), depth and habitat maps read from EwE databases, and an
  implicit movement step.
- **Hydrodynamic models (1.15–1.26):** grids from SHYFEM finite-element
  meshes, SHYFEM box-model output as fields on patches, water transport
  between zones, monthly habitat capacity and movement that follows it, and
  a compact monthly box file for box-model output. See
  [Hydrodynamic Model Link](examples/hydrodynamic-link.md).
- **From EwE databases (1.21–1.22):** fleet rows and cell polygons of an
  Ecospace scenario, and grids placed where their cells lie on the ground.
- **EwE's relative primary production map (1.25),** opt-in.

## Data import and export

- **EwE databases in SQLite (1.10):** convert an Access database with
  `access_to_sqlite`; every EwE reader then takes the SQLite file, without
  mdb-tools or ODBC. See
  [EwE Database Loading](examples/ewe-database.md#ewe-databases-in-sqlite).
- **EwE-F models (1.3, 1.6, 1.23):** `read_ewef` and `read_ewef_ecospace`
  read Fortran EwE (EwE-F) cases. Three EPath models ship as examples. EwE-F
  emigration rates are honoured (1.31).
- **Time series (1.14):** `load_timeseries_csv` takes an `interval` and reads
  month labels as monthly data.
- **Species data (1.11–1.12):** WoRMS vernacular-name lookup, FishBase from
  parquet snapshots, and SeaLifeBase for non-fish species with synonym lookup.
  Since 1.37.2 a model built from species data sends every group's detritus
  to its detritus group.
- **EcoBase (1.37.2):** an import takes each group's type from EcoBase
  (detritus groups had come in as consumers), reads `-9999` as missing, and
  keeps the fleets' discards and the stored detritus and discard fates, with
  the groups in EwE's order. Once balanced, a real import can now be made
  into an Ecosim scenario that runs steadily; a model that stores no fate at
  all sends its detritus to the first detritus group.

## Analysis

- **Ecological network analysis (1.35–1.37):** a complete flow network
  built from the balanced model (imports, respiration and export as boundary
  nodes, every compartment balanced unless a flow comes out negative), with
  ascendency, capacity and overhead, Finn's cycling index (`flow_analysis`), EwE's total system
  throughput and B/TST (`system_maturity`), the cycling decomposition,
  average path length and the three indirect / direct flow ratios (1.36),
  and `integral_matrix_defined` (1.37). Checked against NetIndices and
  EwE 6.7.144; see [Ecological Network Analysis](guides/network-analysis.md).
  Since 1.37.1 `finn_cycling_index`, transfer efficiency and
  `system_maturity` work in any group order (`flow_analysis` still needs
  living groups, then detritus, then fleets), and a producer given a Q/B
  balances in the flow network. Since 1.37.2 detritus that no fate routes
  (a fate row left empty) is exported, as in Ecopath's balance, and Ecosim
  fishes the discards no fate routes, so its catch matches Ecopath's.
- **EwE pedigree (1.33.5–1.34):** an EwE database's pedigree confidence
  interval sets the CV of the biomass, P/B, Q/B, diet and catch entries it
  assigns, and unassigned entries keep their default (1.33.5), and `model_pedigree_index`
  gives EwE's pedigree index and measure of fit (1.34).
- **Keystoneness (1.29):** `keystoneness_index` as Libralato et al. (2006),
  EwE's KS1.
- **SESPy link (1.30):** press interventions and loop strengths on an Ecopath
  model through [SESPy](https://github.com/razinkele/SESPy)
  (`pypath.analysis.sespy_link`; SESPy is installed separately).
- **Balance check (1.11):** `check_ecopath_balance` reports negative
  respiration.

## Individual-based models

- **Monthly coupling (1.31):** an IBM group takes one step per month under
  RK4 and AB. Its consumption is charged to its prey through the consumption
  matrix, and its migration follows the group's Ecopath immigration and
  emigration (with rate forcing per link and of immigration).
- **Visiting stocks (1.32):** `VisitorSmeltIBM`, adults that arrive, feed,
  are eaten and leave without spawning in the system.
- **Temperature-dependent appetite (1.33):** `TemperatureResponse`, a
  Thornton–Lessem curve. `SmeltParams.baltic_defaults()` uses adult rainbow
  smelt values (Lantry & Stewart, 1993).

See [Individual-Based Model](examples/ibm.md).

## Web app (pypath-shiny)

- Runs that do not block the app, with Cancel for Ecosim, Ecospace and IBM
  runs and a measured run-time estimate.
- An example-model picker on the Ecosim page, an Info button with each
  example's provenance, and the Curonian Lagoon example with its 29-box grid.
- Per-predator prey switching on the Ecosim page, a run's notes in the
  results, and a choice of fast-group rule for imported databases.
- Box output from SHYFEM models on the Ecospace page.
- Network indices on the Analysis page (pypath-shiny 1.30–1.31): cycling and
  indirect-flow indices, the cycled throughflow of each group where flow
  cycles, EwE's total system
  throughput and B/TST, and living biomass. From 1.31.3 to 1.31.5 the
  Ecopath page's Total Production box and trophic-level and EE plots, the
  Analysis page's diet matrix, and the Results page's trophic-level plot,
  trophic pyramid, food-web diagram and diet table pick groups by type, so
  they are right in any group order.
- A dark theme, theme-aware charts, cell tooltips, tables with fixed
  headings, a collapsible menu and refreshed Home and About pages.
