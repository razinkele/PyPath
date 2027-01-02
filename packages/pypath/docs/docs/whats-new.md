# What's new since 1.0

A summary by theme of pypath-ewe 1.1 to 1.38 and the matching pypath-shiny
releases. Each release's own entries are in the
[changelog](https://github.com/razinkele/PyPath/blob/main/packages/pypath/CHANGELOG.md).
To install the current version, see [Installation](installation.md).

## Installation

- Releases are published as conda packages on the `razinka` channel; the
  PyPI packages stay at 0.3.0 ([Installation](installation.md)).
- Python 3.11 or later is required (Python 3.10 was dropped in 1.9.0).

## Upgrading to 1.38

pypath-ewe 1.38 and pypath-shiny 1.32 carry the fixes of a review of the
whole code base. They add little. What a script written for 1.37 may meet is
of three kinds.

Calls that refuse what they used to take in silence:

- `rsim_scenario` refuses a key of `scenario_overrides` that it does not
  read, and names the keys it has. A misspelt key used to leave the default
  in place.
- `set_handling_time` refuses a value below 1, which it used to take.
- `sample_parameters` and a Monte Carlo run refuse a sampling method other
  than `"lhs"` and `"random"`, which are read in any case. Any other name
  used to draw plain random samples.
- `NutrientUptake.calculate_uptake` needs the nutrient named,
  `nutrient="N"` or `"P"`, and uses that nutrient's half-saturation
  constant. It took a level and a rate, and used the rate in the constant's
  place.

A run that is asked for more `years` than its scenario holds is refused with
the reason, where `rsim_run` stopped with an index error: build the scenario
for the period to run.

Runs that say what they leave out. A run warns, and keeps the note in its
output's `notes`, when the scenario holds something the run does not apply:
a parameter ramp, an environmental forcing, a recruitment model while every
recruitment multiplier is still 1, `BURN_YEARS`, a scenario that is not
`COUPLED`, and under the EwE rule set a link's handling time. A run cannot
tell whose values the recruitment multipliers hold: once one of them is not
1, it says nothing of a recruitment model.

Results that change:

- `set_vulnerability` and `set_handling_time` set the link of the predator
  and prey named. Called with names, they used to set another link or fail.
- `crash_year` and `crashed_groups` count a group as crashed below a
  ten-thousandth of its own base biomass. The limit was one biomass, 1e-4,
  for every group, so a group with a smaller base biomass was reported as
  crashed in a run in which nothing moves.
- Under the Rpath rule set the first Adams-Bashforth month is Rpath's: an
  Euler step for the groups it integrates, and its fast groups half-way to
  their equilibrium.
- A multi-stanza stock comes back when recruits enter a stanza that held no
  fish.
- `run_ecosim` reads the method's name in any case, as `rsim_run` does, and
  refuses a name it does not have. It took every spelling but `"rk4"` for
  Adams-Bashforth.
- `run_ensemble_rpath` applies a replicate's diet, catch, discard and
  biomass accumulation samples. It applied biomass, P/B, Q/B and EE only.
- A distribution's `bounds` hold every Monte Carlo sample.
- `create_regular_grid` counts a degree of longitude by the grid's latitude,
  and `create_1d_grid` reads its spacing as kilometres (see
  [Ecospace](#ecospace)).
- The smelt IBM draws a recruit's sex from the generator it is seeded with,
  so two runs with one seed agree.
- A fleet's effort shape is applied beside the `EcosimForcing` table of a
  database made by hand (1.38.1), so in an Ecosim run the fleet's effort
  follows the shape, except in the years in which the import's
  `timeseries_dataset` gives that effort, and under `fleet_dynamics`,
  where the fleet's capacity starts at the first month's effort. In a run
  with neither, 1.37 left the shape out there in silence, and the fleet
  fished at its base effort; the import of 1.38.0 stopped with an
  `IndexError` (see [Data import and export](#data-import-and-export)).
- A run with `fleet_dynamics` leaves the scenario's `ForcedEffort` and
  `FishQ` as they were (1.38.2). Up to 1.38.1 it wrote the effort the
  dynamics set into `ForcedEffort`, so a later run of the scenario without
  `fleet_dynamics` fished at that effort. A run that ended with a link
  closed by its TAC left that link's `FishQ` at 0, so a later run caught
  nothing on the link (see
  [Ecosim solvers and speed](#ecosim-solvers-and-speed)).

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
- **Fleet dynamics (1.38.2):** a run with `fleet_dynamics` leaves the
  scenario's `ForcedEffort` and `FishQ` as they were. The run
  used to write the effort the dynamics set into `ForcedEffort`, so a later
  run of the scenario without `fleet_dynamics` fished at that effort. A run
  that ended with a link closed by its TAC
  used to leave that link's `FishQ` at 0: a later run caught nothing on the
  link, and a run with the same TAC did not open it again, not even in a
  new quota year. The run's own results are those of 1.38.1.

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
- **Grids measured on the ground (1.38):** `create_regular_grid` reads its
  bounds as longitude and latitude and counts a degree of longitude by the
  grid's middle latitude: half-degree cells are about 3,080 km² at the
  equator and 1,745 km² between 55° and 56° N. `planar=True` keeps the
  lattice it built before, 111 km to a unit both ways. `create_1d_grid`
  reads its spacing as kilometres.
- **Seasonal protected areas (1.38):** `MPAZone(..., active_months=...)`
  takes twelve flags, January first, for the months of every year in which
  the zone is in force.
- **Runs on a grid (1.38):** `rsim_run_spatial` runs on the grid the
  scenario carries and reads `method` in any case. It holds a forced
  biomass, applies the overlap weights, the handling switch and a metabolic
  model, and reports each year's mean biomass (`annual_Biomass`) and a crash
  (`crash_year`, `crashed_groups`). It computes no catch. With IBM groups
  its notes say that they are stepped at every evaluation of the derivative,
  where `rsim_run` steps them once a month, and that a forced biomass is
  not held.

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
- **CSV bundles, both ways (1.38):** `write_ewemdb(..., backend="csv")`
  writes a model as a zip of CSV tables, and `read_ewemdb` reads it back:
  the Central Baltic example returns with its groups, its diet and its
  balance. An export carries a balanced model's diets, catches and detritus
  fates, the biomass accumulation rate, a mixotroph's type, the discards
  that die and a scenario's effort forcing. Protected areas and a mediation
  collection are written to a CSV bundle only.
- **Forcing and effort tables made by hand (1.38.1):** a database or CSV
  bundle made by hand may give a series by group in a table `EcosimForcing`.
  A scenario read from it now has an effort column for each fleet; the
  matrix had one column. So `adjust_fishing` on a gear works there, where it
  stopped with an `IndexError`, and a fleet's effort shape is applied: the
  import of 1.38.0 stopped with the same error, and 1.37 left the shape
  out. The one-column matrix also stopped an import given a
  `timeseries_dataset` that holds a fleet's effort series (an `IndexError`)
  and a run with `fleet_dynamics` (a `ValueError`); both work there now.
  An effort by time and gear in a table of its own (`EcosimFishing`,
  `EcosimEffort` and three more names) is applied to no run, as before;
  `ecosim_scenario_from_ewemdb` now logs a warning that says so and names
  the tables a fleet's effort is read from, `EcosimScenarioFleet` and
  `EcosimShapeFishRate`. A database with neither table is read as it was.
- **Names as written (1.38):** a group or fleet called `NA`, `None` or
  `null` keeps its name in an Access database, its SQLite copy and a CSV
  bundle, where pandas reads such a name as a missing value. In a parameter
  CSV a cell that holds only spaces is read as blank (`read_rpath_params`).
- **EwE database readers (1.38):** `read_ewe_samples` returns a database's
  samples as one container, with their discards and accumulation rates,
  ready for `run_ensemble_rpath`. `read_ecotracer` places a group's row by
  its id and reads one scenario. `read_fleet_dynamics` prices a landing by
  its fleet and reads costs as shares of the landed value. `read_mpa_config`
  reads EwE's protected areas. `read_mediation` reads the collection PyPath
  exported and refuses EwE's own functions. A database's Ecospace tables are
  read once, not once for each Ecosim scenario.
- **Species lookups (1.38):** a lookup gives up on WoRMS when no result
  comes within its `timeout`, and on an OBIS search after three times that,
  and says what kept it from an answer. Suggested habitat preferences use
  the depth range a species record has.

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
- **Groups by type, values by name (1.38):** `ecosystem_indicators`,
  `plot_foodweb` and `plot_trophic_spectrum` pick groups by type, so they
  are right in any group order. `summarize_ecosim_output` pairs each value
  with its own group, `check_ecosim_stability` leaves the fleets out and
  runs `burn_years` years, and `diagnose_crash_causes` reads each group's
  own numbers.
- **Calibration (1.38):** `EcosimOptimizer` and `PestCalibrator` fit the
  group they are given. `EcosimOptimizer` refuses a parameter it cannot set
  before a run starts: a group's Q/B, a name it does not know, a number the
  model does not have. `PestCalibrator` refuses an observation that is not a
  biomass when it is added. It still takes a biomass observation that the
  run does not reach, by its time or its group, and counts it with a
  residual of 0: it does not move the fitted values, and it makes their
  reported uncertainty smaller. Check the observations' years and groups
  against the run.
- **Spatial management evaluator (1.38):**
  `make_spatial_management_evaluator` counts the living groups only in its
  biomass figures and its collapse risk. Its `catch_total` is not a number,
  since a run on a grid computes no catch, and `ScenarioOptimizer` refuses
  an objective that is not a number.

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
- pypath-shiny 1.32: a click on a group in the food-web network lists its
  diet and its predators, and the biomass map on screen can be downloaded as
  a page of its own. A download, a database import or a species lookup no
  longer holds up the app for other users, and an import that ends late does
  not replace a later one. The Ecospace wizard keeps what was chosen on a
  step, saves a draft from any step and says when Auto-suggest cannot work;
  its regular grid has cells of the size asked for, and a hexagonal grid's
  borders and distances are in kilometres. A mixotroph's type can be entered
  in the Model Setup form and such a model balanced, and the Ecosim page
  keeps the multi-stanza age structure.
- A dark theme, theme-aware charts, cell tooltips, tables with fixed
  headings, a collapsible menu and refreshed Home and About pages.
