# Core API Reference

The core module implements the Ecopath mass-balance solver, Ecosim dynamic
simulation, and supporting subsystems (stanzas, forcing, optimization).

## Functional Development Workflows

This reference now covers functional developments added around the baseline
Ecopath/Ecosim pipeline.

| Workflow | Primary API Entry Points | Typical Outcome |
|----------|--------------------------|-----------------|
| **Balanced baseline modeling** | `create_rpath_params()`, `rpath()`, `rsim_scenario()`, `rsim_run()` | Mass-balanced static model and dynamic biomass trajectories |
| **Recruitment-aware dynamics** | `RickerRecruitment`, `BevertonHoltRecruitment`, `MyersRecruitment`, `RsimScenario.set_recruitment_model()`, `RsimScenario.apply_recruitment_to_forcing()` | Group-specific recruitment multipliers injected into monthly forcing |
| **Metabolism scaling** | `TemperatureDependence`, `MetabolicModel`, `compute_temperature_adjusted_metabolism()` | Temperature/body-size adjusted metabolic rates |
| **Fishing strategy prototyping** | `DynamicLogisticSelectivity`, `TimeVaryingSelectivity`, `SpatialSelectivity`, `FishingOptimization` | Selectivity and effort-allocation experiments before full scenario runs |
| **Uncertainty and risk** | `SensitivityAnalyzer`, `UncertaintyPropagation`, `RiskAssessment` | Local/global sensitivity, ensemble uncertainty, collapse/extinction risk metrics |

### Recruitment-enabled scenario pattern

```python
from pypath import rsim_scenario
from pypath.core.recruitment import RickerRecruitment

scenario = rsim_scenario(model, params, years=range(1, 51))
scenario.set_recruitment_model("Cod", RickerRecruitment(alpha=0.8, beta=0.02, rmax=1.5))

ssb = {"Cod": 1200.0}
scenario.apply_recruitment_to_forcing(month_index=0, time=0.0, ssb_by_group=ssb)
```

## Ecopath (Mass-Balance)

::: pypath.core.ecopath
    options:
      show_root_heading: true
      members_order: source

## Parameters

::: pypath.core.params
    options:
      show_root_heading: true
      members_order: source

## Ecosim (Dynamic Simulation)

The Ecosim engine runs time-dynamic food web simulations using foraging
arena theory. Key entry points:

- `rsim_scenario()` — create a scenario from a balanced Ecopath model
- `rsim_run()` — run the simulation with RK4 or Adams-Bashforth integration,
  or with a continuous SciPy solver (see below)

### Integration methods

| Method | Description |
|--------|-------------|
| `"RK4"` | 4th-order Runge-Kutta. Stable, self-starting. Good for short runs. |
| `"AB"` | Adams-Bashforth 2-step (matches Rpath). Uses 1 month RK4 warmup then AB2: `B_{n+1} = B_n + dt/2 * (3*f_n - f_{n-1})`. Includes dynamic fast equilibrium for NoIntegrate groups and Rpath-style biomass bounds. Recommended for calibration and comparison with EwE/Rpath. |
| `"lsoda"`, `"dop853"`, `"radau"`, `"bdf"` | Continuous pathway (not EwE parity): SciPy's `solve_ivp`, one call per month, with the defect corrections applied. Results differ from EwE by design; see [Continuous Integration Pathway](#continuous-integration-pathway). |

### Consumption formula

The consumption kernel uses the full Rpath foraging arena functional response:

```
Q = QQbase * PDY * PYY^(HandleSwitch*COUPLED) *
    DD / (DD - 1 + ((1-Hself)*PYY + Hself*HandleSuite)^(HandleSwitch*COUPLED)) *
    VV / (VV - 1 + (1-Sself)*PDY + Sself*PredSuite)
```

Where `PredSuite` and `HandleSuite` are pooled competitor biomass sums
across all predator-prey links sharing the same prey or predator.

The pooling weights (`PredPredWeight`, `PreyPreyWeight`) are Rpath's: VV is
converted to a rate, `VV * QQ / B_prey`, before the weight formula, and each
prey's (predator's) weights are normalised to sum to 1.

### Foraging time

Predators dynamically adjust foraging time using the Rpath formula:

```
Ftime_new = 0.1 + 0.9 * Ftime_old * ((1 - FtimeAdj) + FtimeAdj * QBopt / (FoodGain / B))
```

Capped at 2.0. Groups with `FtimeAdj = 0` do not adjust foraging time.

### NoIntegrate groups (fast equilibrium)

Groups flagged as NoIntegrate (typically detritus, meiobenthos, and other
fast-turnover groups) use instantaneous equilibrium instead of ODE
integration when running with the AB method:

```
biomeq = TotGain / (TotLoss / B)
B_new = 0.5 * biomeq + 0.5 * B_old
```

This matches Rpath's SORWT=0.5 smoothing.

::: pypath.core.ecosim
    options:
      show_root_heading: true
      members_order: source

## ODE Derivatives

The consumption kernel and derivative vector used by the Ecosim ODE solver.

Key functions:

- `deriv_vector()` — compute dB/dt for all groups at a given state
- `_compute_consumption_python()` — foraging arena consumption matrix (Rpath-compatible)
- `compute_biomeq()` — fast equilibrium for NoIntegrate groups
- `integrate_rk4()` — single RK4 step
- `integrate_ab()` — single AB2 step with Rpath-style biomass bounds

::: pypath.core.ecosim_deriv
    options:
      show_root_heading: true
      members_order: source

## Continuous Integration Pathway

`rsim_run(scenario, method="lsoda")` (or `"dop853"`, `"radau"`, `"bdf"`)
solves the continuous Ecosim equations month by month with SciPy's
`solve_ivp`. The month's forcing, effort, forced F or catch and forced
biomass are held; feeding time is a state (`dFt/dt = 12 (clip(target) - Ft)`
for groups with `FtimeAdj > 0`) and RiskTime is instantaneous. Stanza updates
and fleet dynamics run at the month boundaries; the stanza update and the
catch use the month's quadrature means (6-point Gauss-Legendre of the dense
output); fleet dynamics does not. The pathway applies the defect corrections
(R2, R4, R5, detritus fate applied once), solves handling time exactly from
a recalibrated Hden0 on a vectorised kernel, and interpolates EwE's mediation
lookup in float64, so it differs from EwE by design. Options go in
`solver_options` (anything else raises `ValueError` naming the key): `rtol`,
`atol` (the default follows `rtol`), `corrections` (`False` leaves out R2, R4,
R5 and DF once), `on_failure`, `hden_tol` (the handling-time tolerance,
default 1e-12, in (0, 1e-8]) and the options below.

- `jacobian`: `"reuse"` (default) or `"solver"`. LSODA, Radau and BDF reuse
  the finite-difference Jacobian across the monthly restarts, a fresh one
  costing `n_state + 1` evaluations; with `"reuse"` LSODA's `nfev` no longer
  counts the Jacobian columns, so compare cost by `rhs_evals`. Per month
  `jac_fresh` and `jac_reused`.
- `forcing_interpolation`: `"constant"` (default), `"linear"` or `"smooth"`.
  **Linear and smooth change the model**: they replace the month-held forcing
  by a mean-preserving tent or quadratic. Effort stays held monthly.
- `positivity`: `"clip"` (default) or `"log"` (log-transformed biomass
  states, the same equations).
- `fast_groups`: `"states"` (default) or `"quasi-steady"`, with `qs_rate`
  (per year, default 365). **Quasi-steady changes the model**: the selected
  fast groups are solved for their equilibrium instead of integrated, which
  suits DOP853; see `qs_groups` and `qs_separation` (a WARNING below 10) in
  `solver_info`.

**Which method:** LSODA is the default; use BDF for stiff models (LT2022:
11.3 x RK4 against 17.3 x on LSODA on the Python consumption loop (numba not
installed, or `PYPATH_NUMBA_CONSUMPTION=0`); 32.5-33.3 x against 50.5-54.1 x
with numba's consumption kernel, where RK4 runs about 2-3 x faster, measured
2026-11-17); DOP853 for non-stiff models and under
quasi-steady groups.

`RsimOutput.solver_info` records the corrections that act, the EwE numerics
switches ignored, `atol` (the biomass atol; `atol_ftime` lists the
feeding-time states' atol, the tail of the solver's vector), `rhs_evals`,
`ftime_groups` and per-month solver statistics: `nfev`, `steps`, `degraded` (a
month whose means fell back to the start state), `hden_passes_max`,
`hden_residual_max` (the largest relative residual of the solved handling
time), `kernel_check` (the vectorised consumption pass against the link loop),
`ftime_range`, `last_step` (the month's last full step; every month leaves its
first step to the solver), and the mass budget: `budget_residual` and
`pool_budget_residual` (None in a month with forced biomass, and under
quasi-steady groups; the month residual has a floor of about 1e-9 from the
quadrature, it is not a leak), `nutrient_floor` and `negative_export`. A
failed month raises `RuntimeError` naming the month. `out_Catch` is the
integral of F x B over the month; EwE's month-end booking is in
`out_Catch_month_end`. Pooled models (ScrambleSelf > 0) now use Rpath's
scramble weights on every method. `docs/parity/continuous_path.md` has the
options, the corrections, the validation and the cost.

```python
out = rsim_run(scenario, method="lsoda", solver_options={"rtol": 1e-8})
out.solver_info["corrections"]
```

::: pypath.core.ecosim_continuous
    options:
      show_root_heading: true
      members_order: [__all__, source]

## Advanced Ecosim (State Forcing & Diet Rewiring)

`rsim_run_advanced` runs `rsim_run`. State forcing and diet rewiring are not
implemented in this version and raise `NotImplementedError`. Prey switching
(EwE `SwitchPower`) is available instead of diet rewiring: set
`scenario.params.SwitchPower`, or use the Prey Switching control on the app's
Ecosim page.

::: pypath.core.ecosim_advanced
    options:
      show_root_heading: true
      members_order: source

## Stanzas (Multi-Stanza Groups)

::: pypath.core.stanzas
    options:
      show_root_heading: true

## Adjustments

::: pypath.core.adjustments
    options:
      show_root_heading: true

## Forcing

::: pypath.core.forcing
    options:
      show_root_heading: true

## Recruitment Models

Stock-recruitment relationships and larval connectivity helpers for
advanced population replenishment dynamics.

::: pypath.core.recruitment
    options:
      show_root_heading: true

## Ecosim Recruitment Wiring

Runtime wiring that patches recruitment processes into `RsimScenario`
and Ecosim time stepping.

::: pypath.core.ecosim_recruitment
    options:
      show_root_heading: true

## Metabolism

Temperature- and size-dependent metabolic scaling utilities.

::: pypath.core.metabolism
    options:
      show_root_heading: true

## Fishing Management

Selectivity and management strategy helpers for dynamic fishing controls.

::: pypath.core.fishing_management
    options:
      show_root_heading: true

## Sensitivity & Uncertainty Analysis

Screening, uncertainty propagation, and risk-assessment helpers
for scenario robustness analysis.

::: pypath.core.sensitivity_analysis
    options:
      show_root_heading: true

## Optimization

Parameter-fitting and search utilities for core Ecosim calibration.

Scenario-level management optimization is documented in
[Analysis API: Scenario Optimization](analysis.md#scenario-optimization).

::: pypath.core.optimization
    options:
      show_root_heading: true

## Plotting

::: pypath.core.plotting
    options:
      show_root_heading: true

## Analysis & Network Indices

Mixed Trophic Impacts, network indices (connectance, omnivory), and
Ecosim output summary statistics.

::: pypath.core.analysis
    options:
      show_root_heading: true
      members_order: source

## Autofix (Stability Diagnostics)

Automatic parameter diagnostics and repair routines to prevent Ecosim
simulation crashes and improve model stability.

Key functions:

- `diagnose_crash_causes()` — identify critical issues (EE > 1, incomplete
  diets) and warnings (low biomass, high vulnerability, extreme QQ)
- `autofix_parameters()` — automatically cap vulnerabilities, enforce minimum
  biomass, reduce extreme density dependence
- `validate_and_fix_scenario()` — combined validation and repair in one step
- `AutofixResult` — dataclass with applied fixes and diagnostic info

See the [Autofix Guide](../guides/autofix.md) for practical usage.

::: pypath.core.autofix
    options:
      show_root_heading: true
      members_order: source

## Sparse Link Array

Compressed prey-predator link lists for efficient consumption kernel
computation in sparse food webs.

::: pypath.core.link_array
    options:
      show_root_heading: true

## Constants

Physical and biological constants used throughout PyPath.

::: pypath.core.constants
    options:
      show_root_heading: true

## Time Series & Calibration

Time series data structures for observed data and calibration against
EwE reference series.

::: pypath.core.timeseries
    options:
      show_root_heading: true
      members_order: source

## Calibration

Sum-of-squares fitting against reference time series.

::: pypath.core.calibration
    options:
      show_root_heading: true
      members_order: source

## Mediation Functions

Trophic mediation functions that modify predator-prey vulnerability
based on the biomass of a mediating group.

::: pypath.core.mediation
    options:
      show_root_heading: true
      members_order: source

## Pedigree System (Phase 1B.1)

Data quality tracking using EwE pedigree indices (0-4 scale mapping to
HIGH/MEDIUM/LOW confidence). Integrates with Monte Carlo sampling for
uncertainty quantification.

::: pypath.core.pedigree
    options:
      show_root_heading: true
      members_order: source

**Key Classes:**
- `PedigreeQuality` — Enum mapping EwE pedigree indices to quality levels
- `EwePedigreeConfig` — Configuration for pedigree parameters (index, min, max)
- `PedigreeContainer` — Multi-group pedigree management with validation

## Monte Carlo Sampling

::: pypath.core.montecarlo
    options:
      show_root_heading: true
      members_order: source

## Taxonomic Linkage System (Phase 1B.2)

Hierarchical taxonomic linking for species identification across external
databases (WoRMS, ITIS, FishBase). Supports multi-level taxonomy assignment,
validation, and integration with biodiversity data systems.

::: pypath.core.taxonomy
    options:
      show_root_heading: true
      members_order: source

**Key Classes:**
- `TaxonLink` — Full taxonomic hierarchy (kingdom through species) with external IDs
- `TaxonomyLinkage` — Multi-group taxonomy container with WoRMS integration stubs
- `resolve_worms_link()` — Look up WoRMS taxon by name (stub function)
- `batch_resolve_worms_taxonomy()` — Batch resolution for multiple groups

**Integration with biodata.py:**
- `integrate_taxonomy_with_biodata()` — Merge taxonomy with FishBase/WoRMS data
- `resolve_worms_taxonomy()` — Fetch and store WoRMS records
- `sync_taxonomy_with_rpath()` — Sync TaxonomyLinkage with RpathParams

## Size Distribution System (Phase 1B.3)

Population size structure and age-size conversions. These classes stand
alone: the multi-stanza code and the IBM do not use them.

::: pypath.core.size
    options:
      show_root_heading: true
      members_order: source

**Key Classes:**
- `SizeClass` — Size interval definition with midpoint, width, and contains logic
- `SizeDistribution` — Population size distribution (PSD) container with statistics
- `SizeStructure` — Multi-group size distributions with aggregation

**Von Bertalanffy Functions:**
- `vb_length(age, Loo, K, t0)` — Age-to-length conversion
- `vb_age(length, Loo, K, t0)` — Length-to-age conversion
- `age_at_size_class()` — Estimate mean age from size interval
- `estimate_psd_from_vb()` — Generate theoretical PSD from VBGF parameters

## Fleet & Discard Dynamics (Phase 1B.4)

Data classes for fleets: gear types, catchability, effort allocation and
the routing of discards to their fates. They stand alone: Ecopath and Ecosim
take a model's fleets from `RpathParams`, not from these classes.

::: pypath.core.fleet
    options:
      show_root_heading: true
      members_order: source

**Key Classes:**
- `GearType` — Enum for 6 gear types (SEINE, NET, TRAP, TRAWL, HOOK, OTHER)
- `FleetGroup` — Fleet definition with catchability matrix, fuel efficiency, base effort
- `DiscardPath` — Discard routing with 4 fates (lost, predation, detritus, benthos)
- `FleetDynamics` — Multi-fleet container with allocation and validation

**Allocation Functions:**
- `allocate_catch()` — Distribute catch among prey based on catchability
- `allocate_discards()` — Route discards to specified fates
- `estimate_catch_value()` — Economic value estimation (stub)
- `estimate_fuel_cost()` — Fuel cost calculation (stub)

## Nutrient Cycling System (Phase 1B.5)

Ecosystem-level nutrient cycling (N, P, C) with excretion, uptake kinetics,
and stoichiometric relationships, with Monod saturation of a producer's
uptake. These classes stand alone: Ecosim's nutrient limitation does not
read them.

::: pypath.core.nutrients
    options:
      show_root_heading: true
      members_order: source

**Key Classes:**
- `NutrientElement` — Enum for N, P, C with molecular weights
- `NutrientContent` — Elemental composition (%) with validation
- `NutrientExcretion` — Excretion rates with fecal/dissolved partitioning
- `NutrientUptake` — Producer kinetics (half-saturation, max rate)
- `NutrientCycle` — Ecosystem-level cycling with mass balance

**Key Functions:**
- `NutrientUptake.calculate_uptake()` — Monod saturation of a producer's uptake
- `validate_nutrient_cycle()` — Consistency checks across groups
- `estimate_excretion_from_pb()` — Heuristic excretion estimation from P/B

## Enhanced Landings System (Phase 1B.6)

Catch and landings tracking with temporal (seasonal) distribution, landing
types, and aggregation. These classes stand alone: an Ecosim run does not
read them.

::: pypath.core.landings
    options:
      show_root_heading: true
      members_order: source

**Key Classes:**
- `LandingType` — Enum for 5 catch categories (COMMERCIAL, SUBSISTENCE, RECREATIONAL, UNREPORTED, DISCARDS)
- `LandingRecord` — Month-level catch tracking with optional value and fleet ID
- `LandingSeasonality` — Monthly catch distribution patterns (12-element array)
- `LandingsData` — Multi-record container with aggregation and validation

**Key Functions:**
- `estimate_seasonality_from_records()` — Infer monthly patterns from data
- `aggregate_landings()` — Flexible aggregation (by group, year, type, season)
- `validate_landings()` — Consistency checks of a set of records

## Sensitivity Analysis

Morris OAT screening and Sobol variance-based sensitivity analysis.

::: pypath.core.sensitivity
    options:
      show_root_heading: true
      members_order: source

## Simplified contaminant tracer (`ecotracer`)

Track contaminant concentrations through the food web coupled to
Ecosim biomass dynamics. This is PyPath's own simplified tracer, not a
port of EwE's Ecotracer: it has no environment pool, and its uptake and
loss terms differ, so its results are not EwE Ecotracer output.

::: pypath.core.ecotracer
    options:
      show_root_heading: true
      members_order: source

## Fleet Dynamics

Dynamic fleet effort response to profitability with quota management.

::: pypath.core.fleet_dynamics
    options:
      show_root_heading: true
      members_order: source

## Ecological Indicators

Ecosystem-level indicators including Ulanowicz flow analysis,
Finn Cycling Index, transfer efficiency, and system maturity indices.
What each index means, how the flow network is built and what the
indices were checked against: [Ecological Network Analysis](../guides/network-analysis.md).

::: pypath.core.indicators
    options:
      show_root_heading: true
      members_order: source

