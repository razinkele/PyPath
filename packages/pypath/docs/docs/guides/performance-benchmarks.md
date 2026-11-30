# Performance Benchmarks

## Engine speed beside EwE 6 and EwE-F

Since pypath-ewe 1.26.2 Ecosim's RK4 months run as one loop compiled with
[numba](https://numba.pydata.org/), and since 1.26.3 Ecospace's cells and months
do too. Install the extra to get it: `pip install "pypath-ewe[numba]"` (the conda
package includes numba). Without numba the same calculation runs in Python.

The compiled RK4 month covers the EwE and Rpath rules' usual options (foraging
arena, handling time, nutrient limitation, multi-stanza groups, forcing,
migration, detritus, fast-equilibrium groups). A run that uses mediation, prey
switching, IBM groups, UseVarPQ or a metabolic model keeps the Python step even
with numba installed (`pypath.core.ecosim_fast.unsupported_reason` names the
cause), and so takes the pre-1.26.2 time. The figures below are for runs on the
compiled path, after the first run of the process.

Measured on 2026-11-30 with pypath-ewe 1.26.3, `scripts/benchmark_engines.py`,
one thread. Times are milliseconds per simulated year of Ecosim with RK4: the
slope of the wall time over runs of 10, 20 and 40 years.

**Beside EwE-F** (Linux, Intel i9-10940X; EwE-F built from its current sources)

| Model | Groups | PyPath | EwE-F, its Makefile's flags | EwE-F, `-O2` |
|---|---:|---:|---:|---:|
| Central Baltic | 22 | 0.99 | 2.83 | 1.07 |
| Curonian Lagoon | 20 | 0.79 | 1.75 | 0.78 |
| Lithuanian Coast | 45 | 2.41 | 11.37 | 3.95 |
| Black Sea* | 23 | 1.17 | 1.84 | 0.97 |

\* PyPath's reading of EwE-F's Black Sea case does not yet follow EwE-F's
trajectory, so this row compares the cost of a model of that size only. On the
other three the end biomasses after 10 years agree to a median 0.006-0.009 %.

**Beside EwE 6.7.144** (Windows Server 2025, 2-core GitHub runner, the same
EwE database read by both)

| Model | PyPath | EwE 6 | Ecopath solve, PyPath / EwE 6 |
|---|---:|---:|---:|
| Black Sea | 0.52 | 1.68 | 4.4 ms / 4.0 ms |
| LT2022 (45 groups) | 0.75 | 5.37 | 4.6 ms / 4.2 ms |

The two tables come from different machines; do not rank EwE 6 against EwE-F
from them. Before 1.26.2 PyPath took 6 to 18 times EwE-F's time per simulated
year and 9 to 15 times EwE 6's.

What is not faster:

- **Adams-Bashforth** (`method="AB"`) is not compiled: about 14-45 ms per
  simulated year on the same models.
- **Continuous solvers** (LSODA, BDF, Radau, DOP853) call the Python
  derivative. On the Lithuanian Coast model 50 years take 0.11 s with RK4,
  1.2 s with AB and 31 s with LSODA.
- **Starting up.** The first run in a new Python process loads the compiled
  code; a whole run of a model from its files takes 1-2.5 s, most of it Python
  and numba starting.

### Switching the compiled code off

The compiled paths are on by default when numba is installed. Each can be
turned off by setting an environment variable to `0` (or `false`, `no`, `off`)
before `pypath` is imported:

| Variable | Turns off | Results with it on |
|---|---|---|
| `PYPATH_FAST_RK4` | Ecosim's compiled RK4 month | identical to the Python path |
| `PYPATH_NUMBA_CONSUMPTION` | the compiled consumption kernel | identical |
| `PYPATH_FAST_ECOSPACE` | Ecospace's compiled cell loop | identical |
| `PYPATH_FAST_ECOSPACE_MONTH` | Ecospace's compiled month | equal to round-off (about 1e-15 relative): diffusion adds its terms in another order |

## Spatial regression gate

This section defines the deterministic benchmark gate used for spatial-performance regression checks.

## Scope

The benchmark suite is in:

- `packages/pypath/tests/benchmarks/test_spatial_benchmarks.py`
- Baseline medians: `packages/pypath/tests/benchmarks/spatial_benchmark_baseline.json`

Benchmarks currently cover:

1. `diffusion_10x10` (100-patch diffusion flux)
2. `combined_flux_10x10_10groups` (combined diffusion/advection flux path)
3. `spatial_simulation_5year_10x10` (5-year coupled spatial run)

## Local execution

```bash
python -m pytest packages/pypath/tests/benchmarks/test_spatial_benchmarks.py -q -m "benchmark" --tb=short
```

To export machine-readable benchmark results:

```bash
PYPATH_BENCHMARK_OUTPUT=benchmark-results.json python -m pytest packages/pypath/tests/benchmarks/test_spatial_benchmarks.py -q -m "benchmark" --tb=short
```

## CI gating

Workflow: `.github/workflows/ci-performance-benchmarks.yml`

Triggers:

- Pull requests that touch core runtime/tests/workflow files
- Weekly schedule (`0 3 * * 1`)
- Manual `workflow_dispatch`

The workflow produces:

- `benchmark-results.json` artifact (raw timings)
- `benchmark-summary.md` artifact and step summary table (current vs baseline)

## Configurable thresholds

All thresholds are environment-configurable so they can be tuned for CI hardware:

| Variable | Default | Meaning |
|---|---:|---|
| `PYPATH_BENCH_DIFFUSION_MAX_SECONDS` | `0.005` | Absolute max median for `diffusion_10x10` |
| `PYPATH_BENCH_COMBINED_FLUX_MAX_SECONDS` | `0.05` | Absolute max median for `combined_flux_10x10_10groups` |
| `PYPATH_BENCH_SIMULATION_5Y_10X10_MAX_SECONDS` | `30` | Absolute max median for `spatial_simulation_5year_10x10` |
| `PYPATH_BENCH_REGRESSION_MAX_RATIO` | `1.5` | Max allowed median ratio vs baseline |
| `PYPATH_BENCH_THRESHOLD_SCALE` | `1.0` | Multiplier applied to absolute thresholds |

A benchmark must satisfy both checks:

- `median <= absolute_threshold * threshold_scale`
- `median <= baseline_median * regression_ratio`

## Baseline calibration on CI hardware

When CI hardware or workload changes significantly:

1. Run the benchmark workflow on `main` without code changes.
2. Review `benchmark-results.json` artifact medians.
3. Update `spatial_benchmark_baseline.json` with the new medians.
4. Keep `PYPATH_BENCH_REGRESSION_MAX_RATIO` conservative (for example `1.3`-`1.5`) to avoid noisy failures while still detecting regressions.

This keeps gating deterministic while preserving sensitivity to meaningful slowdowns.
