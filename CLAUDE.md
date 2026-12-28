# PyPath - Ecopath with Ecosim in Python

## Project Overview

PyPath is a Python implementation of the Ecopath with Ecosim (EwE) framework for aquatic food web modeling. It is organized as a monorepo with two independently publishable packages.

## Repository Structure

```
packages/
  pypath/                          # Core algorithms (PyPI: pypath-ewe)
    src/pypath/
      core/                        # Ecopath, Ecosim, Ecospace engines
        ecopath.py                 # rpath() - mass-balance solver
        ecosim.py                  # rsim_run(), rsim_scenario()
        ecosim_deriv.py            # deriv_vector() - ODE derivatives
        params.py                  # create_rpath_params(), RpathParams
        stanzas.py                 # Multi-stanza age groups
        forcing.py                 # Environmental forcing
        optimization.py            # Parameter optimization
        plotting.py                # Food web visualization
      io/                          # Data import/export
        ewemdb.py                  # EwE model database reader
        biodata.py                 # OBIS/WoRMS/FishBase integration
        ecobase.py                 # EcoBase import
      spatial/                     # Ecospace spatial modeling
        integration.py             # Spatial simulation runner
        dispersal.py               # Species dispersal
        connectivity.py            # Patch connectivity
        habitat.py                 # Habitat preferences
      analysis/                    # Pre-balance diagnostics
      ibm/                         # Individual-Based Model module
        base.py                    # SuperIndividual, IBMStepResult, IBMGroup ABC
        bioenergetics.py           # Wisconsin model (growth, metabolism, Q10)
        predation.py               # Size-structured predation mortality
        behavior.py                # Spatial movement + adaptive foraging
        reproduction.py            # Stochastic spawning + larval survival
        integration.py             # Derivative override + mass balance checker
        smelt.py                   # SmeltIBM concrete implementation for Baltic smelt
        development.py             # Early life stage params (EggParams, YolkSacParams, LarvalParams, OxygenParams, ZoneParams)
        calibration_els.py         # ELS calibration, LHS sensitivity, PRCC analysis
    tests/                         # ~4,300 core tests (IBM included)
    example_model_data/            # CSV example model files
    docs/                          # MkDocs API documentation
    pyproject.toml                 # pypath-ewe

  pypath-shiny/                    # Web frontend (PyPI: pypath-shiny)
    src/pypath_shiny/
      app.py                       # Shiny app entry point, main()
      config.py                    # App configuration, VALIDATION
      pages/                       # UI page modules
        ecopath.py, ecosim.py, ecospace.py, prebalance.py,
        validation.py, analysis.py, data_import.py, results.py,
        home.py, about.py, utils.py, ibm.py, ...
      static/                      # CSS, logos, icons
    tests/                         # ~1,400 app tests
      ui/                          # Playwright UI tests (optional)
    pyproject.toml                 # pypath-shiny
```

## Package Details

| | pypath-ewe | pypath-shiny |
|---|---|---|
| **PyPI name** | `pypath-ewe` | `pypath-shiny` |
| **Import** | `import pypath` | `import pypath_shiny` |
| **Version** | 1.37.3 | 1.31.6 |
| **Conda** | `conda install -c razinka pypath-ewe` | `conda install -c razinka pypath-shiny` |
| **Dependencies** | numpy, pandas, scipy, matplotlib | pypath-ewe, shiny, shinyswatch |
| **Entry point** | Library | `pypath-shiny` CLI command |

Dependency direction: `pypath-shiny` depends on `pypath-ewe`, never the reverse.

## Development Setup

```bash
pip install -e "packages/pypath[dev]"
pip install -e "packages/pypath-shiny[dev]"
```

## Running Tests

```bash
# Core tests (fast, excludes slow/integration)
pytest packages/pypath/tests/ -q -m "not integration and not slow" --ignore=packages/pypath/tests/scripts

# Full core tests
pytest packages/pypath/tests/ -q --ignore=packages/pypath/tests/scripts

# Shiny app tests (exclude Playwright UI tests)
pytest packages/pypath-shiny/tests/ -q --ignore=packages/pypath-shiny/tests/ui

# Single test file
pytest packages/pypath/tests/test_ecosim.py -v
```

## Code Style

- Formatter: `ruff format` (line-length 88); CI fails on `ruff format --check packages/`
- Linter: `ruff check packages/` (E, F, I, W rules; E501 ignored)
- Python: >=3.11
- Logging: use `logger = logging.getLogger(__name__)` with `logger.debug()`, never bare `except Exception: pass`

## Key Conventions

- Test data paths must use `Path(__file__).parent / "data" / ...` (never hardcoded relative to repo root)
- Shiny app imports use `from pypath_shiny.pages import ...` (never `from pages import ...`)
- Core library imports use `from pypath.core.ecopath import rpath` etc.
- Tests that import from `pypath_shiny.*` belong in `packages/pypath-shiny/tests/`, not core
- The `scripts/` directory at repo root contains standalone analysis scripts

## Phase 1B.7 Release (v0.5.3)

- 6 new modules added: pedigree, taxonomy, size, fleet, nutrients, landings
- 3,645 lines of production code
- 336 comprehensive tests (all passing)
- 200+ KB of documentation
- 6 Jupyter notebooks
- Improved EwE parity: 35/84 (41.7%, +4.8 points)
- Improved Ecopath parity: 14/17 (82%, +23 points)
## CI Workflows

In `.github/workflows/`:

- `ci.yml` - core package: parity audit, lint, format check, fast tests (every push and pull request)
- `ci-shiny-smoke.yml` - the app's unit tests and a browser smoke test
- `ci-auto-fix.yml` - after a failed CI run, reports the lint and format fixes ruff would make
- `ci-performance-benchmarks.yml` - spatial benchmark gate
- `integration-tests.yml` - weekly: every core test but the benchmarks, with the extras installed
- `shiny-browser-tests.yml` - weekly: the app's browser tests (`packages/pypath-shiny/tests/ui`)
- `docs.yml` - builds the documentation strictly (pull requests) and deploys it (main)
- `parity-audit.yml`, `parity-coverage.yml` - EwE table parity reports
- `release.yml` - releases both packages (semantic-release)
- `conda-build.yml` - builds and publishes the conda packages
- `deploy.yml` - deploys the app to the Shiny Server on a merge to main
- `deploy-test.yml` - dry run of the deploy
