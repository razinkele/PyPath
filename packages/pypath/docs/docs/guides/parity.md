# Parity with EwE 6, EwE-F and Rpath

PyPath is checked against three other implementations of Ecopath with Ecosim:

| Implementation | What it is | How PyPath is compared with it |
|---|---|---|
| **EwE 6.7.144** | The reference desktop software (Visual Basic .NET, Windows) | A headless "oracle" built from the EwE 6.7.144 source tag, run on Windows CI runners on the same databases |
| **EwE-F** | An independent Fortran implementation (Akoglu et al. 2015, [doi:10.5194/gmd-8-2687-2015](https://doi.org/10.5194/gmd-8-2687-2015)) | The same test cases run through EwE-F's own binaries |
| **Rpath** | NOAA's R implementation ([NOAA-EDAB/Rpath](https://github.com/NOAA-EDAB/Rpath)) | Reference outputs extracted from Rpath with R scripts and stored in the test data |

The three do not agree with each other everywhere, so PyPath cannot match all of them at once. It follows **EwE 6** for models that come from EwE and **Rpath** for models built the Rpath way, as the next section explains.

## Which rules a model runs under

Every model carries a `compat` setting:

- **`"ewe"`** for models read from an EwE database (`read_ewemdb`), from EwE-F input files (`read_ewef`) or from EcoBase.
- **`"rpath"`** for models built from CSV files or in code, including the Rpath example REcosystem.

Ecosim chooses its equation rule from it. The rule decides how fast groups are integrated, how foraging time and vulnerability forcing enter the predation arena, and several smaller terms. You can always name the rule yourself:

```python
from pypath.core.ecosim import rsim_scenario

scenario = rsim_scenario(model, params, years=range(1, 51), fast_group_rule="ewe")
```

!!! note
    A test or script that expects EwE behaviour on a CSV-built model must pass `fast_group_rule="ewe"`; without it, the model runs under Rpath's rules.

## EwE 6

The oracle runs EwE 6.7.144's own code (`EwECore`) without its user interface, on the same database PyPath reads, and writes Ecopath results and Ecosim monthly biomass and catch to CSV files. PyPath's tests compare against those files.

| Part | Result |
|---|---|
| **Ecopath** | Biomass, EE and the other estimated parameters match to 1e-5 relative, including migration, biomass accumulation rates and other mortality entered in place of EE. |
| **Ecopath Statistics** | Total system throughput, biomass / total throughput and connectance match EwE's Statistics to 1e-6 relative on the LT2022 cases and the Black Sea test case (EwE computes in single precision). See [Ecological Network Analysis](network-analysis.md). |
| **Ecosim** (LT2022 Baltic model, scenarios 16, 15 and 7) | Median monthly biomass deviation 0.01–0.02 %, every group under 0.5 %. Multi-stanza age tables match EwE's stored values to 1e-6. EwE's own fit statistic for scenario 16 is 75.223; PyPath's run gives 75.211. |
| **Ecospace** (Black Sea test case) | Median deviation about 2.4 %, largest 26 %. Ecospace parity is the least complete part. |

EwE 6 behaviours that PyPath reproduces on purpose include its nutrient limitation of primary production, environmental response functions, detritus passed between detritus pools, non-additive predation mortality, and its multi-stanza Ecospace model (NewMultiStanza).

Every known difference from EwE 6.7.144 is listed, with its status and the EwE source lines involved, in the deviation register: [`docs/parity/deviations.md`](https://github.com/razinkele/PyPath/blob/main/docs/parity/deviations.md). Its main open and accepted items:

- **Ecospace:** time stepping (RK4 with an implicit diffusion step) and some capacity and movement details differ, so Ecospace runs of imported models are close to EwE's but are not EwE Ecospace output.
- **Ecopath:** an entered EE is not recomputed, a missing Q/B is not estimated, and a fractional group type is truncated.
- **Biomass accumulation on detritus groups in an EwE database** is not modelled yet; `read_ewemdb` warns and sets it to 0.
- **Ecotracer:** `core/ecotracer.py` is a simplified tracer, not EwE's Ecotracer.
- **Integration:** EwE 6 integrates Ecosim with RK4 only. PyPath also offers Adams–Bashforth and continuous solvers (LSODA, BDF, Radau, DOP853); those are PyPath options, not parity paths.

## EwE-F

EwE-F follows EwE 6's equations but is a separate code base, so it is an independent check, especially of the readers.

| Part | Result |
|---|---|
| **Ecopath** | The example models Central Baltic, Curonian Lagoon and Lithuanian Coast balance to Ecopath-F's own solution (biomass and EE per group). On LT2022, living groups' EE match EwE-F to 1e-4. |
| **Ecosim** | On Central Baltic, Curonian Lagoon and Lithuanian Coast the median deviation from EwE-F is at most 0.009 %. |
| **Black Sea** | Differences remain where the EwE-F release differs from EwE 6, in detritus biomass accumulation and in predator links on particulate organic matter. With both corrected in EwE-F's sources, the case agrees to about 0.1 %. PyPath keeps EwE 6's behaviour. |

The same Black Sea model also exists as an EwE 6 database. Read through `read_ewemdb`, it gives the same Ecopath balance and Ecosim settings as the EwE-F files read through `read_ewef`: two independent import paths for one model.

## Rpath

The reference outputs come from the Rpath example REcosystem; Rpath 1.2.0 is the latest release checked.

| Part | Result |
|---|---|
| **Ecopath** | Biomass, P/B, Q/B, EE, GE and other mortality match to 1e-5. |
| **Ecosim** | Biomass trajectories under RK4 and Adams–Bashforth, with baseline, doubled and zero fishing, follow Rpath's within the tests' bound of 1 %. Rpath's suite weights for prey switching match to 1e-12. |
| **Catch** | Under the Rpath rule, catch uses Rpath 1.2.0's log-mean form: RK4 within 2.6e-5, Adams–Bashforth within 0.6 %. |
| **Mixed trophic impacts** | Rpath 1.2.0's MTI, fleets included, match to 1e-7. |

Where PyPath goes beyond Rpath (EwE database import, stanza details, nutrient limitation, Ecospace), it follows EwE 6.

## Speed

Since pypath-ewe 1.26.2, with numba installed, Ecosim's months run in a compiled loop. Measured with pypath-ewe 1.26.3 (one thread, RK4), one simulated year takes PyPath about as long as EwE-F built with `-O2` and less than EwE 6.7.144. The two comparisons ran on different machines: PyPath was timed beside EwE-F on one and beside EwE 6 on the other. Without numba, PyPath is several times slower. [Performance Benchmarks](performance-benchmarks.md) has the tables.
