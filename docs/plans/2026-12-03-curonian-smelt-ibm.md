# Curonian smelt as an IBM (plan, 2026-12-03)

**Goal.** A new model: the Curonian_Cohorts_Smelt case (EwE-F testcase, 71 groups, 6 stanza sets)
with its non-stanza winter-visitor group **Smelt** run by an individual-based model instead of
Ecosim's biomass equation. The shipped cases and the EPath folders are left unchanged.

**User decisions (2026-12-03).** Source: Curonian_Cohorts_Smelt, where smelt is a winter visitor
(not a stanza set; no Curonian model has smelt as one). Location: branch
`feat/curonian-smelt-ibm`, scripts under `scripts/`, no push until asked.

## Facts that shape the design

1. **IBM advances on every derivative call.** `apply_ibm_to_derivative` calls `compute_step(dt=1/12)`
   in each `deriv_vector`; RK4 makes 4 calls a month (the cached first stage is turned off for IBMs,
   `ecosim.py:2944`), so the population ages 4 months a month. **Run with `method="AB"`** (one call
   a month); continuous methods refuse IBMs. Add a guard/warning if RK4 + IBM, or note it.
2. **The override replaces the whole derivative** of the IBM group (`_ibm_mask` skips it in the
   kernel): Ecopath immigration (1.267 t/km²/yr), emigration rate 2.4 /yr, fishing, and the
   EwE-F rate forcing are all bypassed for Smelt.
3. **PyPath does not read `<Case>_RateForcing.csv`** (code 9 immigration Dec–Apr ×2.4, code 1
   predator access Dec–Apr ×2.909). So the PyPath *stanza/biomass baseline* has no seasonality
   either; to compare like with like the seasonality must be supplied in PyPath for both runs.
4. **Units.** `SmeltIBM` speaks of tonnes = Σ n·w/1e6; with t/km² inputs it is consistently
   "per km²". `consumption_by_prey` is subtracted from prey derivatives as `consumed/dt`.
5. **SmeltIBM is a closed life cycle** (spawning, recruits, ageing, M≈0.5 baked into init) with
   Baltic defaults. The visitor is spawners that arrive, barely grow (P/B 0.3, Q/B 1.5), are eaten,
   and leave; spawning happens in the Nemunas/rivers in spring and the larvae leave the system.
6. Model data are E. Ivanauskas's unpublished cohort model (held): nothing derived from it goes
   under `packages/`; the builder reads from `~/EPath/...` at run time and writes outputs to an
   untracked folder.

## Design

**`VisitorSmeltIBM(SmeltIBM)`**, new class in `packages/pypath/src/pypath/ibm/visitor.py`
(generic code, no Curonian data):

- `immigration_rate(month)` → t/km²/yr arriving as new super-individuals (adult size distribution
  from VBGF ages 2–4); Dec–Apr ×2.4 of the Ecopath inflow, else 0 (callable, so it is the scenario's
  choice, not hard-coded).
- `emigration_rate` 2.4 /yr applied as a per-step removal fraction `1-exp(-e·dt)`.
- reproduction off by default (`spawn_in_system=False`): spawning emigrants leave; no recruits.
- predator access: the IBM cannot change predators' search; seasonal access is done in Ecosim
  forcing (below), which also feeds `predation_pressure` through QQ.
- needs the current month: take it from `forcing` (add `"month"` to the forcing dict passed to the
  IBM hook in `ecosim_deriv.py` if it is not there — check first).

**Seasonal predator access in PyPath** for both runs: the code-1 multiplier on the 11 predator→Smelt
links as a monthly search-rate (`ForcedSearch`) forcing on the predators *restricted to smelt* —
check whether PyPath has per-link forcing (mediation / `PreyPreyWeight`); if only per-predator search
forcing exists, document the approximation and use v=100 on those links as the case does.

**Seasonal immigration for the biomass baseline:** monthly forced immigration (`ForcedMigrate` or
equivalent) on Smelt ×2.4 Dec–Apr. If PyPath has no monthly immigration forcing, the baseline is
the non-seasonal one and the comparison says so.

## Steps

1. Read & confirm: `read_ewef` + `read_ewef_ecosim` load Curonian_Cohorts_Smelt (71 groups,
   immigration/emigration columns, vul 100). Run 17 years AB, record Smelt and predators'
   trajectories (= biomass baseline). Check month in forcing; per-link forcing availability.
2. Tests first (`tests/test_ibm_visitor.py`): no immigration + emigration → exponential decline at
   2.4/yr; immigration only in the months given; equilibrium B ≈ inflow/(e+M) with consumption
   scaled to Q/B 1.5; no recruits when spawning is off; one call/month under AB.
3. Implement `VisitorSmeltIBM`; params from the case (P/B 0.3, Q/B 1.5, diet zoo 0.8/0.2) fed into
   `SmeltParams` (bioenergetics scaled so annual Q/B ≈ 1.5 — calibration step, report it).
4. `scripts/curonian_smelt_ibm.py`: build both models from the EPath case, run baseline (biomass
   Smelt) and IBM (VisitorSmeltIBM) with the same seasonal forcing, method AB, 17 years; write CSV +
   a figure: Smelt B by month, predators (pikeperch classes, adult perch, cormorant), zooplankton;
   `check_ibm_mass_balance` each month.
5. Acceptance: runs to the end, mass balance within tolerance, mean Smelt B within ±25 % of the
   biomass run (0.4 t/km² annual mean), winter-only presence; report differences, no silent tuning.
6. ruff format/check, IBM + Ecosim fast tests; commit on the branch. No push / PR unless asked.

## Open questions for the user (only if they bite)

- Fishing on Smelt: none in the case (no fleet catches it) — kept none.
- If per-link access forcing is missing in PyPath: approximate, or add it (a core feature → separate PR).

## Probe results (stub IBM, 6-group fixture, 24 months; `2026-12-03-curonian-smelt-ibm-probe.py`)

| method | IBM calls | per month | month in env_forcing | with Immigration=1, Emig=2.4 |
|---|---|---|---|---|
| AB  | 51  | ~2  | None | Ecosim B collapses to 0.0 while the stub holds 1.80 |
| RK4 | 384 | ~16 | None | Ecosim 0.13 vs stub 0.063 |

- The IBM is advanced once **per derivative call**, not per month: ×2 under AB, ×16 under RK4
  (each call steps the individuals by dt = 1/12). Facts 1 above (AB = 1 call) was wrong.
- Ecosim passes **no month and no temperature**: SmeltIBM runs every step as June at 10 °C.
- Ecosim's Immigration / Emig are added on top of the IBM override, and the IBM's population never
  sees them, so the two biomasses diverge (AB: to zero).

**Consequence:** the current coupling cannot carry a visitor (or any IBM run) correctly. A core fix
is a prerequisite: step the IBM once per month at the month start, hold its rates (biomass change,
prey consumption) through the integrator's sub-steps, pass month (and temperature, if forced) in
env_forcing, and route the group's Immigration/Emig into the IBM instead of on top of it.
