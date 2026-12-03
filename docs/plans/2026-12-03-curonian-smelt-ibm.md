# Curonian smelt as an IBM (plan, 2026-12-03)

**Goal.** A new model: Curonian_Cohorts_Smelt (EwE-F testcase, 71 groups, 6 stanza sets) with its
non-stanza winter-visitor group **Smelt** run by an individual-based model instead of Ecosim's
biomass equation. Shipped cases and EPath folders stay unchanged.

**User decisions (2026-12-03).** Source: Curonian_Cohorts_Smelt (no Curonian model has smelt as a
stanza set; the only stanza smelt is Baltic_OSMOSE_Stanzas). Location: branch
`feat/curonian-smelt-ibm`, scripts under `scripts/`, no push until asked.

## What the probes found (stub IBM in the 6-group IBM test fixture, 24 months)

Scripts: `2026-12-03-curonian-smelt-ibm-probe.py` and `2026-12-03-curonian-smelt-ibm-probe2.py`.

1. **The IBM is stepped on every derivative call**, each by dt = 1/12:
   AB ≈ 2 per month (`ecosim.py` lines 3667 and 3679, plus 4 set-up calls at 3637/3644),
   RK4 = 16 per month (line 3585). Under the default RK4 the population ages 16 months a month.
2. **Ecosim's biomass does not follow the IBM's.** The override `deriv = (B_ibm − B)/dt` is a
   relaxation at rate 1/dt. With no migration: AB 1.783 vs stub 1.797, RK4 0.075 vs 0.063.
   With Emig 2.4 alone, Ecosim's smelt goes to **0** while the stub holds 1.80 (immigration alone:
   1.877 vs 1.797). The IBM's biomass has to be *written into the state*, not relaxed towards.
3. **Prey are never charged for IBM consumption.** Zoo is identical whether the stub eats 0 or
   0.05 t per call (both 315.9 after 24 months), and higher than with no IBM (251.6): the kernel
   overwrites the prey derivative and the masked group's own Ecosim predation is dropped too.
4. **No month, no temperature reach the IBM.** `env_forcing` carries only the Forced* arrays,
   Ftime and PP_forcing; SmeltIBM falls back to month 6 and 10 °C on every step.
5. Ecosim's Immigration / Emig for the group are added on top of the override and never reach
   the IBM's individuals.
6. PyPath does not read EwE-F `RateForcing_fname` (code 9 seasonal immigration, code 1 seasonal
   predator access), and `ForcedSearch` is per predator, not per link: the case's seasonality is
   not reproducible in PyPath even for the plain biomass baseline.

The existing IBM Ecosim tests only check that a run completes without NaN, which is why none of
this showed.

## Proposed work (needs the user's go: it changes a released hook)

**PR 1 — IBM coupling fix (core).**
- Step the IBM once per month, at the month start, outside the integrator.
- Write its biomass into the state after the month's integration (as stanza / forced biomass are
  written), and hold its consumption as a constant prey loss through the sub-steps.
- Charge prey with the IBM's consumption; predators keep eating the group through QQ.
- Pass `month` (and temperature when forced) in env_forcing.
- Route the group's Immigration / Emig to the IBM (as arriving / leaving super-individuals),
  not on top of it.
- Stub tests: one step a month under AB and RK4; Ecosim B equals IBM B; prey charged exactly once;
  migration reaches the IBM; month passed.

**PR 2 — Curonian visitor smelt.**
- `VisitorSmeltIBM` (generic code in `pypath.ibm`): arrivals from an immigration-rate callable,
  emigration 2.4 /yr, no in-system spawning, temperature from a monthly series.
- Seasonality: monthly forced immigration and predator access on the smelt links; per-link
  forcing is missing (finding 6), so either add it or approximate with per-predator ForcedSearch
  and say so.
- `scripts/curonian_smelt_ibm.py <case-folder>`: reads the EPath case at run time (it is
  E. Ivanauskas's held model: nothing derived from it under `packages/`), runs the biomass and IBM
  versions for 17 years, writes CSV and figures, runs `check_ibm_mass_balance`.
- Acceptance: the seasonal cycle (arrival December to April, constant 2.4 /yr emigration, so about
  a quarter of the April biomass remains in November) and the annual mean (~0.4 t/km²) against the
  biomass run or EwE-F's own run of the case; differences reported, no silent tuning.

**Separately for the user:** RK4 is the default and steps IBMs 16× a month today. The app's IBM
page (`pages/ibm.py`) has the same problem.
