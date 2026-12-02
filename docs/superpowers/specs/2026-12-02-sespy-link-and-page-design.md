# SESPy link and network page for PyPath: design

Date: 2026-12-02. Status: draft for the user's approval (revised after the advisor's review).
Replaces `2026-12-02-sespy-network-metrics-design.md` (superseded).

## Intent

Let PyPath users run SESPy's two weighted analyses on a balanced Ecopath model, with fishery
management as the main use:

- **Press intervention**: "raise or cut this fleet's effort (or a group) a little: which groups go
  up, which go down, and how strongly, directly and through the food web?", as a linear screening,
  not a forecast.
- **Loop strengths**: the feedback loops of up to 3-4 groups, ranked by their real strength, with
  a plain warning that longer loops can carry as much strength.

## The user's decisions (this conversation)

- pypath-ewe holds the link; SESPy is not a dependency of pypath-ewe.
- pypath-shiny shows the results on a separate page.
- Numeric weights live in SESPy: released as SESPy 1.23.0 (tag `v1.23.0`, 2026-12-02).
- The SESPy network exists **in memory only**: PyPath writes no SESPy project files. So no
  strength classes (SESPy's two functions read only the numeric weights) and no use of SESPy
  1.22.0's food-web marks.

## Evidence that shapes it (PyPath prototypes, 2026-12-02)

- The press on PyPath's direct impact matrix equals PyPath's mixed trophic impacts (pinned by a
  SESPy test on Rpath REco, max difference 1.3e-15). In PyPath alone the press is the MTI row of a
  fleet or group; the page adds the fishery framing, combined sources, direct vs indirect, and loops.
- Against Ecosim (effort +10 % for 20 years, Rpath REco's 3 fleets and the 3 shipped examples):
  - sign agreement 0.55-1.00 of responding groups, rank correlation 0.52-0.93;
  - **magnitude does not hold**: Ecosim's change / (0.1 × total effect) has a median of 0.12-2.49
    per fleet, with a 10th-90th percentile range of about -0.5 to +5.
  So the page shows an **impact index and a sign, never a predicted % change**.
- Loop strength does not shrink with length on any shipped model; Lithuanian_Coast has 10,667
  loops of up to 4 groups.

## Goals

1. **pypath-ewe: `pypath.analysis.sespy_link`** (new module).
   - `direct_impact_matrix(rpath) -> np.ndarray`: the direct impacts `DC - FC.T` that
     `core.analysis.mixed_trophic_impacts` builds before inverting. Refactor `mixed_trophic_impacts`
     to call it; its output stays bit-identical (existing tests guard it).
   - `to_isa(rpath)`: an in-memory SESPy `IsaData`. Elements = groups and fleets in model order,
     id = name, type "Drivers". One connection per non-zero entry of the direct matrix, diagonal
     included, polarity from the sign, `weight = abs`. Strength left at SESPy's default.
     A name shared by two groups or a group and a fleet raises `ValueError` (ids must be unique).
     (My call, after the builder check.)
   - `press_intervention(rpath, sources: dict[str, float])`, where the values are **fractions**
     (0.1 = +10 %): calls SESPy and returns a DataFrame per group: direct, indirect, total effect,
     the impact index (= SESPy's `scaled_effect`), sign, and flags for fleet / detritus. Each
     detritus group's own entry is set to 0, as `mixed_trophic_impacts` does, so totals equal MTI
     for every source.
   - `loop_strengths(rpath, max_length=3)`: calls SESPy and returns the loops as a DataFrame, the
     self-loops (cannibalism) separately, and SESPy's diagnostics.
   - SESPy is imported only inside these functions. If it is missing or lacks
     `network.loop_strengths` / `dynamics.press_intervention` (that is, older than 1.23.0):
     `ImportError` with `pip install "sespy @ git+https://github.com/razinkele/SESPy@v1.23.0"`.
     SESPy's `ValueError`s pass through unchanged.
2. **pypath-shiny: a "Network analysis (SESPy)" page** next to the Analysis page.
   - Uses the balanced model the Analysis page uses.
   - Without SESPy 1.23.0: one notice with the install line, nothing else. SESPy errors show as a
     notice, not a traceback.
   - **Press panel**: choose one or more fleets or groups, each with a change in % (default +10;
     the page converts to fractions). A table of every group: direct, indirect and total effect,
     impact index, sign; sorted by |impact index|. With several sources, the table says that direct,
     indirect and total are unit-press sums while the impact index reflects the chosen changes
     (SESPy's definition; my call, after the builder check); a bar chart of the impact index in the app's
     theme-aware chart style. Help text: a linear, long-run screening of direct and indirect
     effects; it agreed with Ecosim's sign for 55-100 % of groups in tests, and its numbers are an
     index, not a forecast of % change; run Ecosim before a decision.
   - **Loops panel**: length 2-4 (default 3). The total loop count and the top 50 loops by strength
     (members, strength each way, net); self-loops listed separately; SESPy's "longer loops may
     matter" diagnostic shown as a sentence.
   - Any citation in help text or docstrings goes through scientific validation first.
3. **Tests**:
   - pypath-ewe: `to_isa` on REco (connection count = non-zero entries, diagonal kept); press
     totals equal `mixed_trophic_impacts` for **every** source (fleets, groups, detritus) to 1e-12;
     the fraction convention (`{"Trawlers": 0.1}` gives 0.1 × total); loops wrapper equals SESPy's
     direct output; `mixed_trophic_impacts` unchanged after the refactor; `import pypath` and every
     existing function work without SESPy; the install hint when SESPy is missing or too old.
   - pypath-shiny: the page shows the notice without SESPy and the panels with it.
   - **CI**: a new job (or step in the core job) installs SESPy from the `v1.23.0` tag and runs the
     link tests, so they do not just skip. The app test runs locally only, since app tests are not
     in CI; say so in the PR.

## Non-goals

- No SESPy project files or export; no strength classes; no food-web marks.
- No leverage or centrality (they repeated existing metrics in the checks).
- No trophic levels or keystone species from SESPy 1.22.0: PyPath computes its own.
- No % forecast from the press.

## Constraints

- SESPy >= 1.23.0, detected by its two functions. Installing it pulls anthropic, reportlab and
  python-docx among others; it has no UI packages.
- The live app's shared environment has SESPy 1.21.0, so after release the page shows only the
  install notice there until the user upgrades that environment (their action; check first what
  else in it imports sespy).
- Ruff format/lint as CI runs them; app imports `from pypath_shiny.pages import ...`.
- No change to existing PyPath results.

## Left to the builder

- Page layout within the app's style; chart details; DataFrame column names.
