# SESPy link and network page for PyPath: design

Date: 2026-12-02. Status: draft for the user's approval. Replaces
`2026-12-02-sespy-network-metrics-design.md` (superseded).

## Intent

Let PyPath users run SESPy 1.22.0's two weighted analyses on a balanced Ecopath model, with fishery
management as the main use:

- **Loop strengths**: the feedback loops of up to 3-4 groups, ranked by their real strength, with a
  plain warning that longer loops can carry as much strength.
- **Press intervention**: "raise or cut this fleet's effort (or a group's biomass) by x %; what is the
  net long-run effect on every group?", as a linear screening, not a forecast.

## The user's decisions (this conversation)

- pypath-ewe holds the link; SESPy is not a dependency of pypath-ewe.
- pypath-shiny shows the results on a separate page.
- Numeric weights live in SESPy (done: SESPy 1.22.0 on branch `feat/numeric-weights-loops-press`).
- Strength classes, where SESPy needs them, by tertiles of each model's link weights.

## Evidence that shapes it

- The press on PyPath's direct impact matrix equals PyPath's mixed trophic impacts (pinned by a SESPy
  test on Rpath REco). In PyPath alone the press is therefore the MTI row of a fleet or group, scaled
  by the requested change; what the page adds is the fishery framing, combined fleets, direct vs
  indirect, and the loop view.
- Against Ecosim (effort +10 % for 20 years), the press got 55-100 % of signs right and a rank
  correlation of 0.52-0.93 (Rpath's Midwater fleet the weakest). The page says it is a screening.
- Loop strength does not shrink with length on any shipped model: the list is complete only up to the
  chosen length, and the page says so from SESPy's own diagnostic.

## Goals

1. **pypath-ewe: `pypath.analysis.sespy_link`** (new module).
   - `direct_impact_matrix(rpath) -> np.ndarray`: the direct impacts `DC - FC.T` that
     `core.analysis.mixed_trophic_impacts` builds before inverting. Refactor `mixed_trophic_impacts`
     to call it, so the two can never drift; its output stays bit-identical (existing tests guard it).
   - `to_isa(rpath)`: a SESPy `IsaData`. Elements = groups and fleets in model order, id = name, type
     "Drivers". One connection per non-zero entry of the direct matrix, diagonal included, polarity
     from the sign, `weight = abs`, `strength` = tertile class of the non-zero |weights|. Schema 10.
   - `loop_strengths(rpath, max_length=3)` and `press_intervention(rpath, changes: dict[str, float])`:
     thin wrappers over SESPy's functions returning pandas DataFrames keyed by group name, plus
     SESPy's diagnostics. The press marks fleets and detritus groups in its table.
   - SESPy is imported only inside these functions. Without it, or below 1.22.0: `ImportError`
     with the install line `pip install "sespy @ git+https://github.com/razinkele/SESPy@v1.22.0"`.
2. **pypath-shiny: a "Network analysis (SESPy)" page** next to the Analysis page.
   - Uses the balanced model the Analysis page uses.
   - Without SESPy: one notice with the install line, nothing else.
   - **Press panel**: choose one or more fleets or groups, each with a change in % (default +10);
     a table of every group: direct, indirect and total effect, expected change, sign; sorted by
     size of the expected change; a bar chart in the app's theme-aware chart style. Help text: linear,
     long-run screening; agrees with Ecosim in sign for most groups but not all; run Ecosim before a
     decision.
   - **Loops panel**: length 2-4 (default 3); table of loops (members, strength each way, net); the
     self-loops (cannibalism) listed separately; SESPy's "longer loops may matter" diagnostic shown
     as a sentence.
3. **Tests**: pypath-ewe tests with `pytest.importorskip("sespy")` (to_isa on REco: connection count
   = non-zero entries, tertile classes; press on a fleet equals the MTI row × change; loops wrapper
   matches SESPy's direct output); `mixed_trophic_impacts` unchanged after the refactor (runs in CI);
   `import pypath` works without SESPy (runs in CI). A pypath-shiny test that the page renders the
   notice without SESPy and the panels with it.

## Non-goals

- No leverage or centrality (they repeated existing metrics in the checks).
- No SESPy app or SES modelling in PyPath; no Ecospace.

## Constraints

- SESPy 1.22.0 must be published (tagged on GitHub) before the PyPath PR merges; the link pins
  `>= 1.22.0`. CI has no SESPy: its tests skip there; run them in a scratch env before the PR.
- Ruff format/lint as CI runs them; app imports `from pypath_shiny.pages import ...`.
- No change to existing PyPath results.

## Left to the builder

- Page layout within the app's style; chart details; DataFrame column names.
