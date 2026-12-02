# SESPy network metrics for PyPath: design

Date: 2026-12-02. Status: SUPERSEDED (2026-12-02). The analyses move into SESPy (numeric weights, loop strengths, press intervention; see SESPy docs/superpowers/specs/2026-12-02-numeric-weights-loops-press-design.md); a new PyPath link-and-page design follows once SESPy 1.22.0 exists.

## Intent

Give PyPath's food webs the network analyses that SESPy (the Marine-SABRES library for
social-ecological system models, package `sespy`, MIT) applies to causal loop diagrams:
feedback loops and their polarity, centrality and leverage, influence against dependence,
cascade vulnerability, intervention impact, Laplacian structure. PyPath already has mixed
trophic impacts (MTI), Libralato keystoneness, Finn cycling, transfer efficiency and Odum's
maturity indices, but nothing of this kind.

The user's decisions:
- pypath-ewe holds the link: a module that turns a balanced model into SESPy's network form and
  calls SESPy's own functions. SESPy is **not** a dependency of pypath-ewe.
- pypath-shiny shows the results on a **separate page**.
- Link strengths are binned into SESPy's three classes by **tertiles** of each model's link
  magnitudes (option A).

## Goals

1. `pypath.analysis.sespy_network` (new module; the builder may choose another location
   under `pypath.analysis` if it fits better) with:
   - `to_isa(rpath, network="direct" | "mti", ...)`: a SESPy `IsaData` from a balanced model.
   - Thin wrappers that build the network and call the SESPy function, returning plain
     pandas objects keyed by group name: loops (with polarity), centrality, leverage,
     influence/dependence, cascade vulnerability, causal paths between two groups,
     intervention impact of removing groups, Laplacian stability.
   - `loop_dominance_from_ecosim(rpath, ecosim_output, ...)`: SESPy's loop dominance on a
     run's biomass trajectory (the function needs a trajectory; an Ecosim run supplies one).
     Fleets have no biomass trajectory, so this function uses the direct network **without the
     fleets** (loops through a fleet are not assessed; say so in the result). SESPy computes each
     loop's gain from the strength classes (weak 1, medium 2, strong 3, with sign), not from the
     real weights, so dominance rests on the tertile bins; the docstring and page help say so.
     (My calls, after the builder check.)
2. A pypath-shiny page, "Network analysis (SESPy)", built on the wrappers.
3. Tests and documentation as below.

## Non-goals

- No reimplementation of SESPy's algorithms in PyPath: call them.
- No SESPy analyses tied to its DAPSI(W)R(M) element types, stakeholders or ratings
  (governance actor influence and concentration, leverage realms, social-ecological fit,
  governance gap, consensus and Bayesian ratings, hypermodules if they depend on element
  types).
- No change to existing PyPath metrics or to pypath-ewe's dependencies.

## Anti-goals (failure even if it runs)

- `import pypath` or any existing function failing, slowing or changing when SESPy is absent.
- Loop, path or cascade analyses run on the MTI matrix (indirect effects counted twice).
- Presenting SESPy's Laplacian stability as the food web's local (Jacobian) stability.
- Calling SESPy private names (leading underscore) from PyPath.

## Constraints

- SESPy 1.21.0 is not on PyPI or the razinka conda channel; it is installed on laguna only.
  pypath-ewe declares no dependency (no extra, since pip could not resolve it). pypath-shiny's
  conda recipe cannot require it either.
- Import SESPy only inside the module's functions (the `core/_lazy.py` pattern, or a local
  import); without it, raise `ImportError` naming the package and how to install it. State a
  minimum version (1.21.0) and check it.
- Installing `sespy` pulls shiny, anthropic, reportlab and more; importing `sespy.network` and
  `sespy.dynamics` loads none of them (checked).
- SESPy's network functions take `IsaData` (elements + connections with polarity "+"/"-" and
  strength weak/medium/strong); `sespy.dynamics` functions take a numeric matrix.
- Python >= 3.11, ruff format and lint as CI runs them, the repo's test-path conventions.

## The two networks

**Direct network** (`network="direct"`, the default for loops, paths, centrality, leverage,
cascade, intervention): the direct impact matrix that `mixed_trophic_impacts`
(`core/analysis.py:65`) builds before its inversion, `direct[i, j] = DC[i, j] - FC[j, i]`
(prey positive on predator, predator negative on prey; fleets included through landings and
their catch). Refactor `mixed_trophic_impacts` to expose that matrix through a small helper
it then uses itself, keeping its output bit-identical (existing tests guard it). One
connection per non-zero entry; a pair with entries both ways gives two connections.
Detritus: the direct matrix has no detritus-as-predator column; keep whatever it holds.
Self-links (cannibalism, the diagonal) are left out of every network: SESPy would report them as
one-node loops and fill the loop table with them. The page lists cannibalistic groups in one line
instead. (My call, after the builder check.)

**MTI network** (`network="mti"`): the total impact matrix, for influence/dependence and the
Laplacian only. The wrappers for loop-type analyses refuse `network="mti"` with a
`ValueError` saying why.

Nodes are the model's groups and fleets in model order, ids = group names (unique in PyPath).
Element type: whatever valid SESPy type is neutral for these analyses (builder to check what
`Element.type` accepts and whether any chosen function reads it); record the choice in the
module docstring.

## Strength binning (tertiles, the user's choice)

Over the non-zero |entries| of the chosen matrix: lower third weak, middle medium, top third
strong (`numpy.quantile` at 1/3 and 2/3; a value on a cut goes to the higher class). Polarity
from the sign. `confidence` left at SESPy's default. Return the two cut values with the
results, so the page and users can see them. Ties and fewer than three links: put everything
in "medium" and say so in the result.

## Numeric-matrix functions

`laplacian_stability` (and any other `sespy.dynamics` function taking a matrix) gets the real
signed weights, not the bins: pass the direct or MTI matrix in SESPy's orientation
(row = source, column = target; PyPath's `[impacting, impacted]` already is).

## Loop limits and run time

SESPy caps loop search (`max_length` 6, its enumeration cap) and `cascade_vulnerability` recounts
loops after each removal. A 30-60 group food web is dense, so the caps will often bind. The
wrappers pass the limits through as arguments with SESPy's defaults and report whether the
result was truncated (SESPy's own truncation flags where they exist). The page exposes the two
limits, shows a "truncated" notice when they bind, and runs loop, cascade and path analyses
without blocking the session, like the app's other slow analyses. The builder measures the
default limits on the largest shipped example model and records the timing in the plan.
(My calls, after the builder check.)

## Page (pypath-shiny)

A new navigation entry, "Network analysis (SESPy)", near the Analysis page. It uses the
currently balanced model (as the Analysis page does) and, for loop dominance, the latest
Ecosim run if there is one.

- When SESPy is missing: one notice with the install hint, no errors.
- Network choice (direct or MTI) where both make sense; the tertile cuts shown.
- Tables: loops (members, length, polarity), centrality and leverage per group, influence vs
  dependence (with a scatter in the theme-aware chart style the app already uses), cascade
  vulnerability, intervention impact for groups the user picks, causal paths between two
  picked groups, Laplacian summary.
- Help text: what each metric means for a food web and its limits (Laplacian is not local
  stability; tertile bins are relative to the model).
- Any citation in help text or docstrings goes through scientific validation first.

## Tests

pypath-ewe (skipped with `pytest.importorskip("sespy")` where SESPy is needed):
- a hand-built 3-4 group web whose loops, signs and tertile classes are known by hand;
- wrapper output equal to calling the SESPy function on `to_isa(...)` directly;
- `mixed_trophic_impacts` unchanged after the refactor (existing tests plus one comparison);
- loop-type wrappers refuse `network="mti"`;
- with SESPy hidden (monkeypatched import), `import pypath` works and the module raises the
  install hint.

pypath-shiny: the page renders with and without SESPy (the missing case shows the notice).

CI has no SESPy, so its tests skip there; run them on laguna before a PR.

## What is left to the builder

- Exact module and function names, return shapes (DataFrames vs dicts of DataFrames).
- Which SESPy element type to use (see above).
- Page layout details within the app's existing style.
- Whether hypermodules belongs in or out (in only if it ignores element types).
