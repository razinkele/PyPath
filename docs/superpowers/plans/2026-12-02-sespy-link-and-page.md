# SESPy Link and Network Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** PyPath calls SESPy 1.23.0's `press_intervention` and `loop_strengths` on a balanced Ecopath model, and the app shows them on a new "Network analysis (SESPy)" page.

**Architecture:** `core.analysis` gains `direct_impact_matrix`, which `mixed_trophic_impacts` reuses. A new `pypath.analysis.sespy_link` builds an in-memory SESPy `IsaData` from that matrix and wraps the two SESPy functions, importing SESPy lazily. A new pypath-shiny page renders them.

**Tech Stack:** Python >= 3.11, numpy, pandas, SESPy 1.23.0 (optional, from GitHub tag), Shiny for Python, plotly.

**Spec:** `docs/superpowers/specs/2026-12-02-sespy-link-and-page-design.md` (approved 2026-12-02).

## Global Constraints

- Branch `feat/sespy-network-metrics` in `~/PyPath` (holds the specs already).
- SESPy is NOT a dependency of pypath-ewe or pypath-shiny (no `pyproject.toml` dependency or extra).
- SESPy >= 1.23.0 detected by the presence of `sespy.network.loop_strengths` and `sespy.dynamics.press_intervention`; install hint, verbatim: `pip install "sespy @ git+https://github.com/razinkele/SESPy@v1.23.0"`.
- In memory only: no SESPy files written, no strength classes, no food-web marks.
- The press shows an impact index (SESPy's `scaled_effect`) and a sign, never a predicted % change.
- `mixed_trophic_impacts` output stays bit-identical.
- Scratch env only: `micromamba create -p ~/spikes/pypath-sespy-env python=3.13 -c conda-forge -y`; then `~/spikes/pypath-sespy-env/bin/pip install -e "$HOME/PyPath/packages/pypath[dev]" -e "$HOME/PyPath/packages/pypath-shiny[dev]" "sespy @ git+https://github.com/razinkele/SESPy@v1.23.0"`. Run with `PYTHONNOUSERSITE=1` and `pytest -p no:playwright`. Never install into `/opt/micromamba/envs/shiny`; never touch ports 3838/8140.
- CI format gate: `ruff check packages/` and `ruff format --check packages/` (ruff 0.15.x) before each commit.
- Test data paths via `Path(__file__).parent / ...`; app imports `from pypath_shiny.pages import ...`; tests importing `pypath_shiny` live in `packages/pypath-shiny/tests/`.
- No push, PR, merge or release without the user's word.

## Review Focus

- A model with no fleets (only groups): the press panel and `to_isa` still work; fleets list empty. Test: Task 2 `test_to_isa_without_fleets`.
- A model with a group and a fleet of the same name: clear `ValueError` naming it. Test: Task 2 `test_duplicate_names_refused`.
- An unbalanced model loaded in the app: the page shows the same "balance first" message as the Analysis page, not an error. Test: Task 3 `test_page_unbalanced_message`.
- A user enters a change of 0 % for every chosen source: no crash; every sign "0". Test: Task 2 `test_zero_change_all_signs_zero`.
- SESPy installed but older (1.21 / 1.22, no `loop_strengths`): the install notice, not an AttributeError. Test: Task 2 `test_old_sespy_gives_install_hint`.

---

### Task 1: `direct_impact_matrix`

**Files:**
- Modify: `packages/pypath/src/pypath/core/analysis.py` (`mixed_trophic_impacts`, lines ~65-131)
- Test: `packages/pypath/tests/test_direct_impact_matrix.py`

**Interfaces:**
- Produces: `direct_impact_matrix(rpath: Rpath) -> np.ndarray`, shape (n, n) over every group and fleet in model order, `[impacting, impacted]`, equal to the `direct = dcc - fc.T` inside today's `mixed_trophic_impacts`. Exported from `pypath.core.analysis`.

- [ ] **Step 1: Write the failing tests:**
  - `test_mti_unchanged_bitwise`: for Rpath REco (load as `tests/continuous_support.reco_plain()` does) and every shipped example (`pypath.examples.list_example_models()`), compute `mixed_trophic_impacts` before the refactor with a frozen copy of today's function body inside the test module (`_mti_reference`), and assert `np.array_equal` with the refactored result.
  - `test_direct_matrix_reproduces_mti`: `pinv(I - D, rcond=sqrt(eps)) - I` with each detritus group's own entry set to 0 equals `mixed_trophic_impacts` exactly.
- [ ] **Step 2: Run** `PYTHONNOUSERSITE=1 ~/spikes/pypath-sespy-env/bin/pytest packages/pypath/tests/test_direct_impact_matrix.py -q -p no:playwright`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** by moving the body up to `direct = dcc - fc.T` into `direct_impact_matrix`, with a docstring copied from MTI's for the direct-impact definition. `mixed_trophic_impacts` calls it and keeps its inversion and the detritus zeroing.
- [ ] **Step 4: Run** the new test plus `packages/pypath/tests/ -q -m "not integration and not slow" -p no:playwright -k "mti or mixed or keystone or analysis"`. Expected: all pass.
- [ ] **Step 5: Commit** `refactor(analysis): direct_impact_matrix, reused by mixed_trophic_impacts`.

### Task 2: `pypath.analysis.sespy_link` and CI

**Files:**
- Create: `packages/pypath/src/pypath/analysis/sespy_link.py`
- Modify: `packages/pypath/src/pypath/analysis/__init__.py` (no eager import of the new module: `import pypath` must not import sespy)
- Modify: `.github/workflows/ci.yml` (`build` job: after "Upgrade pip and install dev deps", a step `pip install "sespy @ git+https://github.com/razinkele/SESPy@v1.23.0"`)
- Test: `packages/pypath/tests/test_sespy_link.py`

**Interfaces:**
- Consumes: `direct_impact_matrix` (Task 1).
- Produces:
  - `SESPY_INSTALL = 'pip install "sespy @ git+https://github.com/razinkele/SESPy@v1.23.0"'`
  - `sespy_available() -> bool`: True when both functions exist.
  - `to_isa(rpath) -> "sespy.data_structure.IsaData"`
  - `press_intervention(rpath, sources: dict[str, float]) -> pd.DataFrame`: index = group/fleet names in model order. Columns `direct, indirect, total, impact_index, sign, is_source, is_fleet, is_detritus`. Each detritus group's own entry in `direct/indirect/total` is 0 (the MTI rule).
  - `loop_strengths(rpath, max_length: int = 3) -> dict` with keys `loops` (DataFrame: `members` (str, " → " joined), `length`, `gain_forward`, `gain_reverse`, `net`), `self_loops` (DataFrame: `group`, `gain`), `diagnostics` (SESPy's dict) and `n_loops` (int).
  - All raise `ImportError(f"... {SESPY_INSTALL}")` when `sespy_available()` is False.

- [ ] **Step 1: Write the failing tests.** The module uses `pytest.importorskip("sespy")`, except the two marked tests.
  - `test_to_isa_reco`: element ids equal the names in order. Connections = count of non-zero entries of `direct_impact_matrix`, the diagonal included. Every `weight == abs(D[i, j])`, and polarity matches the sign.
  - `test_press_equals_mti_every_source`: for every name `s` in REco, `press_intervention(model, {s: 1.0})["total"]` equals the MTI row of `s` to 1e-12.
  - `test_fraction_convention`: `{"Trawlers": 0.1}` gives `impact_index == 0.1 * total` (non-detritus rows).
  - `test_combined_sources_marked`: `{"Trawlers": 0.1, "Midwater": -0.1}` marks both `is_source`.
  - `test_zero_change_all_signs_zero` (Review Focus).
  - `test_loops_match_sespy`: the wrapper's `loops` equal SESPy's `network.loop_strengths(to_isa(model), max_length=3)` rows, and `n_loops` equals their count.
  - `test_to_isa_without_fleets` and `test_duplicate_names_refused` (Review Focus): build small `Rpath`-like inputs by editing REco params (drop the fleet columns; rename a group to a fleet's name) and run `rpath()`.
  - `test_no_sespy_install_hint` (no importorskip): monkeypatch `sespy_available` to False. Every public function raises ImportError containing `SESPY_INSTALL`. In a subprocess (`sys.executable -c`), with `sys.modules["sespy"] = None`, `import pypath; import pypath.analysis.sespy_link` succeeds.
  - `test_old_sespy_gives_install_hint` (Review Focus, no importorskip): monkeypatch a fake `sespy.network` without `loop_strengths`; `sespy_available()` is False.
- [ ] **Step 2: Run** `PYTHONNOUSERSITE=1 ~/spikes/pypath-sespy-env/bin/pytest packages/pypath/tests/test_sespy_link.py -q -p no:playwright`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement.**
  - Detect with `importlib.util.find_spec` plus `hasattr` inside a function, never at module import.
  - Detritus = `rpath.type == 2`, fleets = `type == 3`, names `[str(g) for g in rpath.Group][:n]`.
  - Duplicate names raise `ValueError("group names must be unique for the SESPy network: ...")`.
  - Element type `"Drivers"`; there are no strength classes.
  - Zero detritus self-entries after the SESPy call.
- [ ] **Step 4: Run** the new tests and the fast core suite (`pytest packages/pypath/tests/ -q -m "not integration and not slow" -p no:playwright`), then `ruff check packages/` and `ruff format --check packages/`. Expected: pass, clean.
- [ ] **Step 5: Commit** `feat(analysis): sespy_link — press intervention and loop strengths via SESPy 1.23.0` (the CI change included).

### Task 3: "Network analysis (SESPy)" page

**Files:**
- Create: `packages/pypath-shiny/src/pypath_shiny/pages/network_sespy.py`
- Modify: `packages/pypath-shiny/src/pypath_shiny/pages/__init__.py` (if it lists pages), `packages/pypath-shiny/src/pypath_shiny/app.py` (a `ui.nav_panel` right after the Analysis one, with `_icon_label("bi-diagram-3", "Network (SESPy)")` and `value="Network (SESPy)"`; a server entry next to `("Analysis", ...)` with the same `(input, output, session, model_data)` arguments it needs)
- Test: `packages/pypath-shiny/tests/test_network_sespy_page.py`

**Interfaces:**
- Consumes: `pypath.analysis.sespy_link.{sespy_available, SESPY_INSTALL, press_intervention, loop_strengths}`; `pypath_shiny.pages.utils.is_balanced_model`; `pypath_shiny.services.page_theme.page_themed` for the chart.
- Produces: `network_sespy_ui()`, `network_sespy_server(input, output, session, model_data)`.

- [ ] **Step 1: Write the failing tests.** Follow `test_analysis_page.py`'s style.
  - `test_ui_renders`.
  - `test_server_signature` (exact parameters).
  - `test_page_without_sespy_shows_install_line`: monkeypatch `sespy_available` to False; the rendered notice contains `SESPY_INSTALL`.
  - `test_page_unbalanced_message` (Review Focus): unbalanced params give the Analysis page's "not balanced yet" text.
  - `test_press_table_and_chart`: REco, source Trawlers +10 %. The table has the spec's columns in order, sorted by |impact index|, and the chart is a plotly figure with the theme applied. Skip without sespy.
  - `test_loops_panel_top_50`: Lithuanian_Coast at length 4 shows 50 rows and the total count. Skip without sespy.
- [ ] **Step 2: Run** `PYTHONNOUSERSITE=1 ~/spikes/pypath-sespy-env/bin/pytest packages/pypath-shiny/tests/test_network_sespy_page.py -q -p no:playwright`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - **Press panel:** a multi-select of groups and fleets, a numeric % per chosen source (default 10), and the table plus bar chart. Help text, verbatim: "A linear, long-run screening of direct and indirect effects through the food web. In tests against Ecosim it agreed in sign for 55–100 % of groups; its numbers are an index, not a forecast of % change. Run Ecosim before any decision." With several sources, add: "Direct, indirect and total are sums of unit presses; the impact index reflects the changes you chose."
  - **Loops panel:** a length selector of 2, 3 or 4 (default 3), the total count, a top-50 table and self-loops. The diagnostic sentence, verbatim when `longer_loops_bounded` is False: "Loops longer than N groups may carry as much strength as these; the list is complete only up to N."
  - **Errors:** wrap SESPy's `ValueError` in a `ui.notification_show` or notice, never a traceback.
  - **No citations** in this page's text. Any added later go through scientific validation first.
- [ ] **Step 4: Run** the page tests and `pytest packages/pypath-shiny/tests/ -q -p no:playwright --ignore=packages/pypath-shiny/tests/ui`, then ruff check and format. Expected: pass, clean (app tests aren't in CI; say so in the PR).
- [ ] **Step 5: Commit** `feat(shiny): Network analysis (SESPy) page — press intervention and loop strengths`.
