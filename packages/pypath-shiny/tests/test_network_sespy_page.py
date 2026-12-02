"""Tests for pages/network_sespy.py: UI, server signature and its views."""

import inspect
import warnings

import plotly.graph_objects as go
import pytest

from pypath_shiny.pages import network_sespy
from pypath_shiny.pages.network_sespy import network_sespy_server, network_sespy_ui

PRESS_COLUMNS = [
    "direct",
    "indirect",
    "total",
    "impact_index",
    "sign",
    "is_source",
    "is_fleet",
    "is_detritus",
]


def _needs_sespy():
    if not network_sespy.sespy_available():
        pytest.skip("SESPy >= 1.23.0 not installed")


def _balanced_example():
    from pypath.core.ecopath import rpath

    from pypath_shiny.pages.home import build_example_params

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(build_example_params())


def _lithuanian_coast():
    from pypath.core.ecopath import rpath
    from pypath.examples import load_example_model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(load_example_model("Lithuanian_Coast"))


def test_ui_renders():
    assert network_sespy_ui() is not None


def test_server_signature():
    p = list(inspect.signature(network_sespy_server).parameters)
    assert p == ["input", "output", "session", "model_data"]


def test_page_without_sespy_shows_install_line(monkeypatch):
    monkeypatch.setattr(network_sespy, "sespy_available", lambda: False)
    notice = network_sespy.status_notice(_balanced_example())
    assert notice is not None
    assert network_sespy.SESPY_INSTALL in str(notice)


def test_page_unbalanced_message(monkeypatch):
    from pypath.core.params import create_rpath_params

    from pypath_shiny.pages.analysis import BALANCE_FIRST  # noqa: F401

    monkeypatch.setattr(network_sespy, "sespy_available", lambda: True)
    params = create_rpath_params(["A", "B"], [1, 0])  # params, not a balanced model
    for data in (None, params):
        notice = str(network_sespy.status_notice(data))
        assert "not balanced yet" in notice
        assert "Balance Model" in notice


def test_a_balanced_model_with_sespy_has_no_notice(monkeypatch):
    monkeypatch.setattr(network_sespy, "sespy_available", lambda: True)
    assert network_sespy.status_notice(_balanced_example()) is None


def test_help_texts_are_as_written():
    html = str(network_sespy_ui())
    assert "Run Ecosim before any decision." in html
    assert "55–100 % of groups" in html
    assert "an index, not a forecast of % change" in html
    assert "Direct, indirect and total are sums of unit presses" in str(
        network_sespy.MULTI_SOURCE_HELP
    )


def test_press_table_and_chart():
    _needs_sespy()
    model = _balanced_example()
    table = network_sespy.press_table(model, {"Trawlers": 10.0})
    assert list(table.columns) == ["Group"] + PRESS_COLUMNS
    keys = table["impact_index"].abs().tolist()
    assert keys == sorted(keys, reverse=True)
    fig = network_sespy.press_figure(table)
    assert isinstance(fig, go.Figure)
    from pypath_shiny.services.page_theme import apply_page_theme

    dark = apply_page_theme(fig, dark=True)
    assert dark.layout.paper_bgcolor == "rgba(0,0,0,0)"


def test_press_percent_is_a_fraction_for_sespy():
    _needs_sespy()
    from pypath.analysis.sespy_link import press_intervention

    model = _balanced_example()
    got = network_sespy.press_table(model, {"Trawlers": 10.0}).set_index("Group")
    want = press_intervention(model, {"Trawlers": 0.1})
    for col in ("direct", "indirect", "total", "impact_index"):
        for name in want.index:
            assert got.loc[name, col] == pytest.approx(want.loc[name, col])


NAMES = ["Seals", "Fish", "Trawlers"]


def test_typed_percents_survive_a_change_of_sources():
    typed = {"Seals": 25.0, "Trawlers": 5.0}

    def read(name):
        return typed.get(name, network_sespy.NOT_RENDERED)

    # Trawlers is added to Seals: Seals keeps 25, a new box starts at 10
    shown = network_sespy.box_values(NAMES, {"Seals", "Fish"}, read)
    assert shown == [("Seals", 25.0), ("Fish", 10.0)]
    shown = network_sespy.box_values(NAMES, {"Seals", "Trawlers"}, read)
    assert shown == [("Seals", 25.0), ("Trawlers", 5.0)]


def test_an_empty_box_is_skipped_not_taken_as_ten():
    read = {"Seals": 25.0, "Fish": None}.get
    percents, empty = network_sespy.collect_percents(NAMES, {"Seals", "Fish"}, read)
    assert percents == {"Seals": 25.0}
    assert empty == ["Fish"]
    percents, empty = network_sespy.collect_percents(NAMES, {"Fish"}, read)
    assert percents == {} and empty == ["Fish"]


def test_an_emptied_box_stays_empty_when_sources_change():
    read = {"Seals": None}.get
    shown = network_sespy.box_values(
        NAMES, {"Seals", "Fish"}, lambda n: read(n, network_sespy.NOT_RENDERED)
    )
    assert shown == [("Seals", None), ("Fish", 10.0)]
    percents, empty = network_sespy.collect_percents(
        NAMES, {"Seals", "Fish"}, lambda n: read(n, network_sespy.NOT_RENDERED)
    )
    assert percents == {} and empty == ["Seals", "Fish"]


def test_percent_boxes_are_keyed_by_name_across_models():
    typed = {network_sespy._pct_id("Fish"): 40.0}

    def read_box(name):
        return typed.get(network_sespy._pct_id(name), network_sespy.NOT_RENDERED)

    first = ["Seals", "Fish", "Trawlers"]
    second = ["Trawlers", "Cod", "Fish", "Seals"]
    shown = dict(network_sespy.box_values(first, {"Fish", "Seals"}, read_box))
    assert shown == {"Fish": 40.0, "Seals": 10.0}
    shown = dict(network_sespy.box_values(second, {"Fish", "Cod"}, read_box))
    assert shown == {"Fish": 40.0, "Cod": 10.0}
    percents, _ = network_sespy.collect_percents(second, {"Fish"}, read_box)
    assert percents == {"Fish": 40.0}


def test_percent_ids_are_valid_and_unique():
    names = ["Cod (adult)", "Cod  adult", "cod-adult", "Cod_adult", "Ål"]
    ids = [network_sespy._pct_id(n) for n in names]
    assert len(set(ids)) == len(names)
    assert all(i.isidentifier() for i in ids)
    assert network_sespy._pct_id("Cod (adult)") == ids[0]


def test_linalg_error_is_a_message_not_a_traceback(monkeypatch):
    import numpy as np

    def boom(*args, **kwargs):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(network_sespy, "press_intervention", boom)
    monkeypatch.setattr(network_sespy, "loop_strengths", boom)
    table, error = network_sespy.safe_press(object(), {"Seals": 10.0})
    assert table is None and "Singular" in error
    view = network_sespy.safe_loops(object(), 3)
    assert "Singular" in view["error"]


def test_a_bad_source_is_a_message_not_a_traceback():
    _needs_sespy()
    model = _balanced_example()
    table, error = network_sespy.safe_press(model, {"NoSuchGroup": 10.0})
    assert table is None
    assert error


def test_loops_panel_top_50():
    _needs_sespy()
    view = network_sespy.loops_view(_lithuanian_coast(), 4)
    assert len(view["top"]) == 50
    assert view["n_loops"] > 50
    assert "of 5909" in view["summary"] or str(view["n_loops"]) in view["summary"]
    assert list(view["top"].columns)[0] == "members"


def test_loops_note_when_longer_loops_may_matter():
    _needs_sespy()
    view = network_sespy.loops_view(_balanced_example(), 3)
    diag = view["diagnostics"]
    if diag["longer_loops_bounded"]:
        assert view["note"] is None
    else:
        assert (
            "Loops longer than 3 groups may carry as much strength as these; "
            "the list is complete only up to 3." == view["note"]
        )
