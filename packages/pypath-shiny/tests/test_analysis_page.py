"""Tests for pages/analysis.py — UI renders and server signature."""

import inspect

from pypath_shiny.pages.analysis import analysis_server, analysis_ui


def test_analysis_ui_renders():
    assert analysis_ui() is not None


def test_analysis_server_exact_signature():
    p = list(inspect.signature(analysis_server).parameters)
    assert p == ["input", "output", "session", "model_data", "sim_results"]


def _texts(fig) -> str:
    return "\n".join(t.get_text() for ax in fig.axes for t in ax.texts)


def _balanced_example():
    import warnings

    from pypath.core.ecopath import rpath

    from pypath_shiny.pages.home import build_example_params

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(build_example_params())


def test_an_unbalanced_model_gets_a_message_where_the_food_web_would_be():
    # the plot area was left empty, with nothing to say why
    import matplotlib.pyplot as plt

    from pypath_shiny.pages.analysis import foodweb_figure

    fig = foodweb_figure(None)
    try:
        assert "Balance Model" in _texts(fig)
        assert "Ecopath Model" in _texts(fig)  # the page the button is on
    finally:
        plt.close(fig)


def test_an_unbalanced_model_gets_a_message_where_the_spectrum_would_be():
    import matplotlib.pyplot as plt

    from pypath_shiny.pages.analysis import trophic_spectrum_figure

    fig = trophic_spectrum_figure(None, "biomass")
    try:
        assert "Balance Model" in _texts(fig)
    finally:
        plt.close(fig)


def test_a_balanced_model_still_gets_its_plots():
    import matplotlib.pyplot as plt

    from pypath_shiny.pages.analysis import foodweb_figure, trophic_spectrum_figure

    model = _balanced_example()
    for fig in (foodweb_figure(model), trophic_spectrum_figure(model, "biomass")):
        try:
            assert "Balance Model" not in _texts(fig)
            assert "Could not plot" not in _texts(fig)
            assert any(ax.axison for ax in fig.axes)
        finally:
            plt.close(fig)


def test_a_plot_that_fails_says_so_in_its_place():
    import matplotlib.pyplot as plt

    from pypath_shiny.pages.analysis import foodweb_figure

    fig = foodweb_figure(object())  # nothing the plot can read
    try:
        assert "Could not plot food web" in _texts(fig)
    finally:
        plt.close(fig)


def test_the_analysis_plots_are_drawn_by_those_functions():
    source = inspect.getsource(analysis_server)
    assert "return foodweb_figure(get_balanced_model())" in source
    assert "trophic_spectrum_figure(get_balanced_model()," in source


def test_the_message_stays_inside_a_narrow_plot_area():
    # the page sizes the figure to its place before saving it: the spectrum's
    # card, or any plot on a phone, is narrower than the instruction's line
    import matplotlib.pyplot as plt

    from pypath_shiny.pages.analysis import BALANCE_FIRST, message_figure

    message = BALANCE_FIRST.format(what="the trophic spectrum")
    for width_px in (300, 480, 731, 1340):
        fig = message_figure(message)
        try:
            fig.set_dpi(100)
            fig.set_size_inches(width_px / 100, 4.0)
            fig.canvas.draw()
            text = fig.axes[0].texts[0]
            box = text.get_window_extent(fig.canvas.get_renderer())
            assert box.x0 >= 0 and box.x1 <= width_px, (width_px, box.x0, box.x1)
            assert box.y0 >= 0 and box.y1 <= 400, (width_px, box.y0, box.y1)
            # every word is still there, however the lines fall
            assert text._get_wrapped_text().split() == message.split()
            if width_px == 300:
                assert text._get_wrapped_text().count("\n") > message.count("\n")
        finally:
            plt.close(fig)


# --- Cycling and indirect flows (pypath-ewe 1.36.0 indices) -----------------


def _flow(model):
    from pypath.core.indicators import flow_analysis

    return flow_analysis(model)


def test_the_cycling_card_shows_every_index_of_a_balanced_model():
    from pypath_shiny.pages.analysis import cycling_index_rows

    rows = cycling_index_rows(_flow(_balanced_example()))
    labels = [label for label, _ in rows]
    assert labels[:3] == [
        "Total throughflow",
        "Cycled throughflow",
        "Straight throughflow",
    ]
    assert "Finn cycling index, all flows (FCIb)" in labels
    assert labels[-3] == "Indirect / direct flow, realized"  # realized first
    values = " ".join(value for _, value in rows)
    assert "nan" not in values.lower()
    assert "—" not in values  # the example has imports: all defined


def test_an_index_the_flows_do_not_define_shows_a_dash_and_why():
    # without imports the path length and the realized ratio are NaN; the
    # table printed "nan" for such values
    import numpy as np
    from pypath.core.indicators import flow_analysis_from_matrix

    from pypath_shiny.pages.analysis import cycling_index_rows

    # two compartments feeding each other, one respiring; no import column
    T = np.zeros((4, 4))
    T[1, 0] = 5.0
    T[0, 1] = 4.0
    T[2, 1] = 1.0
    rows = dict(cycling_index_rows(flow_analysis_from_matrix(T, 2)))
    assert rows["Average path length"] == "— (no imports)"
    assert rows["Indirect / direct flow, realized"] == "— (no imports)"


def test_flows_without_an_integral_matrix_show_no_cycling_figures():
    # a closed loop that loses nothing (A -> B -> A) has no (I - G)^-1: the
    # core then reports zero cycling, which the card must not show as a result
    import numpy as np
    from pypath.core.indicators import flow_analysis_from_matrix

    from pypath_shiny.pages.analysis import cycled_throughflow_frame, cycling_index_rows

    T = np.zeros((3, 3))
    T[1, 0] = 5.0
    T[0, 1] = 5.0
    fa = flow_analysis_from_matrix(T, 2)
    assert fa.total_cycled_throughflow == 0.0  # the core's "no result"
    assert fa.integral_matrix_defined is False
    rows = dict(cycling_index_rows(fa))
    undefined = "\u2014 (not defined for these flows)"
    for key in (
        "Cycled throughflow",
        "Straight throughflow",
        "Finn cycling index, all flows (FCIb)",
        "Indirect / direct flow, output oriented",
        "Indirect / direct flow, input oriented",
    ):
        assert rows[key] == undefined, key
    assert rows["Total throughflow"].startswith("10.000")
    assert rows["Indirect / direct flow, realized"] == "\u2014 (no imports)"
    df = cycled_throughflow_frame(fa, ["A", "B"])
    assert list(df["Message"]) == ["The cycling is not defined for these flows"]


def test_flows_without_internal_links_show_their_zero_cycling():
    # a producer whose production is all exported: G = 0, N = I; the ratios
    # are undefined (no direct flow) but the cycling is a real zero
    import numpy as np
    from pypath.core.indicators import flow_analysis_from_matrix

    from pypath_shiny.pages.analysis import cycled_throughflow_frame, cycling_index_rows

    T = np.zeros((4, 4))  # one compartment, respiration, export, import
    T[0, 3] = 10.0  # import (production)
    T[2, 0] = 10.0  # all exported
    fa = flow_analysis_from_matrix(T, 1)
    assert np.isnan(fa.indirect_direct_ratio_output)
    assert fa.integral_matrix_defined is True
    rows = dict(cycling_index_rows(fa))
    assert rows["Cycled throughflow"].startswith("0.000")
    assert rows["Straight throughflow"].startswith("10.000")
    assert rows["Finn cycling index, all flows (FCIb)"] == "0.0%"
    assert rows["Indirect / direct flow, output oriented"] == (
        "\u2014 (not defined for these flows)"
    )
    df = cycled_throughflow_frame(fa, ["P"])
    assert list(df["Message"]) == ["No throughflow cycles in this model"]


def test_a_realized_ratio_missing_despite_imports_is_not_blamed_on_them():
    from dataclasses import replace

    from pypath_shiny.pages.analysis import cycling_index_rows

    fa = replace(_flow(_balanced_example()), indirect_direct_ratio=float("nan"))
    rows = dict(cycling_index_rows(fa))
    assert rows["Indirect / direct flow, realized"] == (
        "\u2014 (not defined for these flows)"
    )


def test_each_groups_cycled_throughflow_carries_its_own_name():
    # entry i of the flow analysis is the model's group i; fleets come after
    # the compartments and have none
    from dataclasses import replace

    import numpy as np

    from pypath_shiny.pages.analysis import cycled_throughflow_frame

    fa = replace(
        _flow(_balanced_example()),
        node_cycled_throughflow=np.array([0.0, 2.0, 1.0]),
        total_cycled_throughflow=3.0,
    )
    df = cycled_throughflow_frame(fa, ["A", "B", "C", "Fleet"])
    assert list(df["Group"]) == ["B", "C"]  # nothing cycled through A
    assert list(df["Cycled throughflow"]) == [2.0, 1.0]
    assert np.allclose(df["Share (%)"], [200 / 3, 100 / 3])


def test_a_shipped_models_cycling_table_matches_its_groups():
    import warnings

    import numpy as np
    from pypath.core.ecopath import rpath
    from pypath.examples import load_example_model

    from pypath_shiny.pages.analysis import cycled_throughflow_frame

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = rpath(load_example_model("Central_Baltic"))
    fa = _flow(model)
    df = cycled_throughflow_frame(fa, model.Group)
    groups = list(model.Group)
    for group, value in zip(df["Group"], df["Cycled throughflow"]):
        assert value == fa.node_cycled_throughflow[groups.index(group)]
    assert df["Group"].iloc[0] == "Detritus-water column"
    assert np.isclose(df["Share (%)"].sum(), 100.0)


def test_a_model_without_cycling_says_so():
    from dataclasses import replace

    import numpy as np

    from pypath_shiny.pages.analysis import cycled_throughflow_frame

    fa = replace(
        _flow(_balanced_example()),
        node_cycled_throughflow=np.zeros(3),
        total_cycled_throughflow=0.0,
    )
    df = cycled_throughflow_frame(fa, ["A", "B", "C"])
    assert list(df.columns) == ["Message"]


def test_the_cycling_card_is_on_the_network_tab_and_wired():
    html = str(analysis_ui())
    for output_id in ("cycling_status", "cycling_indices", "cycled_throughflow_table"):
        assert f'id="{output_id}"' in html
    source = inspect.getsource(analysis_server)
    assert "return flow_analysis(model)" in source
    assert "cycling_index_rows(fa)" in source
    assert "cycled_throughflow_frame(fa, model.Group)" in source


def test_a_failed_analysis_does_not_ask_to_balance_a_balanced_model():
    source = inspect.getsource(analysis_server)
    table = source[source.index("def cycled_throughflow_table") :]
    table = table[: table.index("@render", 1)] if "@render" in table[1:] else table
    assert "The cycling could not be calculated for this model" in table
    assert table.index("if model is None") < table.index("if fa is None")


def test_the_system_indices_show_ewes_throughput_and_biomass_ratio():
    # the figures EwE's Ecopath Statistics report (oracle-checked in the core)
    from pypath.core.indicators import system_maturity

    from pypath_shiny.pages.analysis import ewe_statistics_rows

    sm = system_maturity(_balanced_example())
    rows = dict(ewe_statistics_rows(sm))
    assert list(rows) == [
        "Total system throughput (EwE)",
        "Living biomass / total throughput (EwE)",
    ]
    assert rows["Total system throughput (EwE)"] == (
        f"{sm.total_system_throughput:.3f} t/km²/yr"
    )
    assert rows["Living biomass / total throughput (EwE)"] == f"{sm.b_tst_ratio:.4f} yr"


def test_a_missing_ewe_ratio_shows_a_dash_not_nan():
    from dataclasses import replace

    from pypath.core.indicators import system_maturity

    from pypath_shiny.pages.analysis import ewe_statistics_rows

    sm = replace(
        system_maturity(_balanced_example()),
        total_system_throughput=0.0,
        b_tst_ratio=float("nan"),
    )
    rows = dict(ewe_statistics_rows(sm))
    assert rows["Living biomass / total throughput (EwE)"] == "— (no throughput)"
    assert "nan" not in " ".join(rows.values())


def test_a_failed_ewe_statistics_calculation_keeps_the_card():
    from pypath_shiny.pages.analysis import ewe_statistics_rows

    rows = dict(ewe_statistics_rows(None))
    assert set(rows.values()) == {"— (could not be calculated)"}
    assert len(rows) == 2


def test_the_system_indices_card_is_wired_to_ewes_statistics():
    source = inspect.getsource(analysis_server)
    assert "system_maturity(model)" in source
    assert "ewe_statistics_rows(get_system_maturity())" in source
    # the card's own sum is not EwE's TST and must not carry its name
    assert '"Total System Throughput"' not in source
    assert '"Consumption + production, living groups"' in source


def test_the_biomass_row_counts_the_living_groups_only():
    # the ratio beside it is EwE's living biomass / throughput: the row must
    # show the same biomass, not the detritus-inclusive total
    import numpy as np
    from pypath.core.indicators import system_maturity

    from pypath_shiny.pages.analysis import living_biomass

    model = _balanced_example()
    expected = float(np.sum(np.asarray(model.Biomass)[np.asarray(model.type) < 2]))
    assert living_biomass(model) == expected
    assert living_biomass(model) == system_maturity(model).total_biomass


def test_the_system_indices_card_labels_the_living_biomass():
    source = inspect.getsource(analysis_server)
    assert '"Living biomass"' in source
    assert '"Total Biomass"' not in source
    assert "living_biomass(model)" in source
