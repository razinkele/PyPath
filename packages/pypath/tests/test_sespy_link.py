"""Tests for pypath.analysis.sespy_link (SESPy 1.23.0 is optional)."""

import copy
import subprocess
import sys
import types
import warnings

import numpy as np
import pytest

from pypath.analysis import sespy_link
from pypath.core.analysis import direct_impact_matrix, mixed_trophic_impacts
from pypath.core.ecopath import rpath
from tests.continuous_support import reco_plain


@pytest.fixture(scope="module")
def reco():
    return reco_plain()


@pytest.fixture(scope="module")
def model(reco):
    return reco[0]


def _refit(reco, mutate):
    _, params = reco
    p = copy.deepcopy(params)
    mutate(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(p)


class TestWithSespy:
    @pytest.fixture(autouse=True)
    def _sespy(self):
        if not sespy_link.sespy_available():
            pytest.skip("SESPy >= 1.23.0 not installed")

    def test_to_isa_reco(self, model):
        isa = sespy_link.to_isa(model)
        names = [str(g) for g in model.Group]
        assert [e.id for e in isa.elements] == names
        d = direct_impact_matrix(model)
        assert len(isa.connections) == np.count_nonzero(d)
        idx = {n: i for i, n in enumerate(names)}
        for c in isa.connections:
            v = d[idx[c.source], idx[c.target]]
            assert c.weight == abs(v)
            assert c.polarity == ("+" if v > 0 else "-")

    def test_press_equals_mti_every_source(self, model):
        names = [str(g) for g in model.Group]
        mti = mixed_trophic_impacts(model)
        for i, s in enumerate(names):
            got = sespy_link.press_intervention(model, {s: 1.0})["total"]
            np.testing.assert_allclose(got.to_numpy(), mti[i], atol=1e-12, rtol=0)

    def test_columns_and_flags(self, model):
        df = sespy_link.press_intervention(model, {"Detritus": 0.1})
        assert list(df.columns) == [
            "direct", "indirect", "total", "impact_index",
            "sign", "is_source", "is_fleet", "is_detritus",
        ]  # fmt: skip
        assert list(df.index) == [str(g) for g in model.Group]
        assert df.loc["Detritus", "is_source"]
        assert df.loc["Trawlers", "is_fleet"]
        assert df.loc["Detritus", ["direct", "indirect", "total"]].eq(0).all()
        assert df.loc["Detritus", "impact_index"] == 0

    def test_fraction_convention(self, model):
        df = sespy_link.press_intervention(model, {"Trawlers": 0.1})
        rest = ~df["is_detritus"]
        np.testing.assert_allclose(
            df.loc[rest, "impact_index"], 0.1 * df.loc[rest, "total"], atol=1e-14
        )

    def test_combined_sources_marked(self, model):
        df = sespy_link.press_intervention(model, {"Trawlers": 0.1, "Midwater": -0.1})
        assert df.loc[["Trawlers", "Midwater"], "is_source"].all()
        assert df["is_source"].sum() == 2

    def test_combined_detritus_and_fleet_is_sum_of_singles(self, model):
        both = sespy_link.press_intervention(model, {"Detritus": 0.1, "Trawlers": 0.2})
        one = sespy_link.press_intervention(model, {"Detritus": 0.1})
        two = sespy_link.press_intervention(model, {"Trawlers": 0.2})
        for col in ("direct", "indirect", "total", "impact_index"):
            np.testing.assert_allclose(
                both[col], one[col] + two[col], atol=1e-12, err_msg=col
            )

    def test_zero_change_all_signs_zero(self, model):
        df = sespy_link.press_intervention(model, {"Trawlers": 0.0})
        assert (df["sign"] == "0").all()
        assert (df["impact_index"] == 0).all()

    def test_loops_match_sespy(self, model):
        from sespy import network

        ref = network.loop_strengths(sespy_link.to_isa(model), max_length=3)
        out = sespy_link.loop_strengths(model, max_length=3)
        assert out["n_loops"] == len(ref["rows"]) == len(out["loops"])
        for got, want in zip(out["loops"].itertuples(), ref["rows"]):
            fwd = [str(m) for m in want["cycle_forward"]]
            assert got.members == " → ".join(fwd + fwd[:1])
            rev = want["cycle_reverse"]
            assert got.reverse == (" → ".join(rev + rev[:1]) if rev else "")
            assert got.length == want["length"]
            assert got.gain_forward == want["gain_forward"]
            if want["gain_reverse"] is None:
                assert np.isnan(got.gain_reverse)
            else:
                assert got.gain_reverse == want["gain_reverse"]
            assert got.net == want["net"]
        assert list(out["self_loops"].columns) == ["group", "gain"]
        assert len(out["self_loops"]) == len(ref["self_loops"])
        assert out["diagnostics"] == ref["diagnostics"]

    def test_two_four_rings_over_the_same_members_stay_distinct(self):
        from sespy.data_structure import Connection, Element, IsaData

        ids = ["A", "B", "C", "D"]
        edges = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A"),
                 ("A", "C"), ("C", "B"), ("B", "D"), ("D", "A")]  # fmt: skip
        edges = list(dict.fromkeys(edges))
        isa = IsaData(
            elements=[Element(i, i, "Drivers") for i in ids],
            connections=[Connection(a, b, polarity="+", weight=1.0) for a, b in edges],
        )
        from sespy.network import loop_strengths

        rows = loop_strengths(isa, max_length=4)["rows"]
        four = [r for r in rows if r["length"] == 4]
        assert len(four) >= 2
        assert len({tuple(sorted(r["members"])) for r in four}) < len(four)
        built = [sespy_link._loop_row(r)["members"] for r in four]
        assert len(set(built)) == len(built)
        for r, text in zip(four, built):
            steps = text.split(" → ")
            assert steps[0] == steps[-1] and len(steps) == 5
            for a, b in zip(steps, steps[1:]):
                assert (a, b) in edges

    def test_to_isa_without_fleets(self, reco):
        def drop(p):
            p.model = p.model.drop(
                columns=[
                    c for c in p.model.columns
                    if c.split(".")[0] in ("Trawlers", "Midwater", "Dredgers")
                ]
            )  # fmt: skip
            p.model = p.model[p.model["Type"] != 3].reset_index(drop=True)

        small = _refit(reco, drop)
        assert not (np.asarray(small.type) == 3).any()
        isa = sespy_link.to_isa(small)
        assert [e.id for e in isa.elements] == [str(g) for g in small.Group]
        df = sespy_link.press_intervention(small, {"Zooplankton": 0.1})
        assert not df["is_fleet"].any()

    def test_duplicate_names_refused(self, reco):
        def rename(p):
            for df in (p.model, p.diet):
                df.loc[df["Group"] == "Seals", "Group"] = "Trawlers"
            p.diet = p.diet.rename(columns={"Seals": "Trawlers"})

        dup = _refit(reco, rename)
        with pytest.raises(ValueError, match="group names must be unique"):
            sespy_link.to_isa(dup)


def test_loop_row_paths_are_the_real_rings():
    base = {"length": 4, "gain_forward": 1.0, "gain_reverse": None, "net": 1.0}
    one = {**base, "members": list("ABCD"), "cycle_forward": list("ABCD"),
           "cycle_reverse": None}  # fmt: skip
    two = {**base, "members": list("ABCD"), "cycle_forward": list("ACBD"),
           "cycle_reverse": list("ADBC")}  # fmt: skip
    a, b = sespy_link._loop_row(one), sespy_link._loop_row(two)
    assert a["members"] == "A → B → C → D → A" and a["reverse"] == ""
    assert b["members"] == "A → C → B → D → A"
    assert b["reverse"] == "A → D → B → C → A"
    assert a["members"] != b["members"]


def test_press_on_a_network_without_connections_is_zero(monkeypatch, model):
    monkeypatch.setattr(sespy_link, "_require_sespy", lambda: None)
    monkeypatch.setattr(
        sespy_link,
        "direct_impact_matrix",
        lambda m: np.zeros((len(m.Group),) * 2),
    )
    names = [str(g) for g in model.Group]
    df = sespy_link.press_intervention(model, {"Trawlers": 0.1})
    assert list(df.index) == names
    assert list(df.columns) == [
        "direct", "indirect", "total", "impact_index",
        "sign", "is_source", "is_fleet", "is_detritus",
    ]  # fmt: skip
    assert (df["sign"] == "0").all() and (df["impact_index"] == 0).all()
    assert df["is_source"].tolist() == [n == "Trawlers" for n in names]
    assert df.loc["Trawlers", "is_fleet"]
    with pytest.raises(ValueError, match="unknown source"):
        sespy_link.press_intervention(model, {"Nope": 0.1})


def test_no_sespy_install_hint(monkeypatch, model):
    monkeypatch.setattr(sespy_link, "sespy_available", lambda: False)
    for call in (
        lambda: sespy_link.to_isa(model),
        lambda: sespy_link.press_intervention(model, {"Trawlers": 0.1}),
        lambda: sespy_link.loop_strengths(model),
    ):
        with pytest.raises(ImportError) as exc:
            call()
        assert sespy_link.SESPY_INSTALL in str(exc.value)
    code = (
        "import sys; sys.modules['sespy'] = None; "
        "import pypath; import pypath.analysis.sespy_link"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_old_sespy_gives_install_hint(monkeypatch):
    fake = types.ModuleType("sespy")
    fake.__spec__ = types.SimpleNamespace(name="sespy")  # type: ignore[assignment]
    dynamics = types.ModuleType("sespy.dynamics")
    dynamics.press_intervention = lambda *a, **k: None
    network = types.ModuleType("sespy.network")
    monkeypatch.setitem(sys.modules, "sespy", fake)
    monkeypatch.setitem(sys.modules, "sespy.dynamics", dynamics)
    monkeypatch.setitem(sys.modules, "sespy.network", network)
    monkeypatch.setattr(sespy_link.importlib.util, "find_spec", lambda name: object())
    assert sespy_link.sespy_available() is False
