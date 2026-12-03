"""Per-link and rate forcing: apply_rate_forcing, its helpers, ForcedImmig
and the EwE-F RateForcing reader."""

import warnings

import numpy as np
import pytest

from pypath.core.ecosim import rsim_run
from pypath.core.forcing import (
    RATE_AREA,
    RATE_IMMIGRATION,
    RATE_IMPORT,
    RATE_MORT,
    RATE_SEARCH,
    RATE_VUL,
    apply_rate_forcing,
    set_immigration_forcing,
    set_link_forcing,
)
from pypath.io.ewef import _read_rate_forcing
from tests.ibm_toy_support import SMELT, _scenario

COD = 4


def test_codes_map_to_their_channels():
    sc, _ = _scenario()
    f = sc.forcing
    apply_rate_forcing(
        sc,
        [
            (RATE_SEARCH, SMELT, COD, [2.0]),
            (RATE_AREA, SMELT, COD, [4.0]),
            (RATE_MORT, COD, COD, [0.0, 3.0]),
        ],
    )
    assert f.ForcedSearchLink[0, SMELT, COD] == pytest.approx(0.5, rel=1e-9)
    assert f.ForcedSearchLink[0, 2, COD] == 1.0  # other links untouched
    assert f.ForcedMort[0, COD] == 1.0  # a 0 is ignored
    assert np.all(f.ForcedMort[1:, COD] == 3.0)  # last value held


def test_vulnerability_link_warns_under_rpath_rule():
    sc, _ = _scenario()
    assert not sc.params.PREY_FTIME_ARENA
    with pytest.warns(UserWarning, match="EwE fast-group rule"):
        apply_rate_forcing(sc, [(RATE_VUL, SMELT, COD, [2.0])])


def test_import_and_bad_groups_refused():
    sc, _ = _scenario()
    with pytest.raises(ValueError, match="code 7"):
        apply_rate_forcing(sc, [(RATE_IMPORT, 5, 5, [1.0])])
    with pytest.raises(ValueError, match="not a living group"):
        apply_rate_forcing(sc, [(RATE_IMMIGRATION, 5, 5, [1.0])])
    with pytest.raises(ValueError, match="no group named"):
        set_link_forcing(sc, "Herring", "Cod", [1.0])


def _run(sc):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_run(sc, method="RK4")


def test_search_link_forcing_stops_one_link():
    base, _ = _scenario()
    cut, _ = _scenario()
    set_link_forcing(cut, "Smelt", "Cod", [0.0])
    b0, b1 = _run(base).out_Biomass, _run(cut).out_Biomass
    assert b1[-1, SMELT] > b0[-1, SMELT]  # freed from cod
    assert b1[-1, COD] != pytest.approx(b0[-1, COD])


def test_immigration_forcing_scales_the_flow():
    def run(mult):
        sc, model = _scenario()
        imm = np.zeros(model.NUM_GROUPS + 1)
        imm[SMELT] = 0.5
        sc.params.Immigration = imm
        if mult is not None:
            set_immigration_forcing(sc, "Smelt", [mult])
        return _run(sc).out_Biomass[-1, SMELT]

    assert run(1.0) == pytest.approx(run(None), rel=1e-9)
    assert run(3.0) > run(1.0) > run(0.0)


def _rate_file(path, label):
    path.write_text(
        '"Number of months",2\n"Number of applications",2\n'
        '"Application","Prey","Predator","Type"\n'
        "1,3,4,1\n2,3,3,9\n"
        f'"Month","{label}","Smelt|Smelt|9"\n'
        '"Month 1",2.0,0.0\n"Month 2",0.5,1.5\n'
    )
    return path


def test_reader(tmp_path):
    names = ["Phyto", "Zoo", "Smelt", "Cod", "Det"]
    apps = _read_rate_forcing(_rate_file(tmp_path / "r.csv", "Cod|Smelt|1"), names)
    assert [a[:3] for a in apps] == [(1, 3, 4), (9, 3, 3)]
    np.testing.assert_array_equal(apps[0][3], [2.0, 0.5])
    with pytest.raises(ValueError, match="labelled"):
        _read_rate_forcing(_rate_file(tmp_path / "s.csv", "Zoo|Smelt|1"), names)
