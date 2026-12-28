"""The Python in the documentation is right, and the tutorials run as written.

Every page, README and notebook that shows Python is listed in ``LEDGER``.
The code of each is checked against the library (imports exist, calls fit
their signatures), and the pages listed with ``runs=True`` are run block by
block, as a reader would. A block of such a page that cannot be run for a
reader is marked in the page (see ``docs_support``), and the ledger says how many
such blocks each page has, so that one more shows here.

A file whose code is known not to fit the library, and whose fate is not
decided, is listed with ``held="why"``: its check is expected to fail, and
fails the day it passes, so the file cannot be mended or forgotten in silence.

This file is not marked slow: the documentation is checked on every push.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from tests import docs_support as docs_code

PACKAGE = Path(__file__).parent.parent
REPOSITORY = PACKAGE.parent.parent

pytestmark = [
    pytest.mark.skipif(
        not (PACKAGE / "docs" / "docs").is_dir(),
        reason="the documentation is not in this tree",
    ),
    pytest.mark.filterwarnings("ignore"),
]


@dataclass(frozen=True)
class Entry:
    """A file that shows Python: whether it is run, and how much of it is not."""

    path: str  # from the package folder
    runs: bool
    not_run: int = 0
    held: str = ""  # why its code is expected not to fit the library
    writes: tuple = ()  # the files it saves in the folder it is run in

    @property
    def file(self) -> Path:
        return (PACKAGE / self.path).resolve()

    def __str__(self) -> str:
        return self.path


_UNUSED_CLASSES = (
    "written for classes nothing uses, with methods they never had; "
    "delete or rewrite is the maintainer's decision"
)

LEDGER = (
    # The site, in the order of its menu.
    Entry("docs/docs/index.md", runs=True, not_run=1),
    Entry(
        "docs/docs/getting-started.md",
        runs=True,
        not_run=3,
        # its last steps: the model saved as CSV files and exported
        writes=(
            "my_model.ewecsv.zip",
            "tutorial_diet.csv",
            "tutorial_model.csv",
            "tutorial_pedigree.csv",
        ),
    ),
    Entry("docs/docs/api/core.md", runs=False),
    Entry("docs/docs/api/io.md", runs=False),
    Entry("docs/docs/api/spatial.md", runs=False),
    Entry("docs/docs/api/analysis.md", runs=False),
    Entry("docs/docs/guides/parity.md", runs=False),
    Entry("docs/docs/guides/network-analysis.md", runs=True),
    Entry("docs/docs/guides/ibm-parameterization.md", runs=True),
    Entry("docs/docs/guides/autofix.md", runs=True),
    Entry(
        "docs/docs/examples/basic-model.md",
        runs=True,
        not_run=3,
        # its last step: the model saved as CSV files
        writes=("basic_diet.csv", "basic_model.csv", "basic_pedigree.csv"),
    ),
    Entry("docs/docs/examples/ewe-database.md", runs=False),
    Entry("docs/docs/examples/example-models.md", runs=True, not_run=2),
    Entry("docs/docs/examples/spatial.md", runs=True, not_run=1),
    Entry("docs/docs/examples/hydrodynamic-link.md", runs=True),
    Entry("docs/docs/examples/ibm.md", runs=True),
    # What a visitor of the repository or of the package's page reads first.
    Entry("README.md", runs=True),
    Entry("../../README.md", runs=True, not_run=2),
    Entry("example_model_data/README.md", runs=False),
    # Shipped with the package, beside each example model.
    Entry("src/pypath/examples/data/Central_Baltic/README.md", runs=True),
    Entry("src/pypath/examples/data/Curonian_Lagoon/README.md", runs=True),
    Entry("src/pypath/examples/data/Lithuanian_Coast/README.md", runs=True),
    # The one older guide the repository's README sends a reader to that
    # shows the library's calls.
    Entry("../../PEST_CALIBRATION_GUIDE.md", runs=False),
    # Notebooks. Each of these six teaches classes that nothing in the library
    # or the app uses, through methods the classes never had. Whether to
    # delete them, or to rewrite them as tutorials of stand-alone classes, is
    # the maintainer's decision.
    *(
        Entry(f"docs/notebooks/{name}.ipynb", runs=False, held=_UNUSED_CLASSES)
        for name in (
            "01_pedigree_system",
            "02_taxonomy_linkage",
            "03_size_distribution",
            "04_fleet_discard",
            "05_nutrient_cycling",
            "06_landings_system",
        )
    ),
)

IDS = [str(entry) for entry in LEDGER]


def _shows_python(path: Path) -> bool:
    if path.suffix == ".ipynb":
        return bool(docs_code.blocks_of(path))
    return docs_code.python_fences(path.read_text(encoding="utf-8")) > 0


def test_every_file_that_shows_python_is_in_the_ledger():
    listed = {entry.file for entry in LEDGER}
    assert len(listed) == len(LEDGER), "a file is listed twice"
    places = [
        *PACKAGE.glob("docs/docs/**/*.md"),
        *PACKAGE.glob("docs/notebooks/*.ipynb"),
        *PACKAGE.glob("example_model_data/*.md"),
        *PACKAGE.glob("src/pypath/examples/data/*/README.md"),
        PACKAGE / "README.md",
        REPOSITORY / "README.md",
        REPOSITORY / "PEST_CALIBRATION_GUIDE.md",
    ]
    shown = {p.resolve() for p in places if p.is_file() and _shows_python(p)}
    not_listed = sorted(str(p) for p in shown - listed)
    assert not_listed == [], f"add to the ledger in {Path(__file__).name}"
    # the repository's own README is not there when the package stands alone
    gone = sorted(
        entry.path
        for entry in LEDGER
        if not entry.file.is_file() and not entry.path.startswith("..")
    )
    assert gone == [], "listed in the ledger, but the file is not there"


def _blocks(entry):
    if not entry.file.is_file():
        pytest.skip(f"{entry.path} is not in this tree")
    return docs_code.blocks_of(entry.file)


@pytest.mark.parametrize("entry", LEDGER, ids=IDS)
def test_every_python_fence_is_read(entry):
    """A fence the reader below does not recognise would be checked by nothing."""
    blocks = _blocks(entry)
    assert blocks, "listed in the ledger, and shows no Python"
    if entry.file.suffix == ".md":
        text = entry.file.read_text(encoding="utf-8")
        assert len(blocks) == docs_code.python_fences(text)


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(
            entry,
            id=str(entry),
            marks=[pytest.mark.xfail(strict=True, reason=entry.held)]
            if entry.held
            else [],
        )
        for entry in LEDGER
    ],
)
def test_the_code_fits_the_library(entry):
    assert docs_code.problems(_blocks(entry)) == []


@pytest.mark.parametrize("entry", LEDGER, ids=IDS)
def test_a_block_is_left_out_only_where_the_ledger_expects_it(entry):
    left_out = [block for block in _blocks(entry) if block.not_run is not None]
    without_reason = [block.number for block in left_out if not block.not_run]
    assert without_reason == [], "a block marked 'not run' says why"
    if entry.runs:
        assert len(left_out) == entry.not_run
    else:
        assert left_out == [], "no block of this file is run: no mark is needed"


@pytest.mark.parametrize(
    "entry", [e for e in LEDGER if e.runs], ids=[str(e) for e in LEDGER if e.runs]
)
def test_the_page_runs_as_written(entry):
    _blocks(entry)
    docs_code.run(entry.file)


@pytest.mark.parametrize(
    "entry", [e for e in LEDGER if e.runs], ids=[str(e) for e in LEDGER if e.runs]
)
def test_a_page_saves_in_the_readers_folder_only_what_the_ledger_says(entry):
    """A reader runs a page beside their own files: a file the page writes
    there replaces theirs of the same name."""
    _blocks(entry)
    assert docs_code.left_behind(entry.file) == sorted(entry.writes)


#: written as a call in a page's prose, and not a function of the library
NOT_THE_LIBRARYS = {
    "clip": "mathematics",
    "floor": "mathematics",
    "MTI": "Rpath's function, in R",
    "random.seed": "the standard library's",
}

PROSE = sorted(
    {
        *PACKAGE.glob("docs/docs/**/*.md"),
        PACKAGE / "README.md",
        PACKAGE / "example_model_data" / "README.md",
        *PACKAGE.glob("src/pypath/examples/data/*/README.md"),
        REPOSITORY / "README.md",
    }
)


@pytest.mark.parametrize(
    "page", PROSE, ids=[p.relative_to(REPOSITORY).as_posix() for p in PROSE]
)
def test_a_function_a_page_names_is_one_the_library_has(page):
    """Hand-written lists of functions outlive the functions."""
    if not page.is_file():
        pytest.skip(f"{page.name} is not in this tree")
    library = docs_code.library_names()
    named = docs_code.named_functions(page.read_text(encoding="utf-8"))
    assert named or page.name != "core.md", "the core API page names functions"
    not_there = sorted(
        {
            name
            for name in named
            if name.rsplit(".", 1)[-1] not in library and name not in NOT_THE_LIBRARYS
        }
    )
    assert not_there == []


# --- what the tutorials say happens, happens ---------------------------------


def _column(scenario, group):
    return list(scenario.params.spname).index(group)


def _link_vulnerability(scenario, prey, predator):
    params = scenario.params
    links = [
        i
        for i in range(len(params.VV))
        if params.PreyFrom[i] == _column(scenario, prey)
        and params.PreyTo[i] == _column(scenario, predator)
    ]
    assert len(links) == 1
    return float(params.VV[links[0]])


@pytest.mark.parametrize("name", ["getting-started.md", "examples/basic-model.md"])
def test_a_tutorial_builds_a_model_that_balances_stays_put_and_can_be_fished(name):
    path = PACKAGE / "docs" / "docs" / name
    page = docs_code.run(path)
    model, scenario = page["model"], page["scenario"]
    fish = _column(scenario, "Small Fish")
    assert list(model.Group[:3]) == ["Phytoplankton", "Zooplankton", "Small Fish"]
    # the EE the page quotes, worked out by Ecopath and not entered
    assert page["params"].model["EE"].isna().all()
    np.testing.assert_allclose(model.EE[:3], [0.3375, 0.04, 0.25], rtol=1e-9)
    # left alone, the run stays where it was balanced, detritus included
    base = page["output"].out_Biomass
    assert base.shape == (601, 6)
    np.testing.assert_allclose(base[0, 1:5], [10.0, 5.0, 2.0, 100.0])
    np.testing.assert_allclose(base[:, 1:5], np.tile(base[0, 1:5], (601, 1)), rtol=1e-6)
    # doubled effort from year 10 to 30: less Small Fish, and back afterwards
    fished = page["fished"].out_Biomass[:, fish]
    assert fished[9 * 12] == pytest.approx(2.0, rel=1e-6)
    assert fished[30 * 12] == pytest.approx(1.2, abs=0.05)
    assert fished[-1] == pytest.approx(2.0, rel=1e-3)
    assert page["fished"].annual_Catch[19, fish] > page["fished"].annual_Catch[0, fish]
    # the vulnerability went to the link the page names, and acts
    assert _link_vulnerability(scenario, "Zooplankton", "Small Fish") == 5.0
    assert _link_vulnerability(scenario, "Phytoplankton", "Zooplankton") == 2.0
    assert page["steeper"].out_Biomass[30 * 12, fish] == pytest.approx(0.4, abs=0.05)
    # the model read back from its CSV files is the model
    again = page["rpath"](page["again"])
    np.testing.assert_allclose(again.EE[:3], model.EE[:3], rtol=1e-12)
    # the plot names its lines
    assert docs_code.legends(path) == [["Phytoplankton", "Zooplankton", "Small Fish"]]


def test_getting_started_shows_both_monthly_methods_at_rest():
    page = docs_code.run(PACKAGE / "docs" / "docs" / "getting-started.md")
    start = page["output"].out_Biomass[0, 1:5]
    for name in ("output_rk4", "output_ab"):
        np.testing.assert_allclose(page[name].out_Biomass[-1, 1:5], start, rtol=1e-6)


def test_the_landing_page_and_the_readmes_run_an_example_to_its_end():
    pages = [PACKAGE / "docs" / "docs" / "index.md", PACKAGE / "README.md"]
    if (REPOSITORY / "README.md").is_file():
        pages.append(REPOSITORY / "README.md")
    for path in pages:
        page = docs_code.run(path)
        living = page["scenario"].params.NUM_LIVING
        assert page["model"].NUM_LIVING == living == 20
        last_year = page["output"].annual_Biomass[-1, 1 : living + 1]
        assert page["output"].annual_Biomass.shape[0] == 50
        assert np.isfinite(last_year).all() and (last_year > 0).all()


@pytest.mark.parametrize(
    "parameter, group, value",
    [
        # the landing page's Forcing row: "Biomass, mortality, recruitment,
        # search rate, migration and prey availability prescribed by month"
        ("ForcedBio", "Small Fish", 1.0),
        ("ForcedMort", "Small Fish", 2.0),
        ("ForcedRecs", "Small Fish", 2.0),
        ("ForcedSearch", "Small Fish", 0.5),
        ("ForcedMigrate", "Small Fish", 0.5),
        ("ForcedPrey", "Zooplankton", 0.5),
    ],
)
@pytest.mark.parametrize("method", ["RK4", "AB"])
def test_a_forcing_the_landing_page_names_acts_in_a_run(
    parameter, group, value, method
):
    from pypath import adjust_forcing, rsim_run, rsim_scenario

    page = docs_code.run(PACKAGE / "docs" / "docs" / "getting-started.md")

    def run(forced):
        scenario = rsim_scenario(page["model"], page["params"], years=range(1, 7))
        if forced:
            adjust_forcing(
                scenario,
                parameter=parameter,
                group=group,
                sim_year=range(3, 6),
                sim_month=range(1, 13),
                value=value,
            )
        return rsim_run(scenario, method=method).out_Biomass[:, 1:5]

    plain, forced = run(False), run(True)
    np.testing.assert_allclose(forced[:24], plain[:24], rtol=1e-9)  # not yet
    change = np.abs(forced[24:61] / plain[24:61] - 1.0).max()
    assert change > 0.1, f"{parameter} changed the run by {change:.2g} at most"


def test_the_autofix_guide_runs_to_the_numbers_it_prints():
    """The guide warns with numbers. When the repair changes, so must the guide."""
    page = docs_code.run(PACKAGE / "docs" / "docs" / "guides" / "autofix.md")
    assert len(page["result"].fixes_applied) == 145
    assert page["kept"].size == page["left"].size == 20
    assert 0.990 < page["kept"].min() < 0.992 and 1.003 < page["kept"].max() < 1.005
    assert (page["left"] < 0.5).all()
    # asked for the report only, the scenario is left as it was
    assert page["report"]["fixes"] == [] and page["report"]["valid"] is True
    # the diagnosis of this example: nothing critical, and its three lists
    assert page["diagnosis"]["critical"] == []
    kinds = {issue["type"] for issue in page["diagnosis"]["warnings"]}
    assert kinds == {"low_biomass", "unrealistic_qb_pb"}
    assert {i["type"] for i in page["diagnosis"]["recommendations"]} == {"high_qq"}


def test_the_spatial_example_puts_the_fish_where_the_temperature_suits_them():
    from dataclasses import replace

    from pypath.spatial import EnvironmentalDrivers, diffusion_flux, rsim_run_spatial

    page = docs_code.run(PACKAGE / "docs" / "docs" / "examples" / "spatial.md")
    grid, scenario, years = page["grid"], page["scenario"], page["years"]
    assert grid.n_patches == 20 and page["chain"].n_patches == 10
    # "cells 0 to 4 are the southern row and 15 to 19 the northern one"
    latitude = grid.patch_centroids[:, 1]
    assert (latitude[:5] == latitude.min()).all()
    assert (latitude[15:] == latitude.max()).all()
    assert page["n_groups"] == 5 and page["group_names"] == [
        "Phytoplankton",
        "Zooplankton",
        "Small Fish",
        "Detritus",
        "Fleet",
    ]

    # "With every map uniform ... every group keeps its Ecopath biomass in
    # every patch", and the patches of a group add up to the map's value
    def run(ecospace, **more):
        return rsim_run_spatial(scenario, ecospace=ecospace, years=years, **more)

    uniform = run(page["ecospace"])
    assert uniform.out_Biomass_spatial.shape == (121, 6, 20)
    assert uniform.out_Biomass.shape == (121, 6)
    ecopath = np.array([10.0, 5.0, 2.0, 100.0])
    np.testing.assert_allclose(uniform.out_Biomass[-1, 1:5], ecopath, rtol=1e-6)
    by_patch = uniform.out_Biomass_spatial[-1, 1:5]
    np.testing.assert_allclose(by_patch.sum(axis=1), ecopath, rtol=1e-6)
    density = by_patch / page["area_share"]
    np.testing.assert_allclose(density, np.outer(ecopath, np.ones(20)), rtol=1e-6)
    # "a capacity of 0.5 everywhere gives the same run as 1 everywhere"
    half = replace(page["ecospace"], habitat_capacity=np.full((5, 20), 0.5))
    np.testing.assert_allclose(
        run(half).out_Biomass_spatial, uniform.out_Biomass_spatial, rtol=1e-9
    )
    # "a run with it is the run without it"
    drivers = EnvironmentalDrivers(layers={"temperature": page["layer"]})
    with_drivers = run(page["ecospace"], environmental_drivers=drivers)
    assert np.array_equal(with_drivers.out_Biomass_spatial, uniform.out_Biomass_spatial)

    # "The capacity of Small Fish by row is 0.64, 1, 0.64 and 0.17", and "a
    # group without a response keeps a capacity of 1 everywhere"
    capacity = page["capacity"]
    np.testing.assert_allclose(
        capacity[2].reshape(4, 5), np.outer([0.64, 1.0, 0.64, 0.17], np.ones(5)),
        atol=0.005,
    )  # fmt: skip
    assert (np.delete(capacity, 2, axis=0) == 1.0).all()
    # "its density by row is about 2.1, 3.2, 2.1 and 0.6 t/km2"
    by_row = page["fish"].reshape(4, 5)
    np.testing.assert_allclose(by_row, by_row[:, :1] * np.ones(5), rtol=1e-9)
    np.testing.assert_allclose(by_row[:, 0], [2.1, 3.2, 2.1, 0.6], atol=0.06)
    # "Over the whole map it holds 0.98 of its Ecopath biomass"
    assert page["result"].out_Biomass[-1, 3] / 2.0 == pytest.approx(0.98, abs=0.004)

    # dispersal: "the rate times the difference of its density", "patches at
    # the same density exchange nothing"
    level = np.full(20, 3.0)
    assert np.abs(diffusion_flux(level, 1.0, grid, grid.adjacency_matrix)).max() == 0
    bump = level.copy()
    bump[7] += 1.0
    one = diffusion_flux(bump, 1.0, grid, grid.adjacency_matrix)
    assert one[7] < 0 and one.sum() == pytest.approx(0.0, abs=1e-12)
    assert (one[[2, 6, 8, 12]] > 0).all() and np.count_nonzero(one) == 5
    np.testing.assert_allclose(
        diffusion_flux(bump, 2.5, grid, grid.adjacency_matrix), 2.5 * one
    )
    bump[7] += 1.0
    np.testing.assert_allclose(
        diffusion_flux(bump, 1.0, grid, grid.adjacency_matrix), 2.0 * one
    )

    # the salinity table: each patch has the value of its nearest point
    salinity = page["salinity"].values
    assert salinity.shape == (20,) and set(salinity) == {6.8, 7.1, 7.4}
    assert salinity[0] == 6.8 and salinity[4] == 7.1 and salinity[17] == 7.4
    # the connectivity numbers in the page's comments
    stats = page["stats"]
    assert (stats["n_nodes"], stats["n_edges"]) == (20, 31)
    assert (stats["min_degree"], stats["max_degree"]) == (2, 4)
    assert stats["isolated_patches"] == []
    assert page["haversine_distance"](20.0, 55.0, 21.5, 56.3) == pytest.approx(
        172.5, abs=0.05
    )
    assert (
        docs_code.legends(PACKAGE / "docs" / "docs" / "examples" / "spatial.md") == []
    )


def test_the_ibm_example_shows_what_its_text_says():
    import copy
    import random

    from pypath import SmeltIBM, SmeltParams, rpath, rsim_run, rsim_scenario
    from pypath.ibm import VisitorSmeltIBM

    page = docs_code.run(PACKAGE / "docs" / "docs" / "examples" / "ibm.md")
    years, ng = page["years"], page["ng"]
    assert ng == 6  # fleets count
    monthly = np.tile(page["water_temperature"], len(years))

    # the model as it was before the page gave the smelt a migration
    params = copy.deepcopy(page["params"])
    params.model = params.model.drop(columns=["Immigration", "Emigration"])

    def scenario():
        made = rsim_scenario(rpath(params), params, years=years)
        made.params.ibm_forcing = {"temperature": monthly}
        return made

    # "Without the IBM this scenario stays at the Ecopath biomass."
    plain = rsim_run(scenario()).out_Biomass
    np.testing.assert_allclose(plain[-1, 1:6], plain[0, 1:6], rtol=1e-6)
    assert plain.shape == (121, 7)

    # "the smelt double by the end of the first May, to about 6 t/km2, and are
    # down to about 0.1 t/km2 after ten years, every fish at the IBM's lowest
    # weight (0.1 g)"
    biomass, smelt = page["output"].out_Biomass, page["smelt"]
    assert biomass.shape == (121, 7)
    assert np.isfinite(biomass).all() and biomass.min() >= 0.0
    assert biomass[0, 3] == pytest.approx(3.0)
    assert int(biomass[:13, 3].argmax()) == 5
    assert biomass[5, 3] == pytest.approx(6.3, abs=0.2)
    assert biomass[-1, 3] == pytest.approx(0.11, abs=0.03)
    assert {round(fish.weight, 6) for fish in smelt.individuals} == {0.1}
    # the group's biomass is the IBM's
    assert biomass[-1, 3] == pytest.approx(smelt.get_aggregate_biomass(), rel=1e-9)

    # "the population can take at most what Ecosim's feeding would give the
    # group": offered 15 t/km2 a year it eats 15/12 in a month, offered ten
    # times as much it eats its appetite, which is less than 150/12
    def eaten(offered):
        fish = SmeltIBM(3, ng, SmeltParams.baltic_defaults())
        fish.initialize_from_ecosim(3.0, {}, 500)
        step = fish.compute_step(
            prey_available=np.array([0.0, offered, 0.0, 0.0, 0.0, 0.0]),
            predation_pressure=0.0,
            env_forcing={"temperature": 10.0, "month": 7},
            dt=1.0 / 12.0,
        )
        return step.consumption_by_prey

    assert eaten(15.0)[1] == pytest.approx(15.0 / 12.0, rel=1e-9)
    assert 15.0 / 12.0 < eaten(150.0)[1] < 150.0 / 12.0
    # position i of the IBM's arrays is group i + 1: Zooplankton is group 2
    assert np.count_nonzero(eaten(15.0)) == 1
    assert page["scenario"].params.spname[2] == "Zooplankton"

    # "at 19 C adults eat almost nothing", and the two numbers in the block
    curve = page["curve"]
    assert curve.factor(10.0) == pytest.approx(1.0)
    assert curve.factor(15.0) == pytest.approx(0.42, abs=0.005)
    assert curve.factor(19.0) == pytest.approx(0.0025, abs=0.00005)

    # "Call random.seed() with a number before rsim_run for an exact repeat."
    def resident():
        made = scenario()
        fish = SmeltIBM(
            group_index=3, n_groups=ng, params=SmeltParams.baltic_defaults()
        )
        fish.initialize_from_ecosim(made.start_state.Biomass[3], {}, 500)
        made.params.ibm_groups = {3: fish}
        random.seed(7)
        return rsim_run(made).out_Biomass

    again = resident()
    assert np.array_equal(again, resident())
    # ... and without a seed the page's own run agrees with it closely
    np.testing.assert_allclose(again, biomass, atol=0.01)

    # two IBM groups: each group's biomass is its own IBM's
    both = page["both"].out_Biomass
    assert np.isfinite(both).all() and both.min() >= 0.0
    for group, ibm in ((3, page["first"]), (4, page["second"])):
        assert both[-1, group] == pytest.approx(ibm.get_aggregate_biomass(), rel=1e-9)

    # "the visiting smelt stay between 2.6 and 3 t/km2 over the ten years"
    visit = page["visit"].out_Biomass[:, 3]
    assert 2.6 <= visit.min() and visit.max() <= 3.0 + 1e-9
    assert visit[12:].max() < 2.9
    # "without them no fish arrive and the stock dies out"
    lonely = scenario()
    visitor = VisitorSmeltIBM(
        group_index=3, n_groups=ng, params=SmeltParams.baltic_defaults(),
        arrival_ages=(2.0, 4.0), cohorts_per_arrival=8,
    )  # fmt: skip
    visitor.initialize_from_ecosim(lonely.start_state.Biomass[3], {}, 200)
    lonely.params.ibm_groups = {3: visitor}
    assert rsim_run(lonely).out_Biomass[-1, 3] < 1e-6
    assert len(visitor.individuals) == 0


IBM_GUIDE = PACKAGE / "docs" / "docs" / "guides" / "ibm-parameterization.md"


def test_the_ibm_guide_tabulates_the_smelt_defaults_the_library_has():
    from pypath.ibm.smelt import SmeltParams

    text = IBM_GUIDE.read_text(encoding="utf-8")
    smelt = SmeltParams.baltic_defaults()
    # every "Baltic Smelt" cell of the guide's three parameter tables
    tabulated = {
        "bioenerg": {
            "ra": ("0.0033 g O2/g/d", 0.0033),
            "rb": ("-0.227", -0.227),
            "q10": ("2.1", 2.1),
            "t_ref": ("10.0 C", 10.0),
            "sda_fraction": ("0.172", 0.172),
            "unassimilated_fraction": ("0.27", 0.27),
            "a_length": ("5.5", 5.5),
            "b_length": ("0.333", 0.333),
            "energy_density": ("5.0 kJ/g", 5.0),
            "reproduction_fraction": ("0.3", 0.3),
        },
        "movement": {
            "base_speed": ("0.3", 0.3),
            "habitat_weight": ("0.4", 0.4),
            "food_weight": ("0.4", 0.4),
            "predator_weight": ("0.2", 0.2),
            "migration_temp_threshold": ("4.0 C", 4.0),
            "migration_months": ("(3,4,5)", (3, 4, 5)),
        },
        "reproduction": {
            "fecundity_coefficient": ("200.0", 200.0),
            "fecundity_exponent": ("1.2", 1.2),
            "larval_base_survival": ("0.01", 0.01),
            "zooplankton_match_window": ("15.0 days", 15.0),
            "maturity_energy_threshold": ("0.5", 0.5),
            "spawning_temp_threshold": ("4.0 C", 4.0),
            "larval_duration_days": ("30", 30),
            "recruit_weight": ("0.5 g", 0.5),
            "recruit_length": ("3.0 cm", 3.0),
        },
    }
    for part, rows in tabulated.items():
        for name, (cell, value) in rows.items():
            assert getattr(getattr(smelt, part), name) == value, name
            row = next(
                line for line in text.splitlines() if line.startswith(f"| `{name}` |")
            )
            assert f"| {cell} |" in row, row
    assert smelt.predation.optimal_prey_length == 10.0
    assert smelt.predation.selectivity_sd == 0.5
    assert "`selectivity_sd = 0.5` (Baltic smelt default)" in text


def test_the_ibm_guide_runs_to_the_numbers_it_prints():
    from pypath.ibm.behavior import (
        MovementParams,
        adaptive_forage,
        calculate_movement_probabilities,
        should_migrate,
    )
    from pypath.ibm.bioenergetics import q10_temperature_factor
    from pypath.ibm.predation import PredationParams, size_selectivity
    from pypath.ibm.reproduction import larval_survival_probability

    page = docs_code.run(IBM_GUIDE)
    smelt = page["smelt_params"]

    # "a 50 g fish is 20 cm long", "46 cm at 1 kg"
    assert 5.5 * 50.0**0.333 == pytest.approx(20.0, abs=0.3)
    assert (1 / 0.006) ** (1 / 3) == pytest.approx(5.5, abs=0.01)
    assert page["pikeperch_bioenerg"].a_length * 1000.0**0.333 == pytest.approx(
        46, abs=0.2
    )
    # Q10: "2.1", "0.69", and 1 at the reference temperature
    assert q10_temperature_factor(20.0, 10.0, 2.1) == pytest.approx(2.1)
    assert q10_temperature_factor(5.0, 10.0, 2.1) == pytest.approx(0.69, abs=0.005)
    assert q10_temperature_factor(10.0, 10.0, 2.1) == 1.0

    # one fish: "24.8 22.8 15.6", and "eats 24.8 g, keeps 18.1 g ..., spends
    # 4.3 g on digestion and 0.05 g on metabolism, and turns the rest into
    # 2.8 g of growth"
    assert page["eaten"] == pytest.approx(24.8, abs=0.05)
    assert page["eaten"] == pytest.approx(page["max_consumption"])
    assert page["new_weight"] == pytest.approx(22.8, abs=0.05)
    assert page["length"] == pytest.approx(15.6, abs=0.05)
    budget = smelt.bioenerg
    ate = page["eaten"]
    kept = ate * (1 - budget.unassimilated_fraction)
    digestion = ate * budget.sda_fraction
    metabolism = budget.ra * 20.0**budget.rb * (1.0 / 12.0) * 365.0
    assert kept == pytest.approx(18.1, abs=0.05)
    assert digestion == pytest.approx(4.3, abs=0.05)
    assert metabolism == pytest.approx(0.05, abs=0.005)
    growth = (kept - digestion - metabolism) / budget.energy_density
    assert growth == pytest.approx(2.8, abs=0.05)
    assert page["new_weight"] == pytest.approx(20.0 + growth, rel=1e-9)
    # the batch: "[ 5.31 10.38 20.1 ]"
    np.testing.assert_allclose(page["new_weights"], [5.31, 10.38, 20.10], atol=0.006)

    # movement: "0 [0.71 0.29 0. 0.]", "1 [0.2 0.61 0.2 0.]"
    adjacency, equal, none = page["adjacency"], page["equal"], page["no_predators"]

    def move(patch, habitat=equal, predators=none, params=smelt.movement):
        return calculate_movement_probabilities(
            patch, adjacency, habitat, equal, predators, params
        )

    np.testing.assert_allclose(move(0), [0.71, 0.29, 0.0, 0.0], atol=0.005)
    np.testing.assert_allclose(move(1), [0.20, 0.61, 0.20, 0.0], atol=0.005)
    # "with three times the habitat quality in patch 2, a fish in patch 1
    # moves there with 0.28 and stays with 0.57"
    drawn = move(1, habitat=np.array([1.0, 1.0, 3.0, 1.0]))
    assert drawn[2] == pytest.approx(0.28, abs=0.005)
    assert drawn[1] == pytest.approx(0.57, abs=0.005)
    # "at 1 there is no inertia"
    restless = MovementParams(
        base_speed=1.0, habitat_weight=0.4, food_weight=0.4, predator_weight=0.2,
        migration_temp_threshold=4.0,
    )  # fmt: skip
    np.testing.assert_allclose(move(1, params=restless), [1 / 3, 1 / 3, 1 / 3, 0.0])
    # predator avoidance: "1.0", "0.5", "0.09" are 1 / (1 + density), and a
    # patch with predators draws fewer fish
    assert [round(1 / (1 + d), 2) for d in (0, 1, 10)] == [1.0, 0.5, 0.09]
    assert move(1, predators=np.array([0.0, 0.0, 10.0, 0.0]))[2] < move(1)[2]

    # the migration gate: "True: April, above 4 C", "False: July"
    assert should_migrate(6.0, 4, smelt.movement) is True
    assert should_migrate(6.0, 7, smelt.movement) is False
    assert should_migrate(4.0, 4, smelt.movement) is False  # "above", not at

    # foraging: "{3: 3.56, 4: 3.39, 6: 3.05}", profitabilities 3.5, 3.33, 3.0
    shares = {position + 1: amount for position, amount in page["shares"].items()}
    assert shares == pytest.approx({3: 3.56, 4: 3.39, 6: 3.05}, abs=0.005)
    foraging = page["foraging_params"]
    profit = foraging.energy_content / foraging.handling_time
    np.testing.assert_allclose(profit[[2, 3, 5]], [3.5, 3.33, 3.0], atol=0.005)
    # "A prey that is more plentiful gets a larger share in proportion."
    more = adaptive_forage(
        {2: 1.0, 3: 1.0, 5: 2.0}, 10.0, 40.0, foraging, cap_by_availability=False
    )
    assert more[5] / more[2] == pytest.approx(2 * 3.0 / 3.5)
    # "If a prey group runs out (availability cap), surplus is redistributed"
    capped = adaptive_forage({2: 1.0, 3: 5.0, 5: 20.0}, 10.0, 40.0, foraging)
    assert sum(capped.values()) == pytest.approx(10.0)
    assert all(capped[k] <= limit for k, limit in {2: 1.0, 3: 5.0, 5: 20.0}.items())

    # predation: selectivity 1 at the optimal length, less on either side
    predation = PredationParams(optimal_prey_length=10.0, selectivity_sd=0.5)
    assert size_selectivity(10.0, predation) == 1.0
    assert size_selectivity(5.0, predation) == pytest.approx(
        size_selectivity(20.0, predation)
    )
    assert size_selectivity(5.0, predation) < 1.0
    # reproduction: "1% survival at perfect match", less with a mismatch
    assert larval_survival_probability(120.0, 120.0, smelt.reproduction) == 0.01
    assert larval_survival_probability(
        105.0, 120.0, smelt.reproduction
    ) == pytest.approx(0.01 * np.exp(-0.5))


def test_an_ibm_group_is_stepped_once_a_month_by_rsim_run_and_more_often_on_a_grid():
    import copy

    from pypath import rpath, rsim_run, rsim_scenario
    from pypath.ibm.base import IBMGroup, IBMStepResult
    from pypath.spatial import EcospaceParams, create_1d_grid, rsim_run_spatial

    class Counting(IBMGroup):
        """An IBM that holds its biomass and notes every step it is given."""

        def __init__(self, group_index, n_groups, biomass):
            super().__init__(group_index, n_groups)
            self.biomass = biomass
            self.steps = []

        def initialize_from_ecosim(self, biomass, params, n_super_individuals=200):
            self.biomass = biomass

        def compute_step(
            self, prey_available, predation_pressure, env_forcing, dt, spatial_context=None
        ):  # fmt: skip
            self.steps.append(dt)
            return IBMStepResult(
                biomass=self.biomass,
                production=0.0,
                consumption_by_prey=np.zeros(self.n_groups),
                mortality_count=0.0,
                recruitment_count=0.0,
            )

        def get_aggregate_biomass(self):
            return self.biomass

        def get_consumption_by_prey(self):
            return np.zeros(self.n_groups)

    page = docs_code.run(PACKAGE / "docs" / "docs" / "examples" / "ibm.md")
    params = copy.deepcopy(page["params"])
    params.model = params.model.drop(columns=["Immigration", "Emigration"])
    two_years = range(1, 3)

    def made():
        scenario = rsim_scenario(rpath(params), params, years=two_years)
        group = Counting(3, scenario.params.NUM_GROUPS, scenario.start_state.Biomass[3])
        scenario.params.ibm_groups = {3: group}
        return scenario, group

    # the guide: "under rsim_run the IBM's compute_step() is called once a
    # month, with dt = 1/12, whatever the integration method"
    for method in ("RK4", "AB"):
        scenario, group = made()
        rsim_run(scenario, method=method)
        assert group.steps == [1.0 / 12.0] * 24, method

    # the guide and the spatial example: a run on a grid calls it at every
    # evaluation of the derivative, in every patch
    scenario, group = made()
    grid = create_1d_grid(n_patches=2)
    rows = scenario.params.NUM_GROUPS
    ecospace = EcospaceParams(
        grid=grid,
        habitat_preference=np.ones((rows, 2)),
        habitat_capacity=np.ones((rows, 2)),
        dispersal_rate=np.full(rows, 1.0),
        advection_enabled=np.zeros(rows, dtype=bool),
        gravity_strength=np.zeros(rows),
    )
    rsim_run_spatial(scenario, ecospace=ecospace, years=two_years)
    months, patches = 24, 2
    assert len(group.steps) >= 4 * months * patches
    assert len(group.steps) % (months * patches) == 0


# The guide's table of the three shipped examples: changes in all, of QQ, of
# DD and of biomass, and whether every living group ends below half.
# --- the pages that are not run: what they say is so --------------------------


def test_the_repository_readme_counts_the_parity_tables_as_their_matrix_does():
    """The README, the audit's report and the matrix once gave three counts."""
    import re
    from collections import Counter

    from pypath.io._ewe_parity import derive_table_support, status_from_flags

    readme = REPOSITORY / "README.md"
    if not readme.is_file():
        pytest.skip("the repository's README is not in this tree")
    said = re.search(
        r"Of the (\d+) EwE database tables in scope: \*\*(\d+) implemented\*\*, "
        r"\*\*(\d+) partial\*\*, \*\*(\d+) missing\*\*",
        readme.read_text(encoding="utf-8"),
    )
    assert said, "the README no longer gives the parity counts in this form"
    support = derive_table_support()
    counted = Counter(status_from_flags(flags, name) for name, flags in support.items())
    assert [int(n) for n in said.groups()] == [
        len(support),
        counted["implemented"],
        counted["partial"],
        counted["missing"],
    ]


def test_the_example_folder_is_what_its_readme_says():
    import copy
    import warnings

    from pypath.core.ecopath import rpath
    from pypath.core.ecosim import rsim_run, rsim_scenario
    from pypath.core.params import read_rpath_params

    folder = PACKAGE / "example_model_data"
    said = (folder / "README.md").read_text(encoding="utf-8")
    prose = " ".join(said.split())  # however its lines are wrapped
    params = read_rpath_params(
        folder / "model.csv",
        folder / "diet.csv",
        stanza_group_file=folder / "stanza_groups.csv",
        stanza_file=folder / "stanza_individual.csv",
    )
    model = rpath(params)
    assert (model.NUM_GROUPS, model.NUM_LIVING) == (12, 10) and "# 12 10" in said
    # the table of groups, in the model's order
    rows = [line.split("|")[2].strip() for line in said.splitlines() if "| " in line]
    assert [name for name in rows if name in set(model.Group)] == list(model.Group)
    living = slice(0, model.NUM_LIVING)
    biomass, pb, qb = (
        np.asarray(getattr(model, name), dtype=float)[living]
        for name in ("Biomass", "PB", "QB")
    )
    diet = params.diet.set_index("Group").drop(index="Import")
    assert int((diet.fillna(0).to_numpy() > 0).sum()) == 35 and "35 links" in said
    assert f"{biomass.sum():.2f}" == "44.85" and "44.85" in said
    assert f"{(biomass * pb).sum():.2f}" == "3371.68" and "3371.68" in said
    assert f"{(biomass * qb).sum():.2f}" == "740.80" and "740.80" in said
    # no fishery, no detritus fate
    assert model.NUM_GEARS == 0
    assert params.model[["Detritus", "Discards"]].isna().all().all()
    # every EE is entered and kept; the diet gives the small pelagics another
    entered = params.model["EE"].to_numpy(dtype=float)[living]
    assert np.isfinite(entered).all()
    np.testing.assert_allclose(np.asarray(model.EE, dtype=float)[living], entered)
    free = copy.deepcopy(params)
    free.model["EE"] = np.nan
    worked_out = dict(zip(model.Group, np.asarray(rpath(free).EE, dtype=float)))
    assert f"{worked_out['Small pelagics (juv)']:.2f}" == "2.33" and "2.33" in said
    assert f"{worked_out['Small pelagics (adult)']:.2f}" == "2.08" and "2.08" in said
    # the stanza rows against the entered biomass, and who says so
    scenario = rsim_scenario(model, params, years=range(1, 4))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = rsim_run(scenario)
    stanza = [str(w.message) for w in caught if "age structure" in str(w.message)]
    assert len(stanza) == 1 and "Small pelagics (juv) 0.5 -> 0.08394" in stanza[0]
    assert "0.5 t/km² and the age structure gives 0.084; `rsim_run()` warns" in prose
    # three years on
    meio = list(scenario.params.spname).index("Meiobenthos")
    assert output.out_Biomass[-1, meio] < 0.01 * output.out_Biomass[0, meio]
    assert "Meiobenthos falls under a hundredth of its biomass within" in prose


def test_the_analysis_page_ranks_scenarios_by_figures_the_evaluator_has():
    """Its fragment, on the spatial example's model and grid.

    The fragment once gave half its weight to the total catch, a figure a run
    on a grid does not have.
    """
    from pypath import rsim_scenario

    spatial = docs_code.run(PACKAGE / "docs" / "docs" / "examples" / "spatial.md")
    names = {
        "base_scenario": rsim_scenario(
            spatial["model"], spatial["params"], years=range(1, 31)
        ),
        "ecospace": spatial["ecospace"],
    }
    (block,) = docs_code.blocks_of(PACKAGE / "docs" / "docs" / "api" / "analysis.md")
    exec(compile(block.code, "analysis.md", "exec"), names)
    ranked = names["ranked"]
    assert len(ranked) == 9 and all(score.feasible for score in ranked)
    asked = [objective.name for objective in names["optimizer"].objectives]
    assert asked == ["mean_biomass", "collapse_risk"]
    for score in ranked:
        assert all(np.isfinite(score.objectives[name]) for name in asked)
    scores = [score.aggregate_score for score in ranked]
    assert scores == sorted(scores, reverse=True)
    # less effort leaves more biomass, and at the effort the model was balanced
    # with, nothing moves and the vulnerabilities do not matter
    effort = [score.controls["effort_scale"] for score in ranked]
    assert effort == [0.8] * 3 + [1.0] * 3 + [1.2] * 3
    assert scores[3] == pytest.approx(scores[5], rel=1e-9) and scores[2] > scores[3]


SHIPPED = {
    "Central_Baltic": (145, 46, 98, 1, 20, True),
    "Curonian_Lagoon": (80, 15, 64, 1, 18, True),
    "Lithuanian_Coast": (302, 17, 281, 4, 43, False),
}


@pytest.mark.parametrize("name", list(SHIPPED))
def test_the_autofix_guide_says_what_the_repair_does_to_a_shipped_example(name):
    import copy

    from pypath import rpath, rsim_run
    from pypath.core.autofix import autofix_parameters
    from pypath.examples import example_ecosim_scenario, load_example_model

    changes, of_qq, of_dd, of_biomass, n_living, all_below_half = SHIPPED[name]
    model = rpath(load_example_model(name))
    scenario = example_ecosim_scenario(name, years=range(1, 11))
    living = slice(1, scenario.params.NUM_LIVING + 1)
    assert scenario.params.NUM_LIVING == n_living

    def left_after(*changed_arrays):
        """End over start of each living group, with these arrays repaired."""
        run = copy.deepcopy(scenario)
        for array in changed_arrays:
            setattr(run.params, array, getattr(fixed, array).copy())
        biomass = rsim_run(run).out_Biomass
        return biomass[-1, living] / biomass[0, living]

    fixed, result = autofix_parameters(model, scenario.params)
    before = scenario.params
    assert len(result.fixes_applied) == changes
    assert int((fixed.QQ != before.QQ).sum()) == of_qq
    assert int((fixed.DD != before.DD).sum()) == of_dd == len(before.DD)
    assert int((fixed.B_BaseRef != before.B_BaseRef).sum()) == of_biomass
    assert (fixed.VV == before.VV).all()

    untouched = left_after()
    assert 0.99 < untouched.min() and untouched.max() < 1.01
    # "every living group of two of them, and more than half of the third's"
    repaired = left_after("QQ", "DD", "B_BaseRef")
    assert (repaired < 0.5).all() == all_below_half
    assert (repaired < 0.5).mean() > 0.5
    # "The cap on QQ alone gives the same collapse"
    flows_only = left_after("QQ")
    assert ((flows_only < 0.5) == (repaired < 0.5)).all()
    # "The DD reset alone leaves these runs where they were"
    np.testing.assert_allclose(left_after("DD"), untouched, rtol=1e-6)
    # "The raised biomass alone moves the groups it touches"
    biomass_only = left_after("B_BaseRef")
    moved = (biomass_only < 0.99) | (biomass_only > 1.01)
    assert moved.sum() == {"Lithuanian_Coast": 8}.get(name, 1)
    if name == "Central_Baltic":
        assert biomass_only.min() == pytest.approx(0.51, abs=0.02)
    if name == "Curonian_Lagoon":
        assert biomass_only.min() == pytest.approx(0.80, abs=0.02)


def test_the_repair_cannot_mend_an_ee_above_one_and_says_so():
    """The guide: "listed in result.warnings, result.success is then False"."""
    import copy

    from pypath.core.autofix import autofix_parameters

    page = docs_code.run(PACKAGE / "docs" / "docs" / "getting-started.md")
    params = page["scenario"].params
    _, result = autofix_parameters(page["model"], params)
    assert result.success is True and result.warnings == []
    model = copy.deepcopy(page["model"])
    model.EE[1] = 1.01
    _, result = autofix_parameters(model, params)
    assert result.success is False
    assert len(result.warnings) == 1 and "Zooplankton" in result.warnings[0]


def test_the_autofix_guide_says_what_the_tests_below_check():
    """The tests below quote the guide: the words quoted are in it."""
    text = (PACKAGE / "docs" / "docs" / "guides" / "autofix.md").read_text(
        encoding="utf-8"
    )
    for words in (
        "`VV` above 5 is set to 5 | above 3, to 3 |",
        "between 0 and 0.001 is raised to 0.001 | the same |",
        "`QQ` above 3 is set to 3 | above 2, to 2 |",
        "`DD` above 5 is set to 2, and below 0.5 to 1;",
        "| `ee_too_high` | Ecotrophic efficiency above 1:",
        "| `incomplete_diet` | A consumer's diet sums to less than 0.9",
        "| `low_biomass` | A group's balanced biomass is below 0.001 |",
        "| `high_vulnerability` | A link's vulnerability (`VV`) is above 10:",
        "| `unrealistic_qb_pb` | Q/B over P/B is outside 2 to 20,",
        "| `high_qq` | A link's `QQ` is above 5.",
    ):
        assert words in text, words


def _planted(page, **values):
    """The tutorial's scenario parameters, with values planted on link 1."""
    import copy

    params = copy.deepcopy(page["scenario"].params)
    for name, value in values.items():
        getattr(params, name)[1] = value
    return params


@pytest.mark.parametrize(
    "planted, expected, aggressive",
    [
        ({"VV": 5.5}, {"VV": 5.0}, False),  # "VV above 5 is set to 5"
        ({"VV": 4.9}, {"VV": 4.9}, False),
        ({"VV": 3.5}, {"VV": 3.0}, True),  # "above 3, to 3"
        ({"QQ": 3.5}, {"QQ": 3.0}, False),  # "QQ above 3 is set to 3"
        ({"QQ": 2.9}, {"QQ": 2.9}, False),
        ({"QQ": 2.5}, {"QQ": 2.0}, True),  # "above 2, to 2"
        ({"DD": 5.5}, {"DD": 2.0}, False),  # "DD above 5 is set to 2"
        ({"DD": 5.5}, {"DD": 2.0}, True),  # "the same"
        ({"DD": 4.9}, {"DD": 4.9}, False),
        ({"DD": 0.4}, {"DD": 1.0}, False),  # "and below 0.5 to 1"
        ({"DD": 0.6}, {"DD": 0.6}, False),
        ({"B_BaseRef": 0.0005}, {"B_BaseRef": 0.001}, False),  # "raised to 0.001"
        ({"B_BaseRef": 0.0005}, {"B_BaseRef": 0.001}, True),  # "the same"
        ({"B_BaseRef": 0.002}, {"B_BaseRef": 0.002}, False),
    ],
)
def test_the_repair_does_what_the_autofix_guide_tabulates(
    planted, expected, aggressive
):
    from pypath.core.autofix import autofix_parameters

    page = docs_code.run(PACKAGE / "docs" / "docs" / "getting-started.md")
    params = _planted(page, **planted)
    fixed, _ = autofix_parameters(page["model"], params, aggressive=aggressive)
    for name, value in expected.items():
        assert getattr(fixed, name)[1] == value


@pytest.mark.parametrize(
    "planted, found",
    [
        ({"VV": 10.5}, "high_vulnerability"),  # "VV is above 10"
        ({"VV": 9.5}, None),
        ({"QQ": 5.5}, "high_qq"),  # "QQ is above 5"
        ({"QQ": 4.5}, None),
        ({"B_BaseRef": 0.0009}, "low_biomass"),  # "below 0.001"
        ({"B_BaseRef": 0.0011}, None),
    ],
)
def test_the_diagnosis_finds_what_the_autofix_guide_tabulates(planted, found):
    from pypath.core.autofix import diagnose_crash_causes

    page = docs_code.run(PACKAGE / "docs" / "docs" / "getting-started.md")
    params = _planted(page)
    params.QQ[:] = 1.0  # the tutorial's own flows are above 5
    for name, value in planted.items():
        getattr(params, name)[1] = value
    report = diagnose_crash_causes(page["model"], params)
    kinds = {issue["type"] for group in report.values() for issue in group}
    assert kinds == ({found} if found else set())


@pytest.mark.parametrize(
    "change, found",
    [
        (lambda m: m.EE.__setitem__(1, 1.01), "ee_too_high"),  # "EE above 1"
        (lambda m: m.EE.__setitem__(1, 0.99), None),
        # Zooplankton has P/B 50: Q/B over P/B outside 2 to 20
        (lambda m: m.QB.__setitem__(1, 95.0), "unrealistic_qb_pb"),
        (lambda m: m.QB.__setitem__(1, 105.0), None),
        (lambda m: m.QB.__setitem__(1, 1005.0), "unrealistic_qb_pb"),
        (lambda m: m.QB.__setitem__(1, 995.0), None),
        # Small Fish eats only Zooplankton: its diet sums to what is set here
        (lambda m: m.DC.__setitem__((1, 2), 0.89), "incomplete_diet"),
        (lambda m: m.DC.__setitem__((1, 2), 0.91), None),
    ],
)
def test_the_diagnosis_reads_the_model_as_the_autofix_guide_says(change, found):
    import copy

    from pypath.core.autofix import diagnose_crash_causes

    page = docs_code.run(PACKAGE / "docs" / "docs" / "getting-started.md")
    model = copy.deepcopy(page["model"])
    change(model)
    params = copy.deepcopy(page["scenario"].params)
    params.QQ[:] = 1.0  # the tutorial's own flows are above 5
    report = diagnose_crash_causes(model, params)
    kinds = {i["type"] for group in report.values() for i in group}
    assert kinds == ({found} if found else set())


# --- the reader of the pages, on texts made for it ---------------------------

PAGE = """\
# A page

```python
from pypath import rpath
```

!!! note
    <!-- not run: needs a file of yours -->

    ```python
    model = rpath(params, "there")
    ```

<!-- some other remark -->

```python
print("run")
```

<!-- not run -->
```python
1 / 0
```
"""


def test_a_page_is_read_into_its_blocks_and_their_marks():
    blocks = docs_code.markdown_blocks(PAGE)
    assert [b.number for b in blocks] == [1, 2, 3, 4]
    assert [b.line for b in blocks] == [3, 10, 16, 21]
    assert blocks[1].code == 'model = rpath(params, "there")'
    assert [b.not_run for b in blocks] == [None, "needs a file of yours", None, ""]
    assert docs_code.python_fences(PAGE) == 4


def test_what_a_page_writes_in_its_folder_is_found(tmp_path):
    page = tmp_path / "page.md"
    page.write_text(
        "```python\n"
        "from pathlib import Path\n"
        "\n"
        'Path("mine.csv").write_text("x")\n'
        'Path("kept").mkdir()\n'
        'Path("kept", "more.csv").write_text("y")\n'
        "```\n",
        encoding="utf-8",
    )

    assert docs_code.left_behind(page) == ["kept/more.csv", "mine.csv"]


def test_the_functions_a_page_names_are_found_in_its_prose_only():
    page = (
        "Call `rsim_run()`, or `EcospaceParams.from_layers(layers)` with\n"
        "`dB/dt = floor(x)`; `NUM_GROUPS` is not a call.\n\n"
        "```python\nnot_this_one()\n```\n\n~~~text\nnor_this()\n~~~\n"
    )
    assert docs_code.named_functions(page) == [
        "rsim_run",
        "EcospaceParams.from_layers",
        "floor",
    ]
    library = docs_code.library_names()
    assert {"rsim_run", "from_layers", "EcospaceParams"} <= library
    assert "not_this_one" not in library and "floor" not in library


@pytest.mark.parametrize(
    "fence", ["```py", "``` python", "```{.python}", "~~~python", "```Python"]
)
def test_a_fence_spelled_another_way_is_counted_and_not_read(fence):
    text = f"{fence}\nx = 1\n```\n"
    assert docs_code.python_fences(text) == 1
    assert docs_code.markdown_blocks(text) == []


def _problems(code):
    return docs_code.problems([docs_code.Block(number=1, line=0, code=code)])


def test_a_notebook_cell_says_in_its_first_line_why_it_is_not_run():
    import json

    notebook = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": ["# not run: needs the network\n", "import this\n"],
                },
                {"cell_type": "markdown", "source": "# not run: words, not code"},
                {"cell_type": "code", "source": "%matplotlib inline\nx = 1\n"},
                {"cell_type": "code", "source": "x = 2  # not run: no first line"},
                {"cell_type": "code", "source": "# not run\nx = 3"},
            ]
        }
    )
    blocks = docs_code.notebook_blocks(notebook)
    assert [block.number for block in blocks] == [1, 2, 3, 4]
    assert [block.not_run for block in blocks] == [
        "needs the network",
        None,
        None,
        "",  # marked, and says nothing: the ledger test refuses it
    ]
    assert blocks[1].code == "\nx = 1"


def test_code_that_fits_has_no_problems():
    code = (
        "import numpy as np\n"
        "from pypath import create_rpath_params, rpath\n"
        "from pypath.core import ecosim\n"
        "import pypath.core.adjustments as adjust\n"
        "params = create_rpath_params(groups=['A', 'D'], types=[1, 2])\n"
        "model = rpath(params)\n"
        "scenario = ecosim.rsim_scenario(model, params, years=range(1, 3))\n"
        "adjust.adjust_fishing(scenario, 'ForcedFRate', 'A', 1, value=0.1)\n"
        "ecosim.rsim_run(...)\n"
        "np.zeros(3, nothing=1)\n"  # not pypath's: not judged
    )
    assert _problems(code) == []


@pytest.mark.parametrize(
    "code, says",
    [
        ("from pypath import rpath_no_such", "no 'rpath_no_such' to import"),
        ("from pypath.no_such_module import x", "pypath.no_such_module"),
        ("import pypath.no_such_module", "pypath.no_such_module"),
        (
            "from pypath import adjust_fishing\n"
            "adjust_fishing(s, group='A', value=2.0, years=range(3))",
            "years",
        ),
        ("from pypath import rpath\nrpath()", "missing a required argument"),
        ("from pypath import rpath\nrpath(1, 2, 3, 4, 5, 6)", "too many"),
        ("import pypath\npypath.rsim_runn(1)", "pypath.rsim_runn does not exist"),
        (
            "from pypath.core import ecosim\nx = ecosim.NO_SUCH_SWITCH",
            "ecosim.NO_SUCH_SWITCH does not exist",
        ),
        ("model = rpath(params", "not Python"),
    ],
)
def test_what_does_not_fit_the_library_is_named(code, says):
    found = _problems(code)
    assert len(found) == 1 and says in found[0], found


def test_a_name_the_page_gives_another_meaning_is_not_judged():
    code = (
        "from pypath import rpath\n"
        "rpath = lambda *a, **k: None\n"
        "rpath(1, 2, 3, 4, 5, 6, nothing=1)\n"
    )
    assert _problems(code) == []


def test_an_import_serves_the_blocks_after_it():
    blocks = [
        docs_code.Block(number=1, line=0, code="from pypath import rpath"),
        docs_code.Block(number=2, line=0, code="rpath(params, no_such=1)"),
    ]
    found = docs_code.problems(blocks)
    assert len(found) == 1 and found[0].startswith("block 2") and "no_such" in found[0]


def test_a_page_runs_once_in_a_folder_of_its_own_and_names_the_block_that_fails(
    tmp_path,
):
    good = tmp_path / "good.md"
    good.write_text(
        "```python\nfrom pathlib import Path\nPath('made.txt').write_text('x')\n"
        "count = globals().get('count', 0) + 1\n```\n\n"
        "<!-- not run: it would fail -->\n```python\n1 / 0\n```\n\n"
        "```python\nhere = Path.cwd()\n```\n",
        encoding="utf-8",
    )
    names = docs_code.run(good)
    assert names["count"] == 1 and docs_code.run(good) is names
    assert names["here"] != Path.cwd() and (names["here"] / "made.txt").is_file()
    assert not (Path.cwd() / "made.txt").exists()

    bad = tmp_path / "bad.md"
    bad.write_text("```python\nx = 1\n```\n\n```python\nx / 0\n```\n", encoding="utf-8")
    for _ in range(2):
        with pytest.raises(AssertionError, match=r"bad\.md, block 2 \(line 5\)"):
            docs_code.run(bad)


def test_a_block_that_reaches_for_the_network_fails_and_says_what_to_do(tmp_path):
    page = tmp_path / "net.md"
    page.write_text(
        "```python\nimport socket\nsocket.getaddrinfo('example.org', 443)\n```\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="not run"):
        docs_code.run(page)
    import socket

    assert socket.getaddrinfo is docs_code._real_getaddrinfo
