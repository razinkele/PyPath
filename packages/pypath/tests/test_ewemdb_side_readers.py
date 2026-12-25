"""The readers of a database's side tables, on the columns EwE writes.

Ecotracer, fleet dynamics, protected areas and mediation each had a reader
that was only ever run on tables made up for its tests. The databases here
are bundles of CSV tables with EwE's own column names, and with group and
fleet ids that are not 1, 2, 3: an id is a key, not a position.
"""

import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

from pypath.core.mediation import (
    MediationCollection,
    MediationLink,
    MediationShape,
    make_positive_shape,
    make_ushape,
)
from pypath.examples import list_example_models, load_example_model
from pypath.io.ewe_writer import export_model_to_ewe
from pypath.io.ewemdb import (
    EwEDatabaseError,
    read_ecotracer,
    read_ewe_samples,
    read_fleet_dynamics,
    read_mediation,
    read_mpa_config,
)
from pypath.spatial.mpa import MPAConfig, MPAZone

# Three groups: by Sequence they are Algae, Zooplankton, Detritus
GROUPS = {
    "GroupID": [20, 10, 30],
    "GroupName": ["Zooplankton", "Algae", "Detritus"],
    "Sequence": [2, 1, 3],
    "Type": [0, 1, 2],
}


def _database(tmp_path, **tables):
    """A database with the given tables (EcopathGroup unless given)."""
    path = tmp_path / "model.ewecsv.zip"
    tables = {"EcopathGroup": GROUPS, **tables}
    with zipfile.ZipFile(path, "w") as archive:
        for name, table in tables.items():
            archive.writestr(f"{name}.csv", pd.DataFrame(table).to_csv(index=False))
    return str(path)


# --- Ecotracer ----------------------------------------------------------------

TRACER_SCENARIOS = {
    "ScenarioID": [4, 7],
    "ScenarioName": ["Caesium", "Mercury"],
    "Czero": [0.5, 0.0],
    "Cinflow": [0.1, 0.0],
    "Coutflow": [0.0, 0.0],
    "Cdecay": [0.05, 0.2],
}
TRACER_GROUPS = {
    "ScenarioID": [4, 4, 7],
    "EcopathGroupID": [30, 20, 10],
    "Czero": [7.0, 2.0, 9.0],
    "Cimmig": [0.0, 0.3, 0.0],
    "Cenv": [0.0, 0.4, 0.0],
    "Cdecay": [0.05, 0.6, 0.2],
    "CassimProp": [1.0, 0.8, 0.5],
    "CmetabolismRate": [0.0, 0.01, 0.0],
}


def test_a_tracer_row_goes_to_the_group_its_id_names(tmp_path):
    """The row was placed at "id minus one": for ids 20 and 30 in a model
    of three groups that is nowhere, and the row was dropped."""
    path = _database(
        tmp_path,
        EcotracerScenario=TRACER_SCENARIOS,
        EcotracerScenarioGroup=TRACER_GROUPS,
    )

    params = read_ecotracer(path, n_groups=3)

    np.testing.assert_allclose(params.czero, [0.5, 2.0, 7.0])  # Algae, Zoo, Det
    np.testing.assert_allclose(params.cenv, [0.0, 0.4, 0.0])
    np.testing.assert_allclose(params.cassim, [1.0, 0.8, 1.0])
    np.testing.assert_allclose(params.cmetab, [0.0, 0.01, 0.0])


def test_the_tracer_scenario_asked_for_is_read(tmp_path):
    """Every scenario's group rows were laid over one another."""
    path = _database(
        tmp_path,
        EcotracerScenario=TRACER_SCENARIOS,
        EcotracerScenarioGroup=TRACER_GROUPS,
    )

    mercury = read_ecotracer(path, n_groups=3, scenario=7)

    np.testing.assert_allclose(mercury.czero, [9.0, 0.0, 0.0])
    np.testing.assert_allclose(mercury.cdecay, [0.2, 0.2, 0.2])
    np.testing.assert_allclose(mercury.cassim, [0.5, 1.0, 1.0])


def test_a_tracer_scenario_the_database_does_not_have_is_an_error(tmp_path):
    path = _database(
        tmp_path,
        EcotracerScenario=TRACER_SCENARIOS,
        EcotracerScenarioGroup=TRACER_GROUPS,
    )

    with pytest.raises(EwEDatabaseError, match="scenario 5.*4, 7"):
        read_ecotracer(path, n_groups=3, scenario=5)


def test_a_database_without_tracer_tables_gives_the_defaults(tmp_path):
    params = read_ecotracer(_database(tmp_path), n_groups=3)

    np.testing.assert_array_equal(params.czero, 0.0)
    np.testing.assert_array_equal(params.cassim, 1.0)


def test_a_database_that_cannot_be_read_is_not_a_model_without_tracer(tmp_path):
    """It gave the defaults: a missing file read as "no tracer anywhere"."""
    with pytest.raises((EwEDatabaseError, FileNotFoundError)):
        read_ecotracer(str(tmp_path / "missing.eweaccdb"), n_groups=3)


def test_a_tracer_row_of_a_group_the_model_does_not_have_is_reported(tmp_path, caplog):
    rows = {**TRACER_GROUPS, "EcopathGroupID": [30, 99, 10]}
    path = _database(
        tmp_path, EcotracerScenario=TRACER_SCENARIOS, EcotracerScenarioGroup=rows
    )

    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        params = read_ecotracer(path, n_groups=3)

    np.testing.assert_allclose(params.czero, [0.5, 0.5, 7.0])
    assert "99" in caplog.text and "Ecotracer" in caplog.text


# --- fleet dynamics -----------------------------------------------------------

# Two fleets, Trawl then Gillnet; their ids are 5 and 3. A fleet's costs are
# what EwE stores: percentages of the value it lands
FLEETS = {
    "FleetID": [5, 3],
    "FleetName": ["Trawl", "Gillnet"],
    "Sequence": [1, 2],
    "FixedCost": [10.0, 0.0],
    "VariableCost": [40.0, 30.0],
    "SailingCost": [20.0, 5.0],
}
# The Trawl lands and discards Zooplankton (id 20); the Gillnet lands it too,
# and lands Detritus (id 30)
CATCHES = {
    "GroupID": [20, 20, 30],
    "FleetID": [5, 3, 3],
    "Landing": [1.0, 0.5, 0.2],
    "Discards": [0.4, 0.1, 0.0],
    "DiscardMortality": [1.0, 1.0, 1.0],
    "Price": [2.0, 3.5, 0.7],
}
SCENARIO_FLEETS = {
    "ScenarioID": [1, 1, 2, 2],
    "EcopathFleetID": [5, 3, 5, 3],
    "FleetID": [1, 2, 3, 4],
    "FishRateShapeID": [0, 0, 0, 0],
    "Epower": [3.0, 3.0, 3.0, 3.0],
    "PCapBase": [0.5, 0.5, 0.5, 0.5],
    "CapDepreciate": [0.06, 0.07, 0.5, 0.5],
    "CapBaseGrowth": [0.2, 0.3, 0.9, 0.9],
}
# What EwE keeps of quotas: each fleet's share of a group's quota
QUOTAS = {
    "ScenarioID": [1, 1],
    "EcosimGroupID": [2, 2],
    "FleetID": [5, 3],
    "Quota": [0.0, 0.0],
    "Fweight": [0.0, 0.0],
    "QuotaShare": [0.7, 0.3],
}
# The fishing links of a scenario of this model, as RsimParams holds them.
# Index 0 is not a link. A link takes a group (its place: 2 is Zooplankton)
# through a gear (the fleet's place after the three groups: 4 is the Trawl)
LINKS = {
    "FishFrom": [0, 2, 2, 2, 2, 3],
    "FishThrough": [0, 4, 4, 5, 5, 5],
    "FishTo": [0, 0, 3, 0, 0, 0],  # 3: discards that go to Detritus
    "FishDiscard": [False, False, True, False, True, False],
}


def _fleet_dynamics(path, links=None, **more):
    links = LINKS if links is None else links
    return read_fleet_dynamics(
        path,
        n_fleets=2,
        n_links=len(links["FishFrom"]),
        n_groups=3,
        fleet_ids=[5, 3],
        fishing_links=links,
        **more,
    )


def test_a_landing_gets_the_price_of_its_group_in_its_fleet(tmp_path):
    """A price was looked up by the group's place as if it were its id, in
    the first fleet that sells the group, and given to discards as well."""
    path = _database(tmp_path, EcopathFleet=FLEETS, EcopathCatch=CATCHES)

    params = _fleet_dynamics(path)

    np.testing.assert_allclose(params.price, [0.0, 2.0, 0.0, 3.5, 0.0, 0.7])


def test_without_the_discard_marks_a_link_to_outside_is_a_landing(tmp_path):
    path = _database(tmp_path, EcopathFleet=FLEETS, EcopathCatch=CATCHES)
    links = {k: v for k, v in LINKS.items() if k != "FishDiscard"}

    params = _fleet_dynamics(path, links)

    np.testing.assert_allclose(params.price, [0.0, 2.0, 0.0, 3.5, 3.5, 0.7])


def test_links_that_do_not_say_where_the_catch_goes_are_refused(tmp_path):
    path = _database(tmp_path, EcopathFleet=FLEETS, EcopathCatch=CATCHES)
    links = {k: LINKS[k] for k in ("FishFrom", "FishThrough")}

    with pytest.raises(ValueError, match="FishDiscard"):
        _fleet_dynamics(path, links)


def test_a_cost_is_a_share_of_the_value_the_fleet_lands(tmp_path):
    """EwE stores a fleet's costs as percentages of the value of its landings
    (cEcoPathModel: cost = value * CostPct / 100). They were read as money:
    80 against a catch worth 2, and no fleet could ever make a profit."""
    path = _database(tmp_path, EcopathFleet=FLEETS, EcopathCatch=CATCHES)

    params = _fleet_dynamics(path)

    # EwE counts the landings of living groups: not the Gillnet's Detritus
    value = np.array([1.0 * 2.0, 0.5 * 3.5])
    np.testing.assert_allclose(params.fixed_cost, value * [0.10, 0.0])  # a year
    np.testing.assert_allclose(params.variable_cost, value * [0.40, 0.30] / 12)
    np.testing.assert_allclose(params.sailing_cost, value * [0.20, 0.05] / 12)
    # A month at the base effort, as fleet_dynamics_step counts it, costs the
    # fleet that share of a month's landings
    month = params.fixed_cost / 12 + params.variable_cost + params.sailing_cost
    np.testing.assert_allclose(month, value / 12 * [0.70, 0.35])


def test_the_capacity_rates_are_those_of_one_scenario(tmp_path):
    """Every scenario's rows were laid over one another: the last one won."""
    path = _database(
        tmp_path,
        EcopathFleet=FLEETS,
        EcosimScenarioFleet=SCENARIO_FLEETS,
        EcosimScenarioQuota=QUOTAS,
    )

    params = _fleet_dynamics(path)

    np.testing.assert_allclose(params.cap_depreciate, [0.06, 0.07])
    np.testing.assert_allclose(params.cap_base_growth, [0.2, 0.3])
    # EwE's Epower is the power of income in its own effort response, not
    # the power of capacity that eff_power is; and EwE stores quota shares,
    # not catches
    np.testing.assert_allclose(params.eff_power, [1.0, 1.0])
    assert params.tac is None


def test_the_capacity_rates_of_the_scenario_asked_for_are_read(tmp_path):
    path = _database(tmp_path, EcopathFleet=FLEETS, EcosimScenarioFleet=SCENARIO_FLEETS)

    params = _fleet_dynamics(path, scenario=2)

    np.testing.assert_allclose(params.cap_depreciate, [0.5, 0.5])
    np.testing.assert_allclose(params.cap_base_growth, [0.9, 0.9])


def test_a_database_that_cannot_be_read_is_not_a_fishery_without_costs(tmp_path):
    with pytest.raises((EwEDatabaseError, FileNotFoundError)):
        _fleet_dynamics(str(tmp_path / "missing.eweaccdb"))


# --- mediation ----------------------------------------------------------------

# EwE's tables: a function's points are one string, its mediators and their
# weights are apart from the links it is applied to, and the same table
# holds the response functions of capacity drivers (ShapeType 99)
EWE_SHAPES = {"ShapeID": [74, 900], "ShapeType": [99, 10], "IsSeasonal": [0, 0]}
EWE_MEDIATION_SHAPES = {
    "ShapeID": [74, 900],
    "zScale": ["1 1 1", "0.5 1.0 1.5"],
    "Title": ["Environmental response 1", "Shelter"],
    "IMedBase": [400, 400],
    "FunctionType": [0, 0],
    "XAxisMin": [0, 0],
    "XAxisMax": [1, 1],
    "FunctionParams": ["", ""],
}
EWE_MEDIATORS = {
    "ScenarioID": [16, 16],
    "ShapeID": [900, 900],
    "GroupID": [497, 504],
    "MedWeights": [1.0, 0.5],
}


def test_ewe_mediation_functions_are_refused_not_flattened(tmp_path):
    """A function of EwE has several weighted mediators and 1200 points; a
    MediationCollection has one mediator a link and a few points. The reader
    looked for columns of its own and died on a KeyError."""
    path = _database(
        tmp_path,
        EcosimShape=EWE_SHAPES,
        EcosimShapeMediation=EWE_MEDIATION_SHAPES,
        EcosimScenarioshapeMedWeightsGroup=EWE_MEDIATORS,
        EcosimScenarioPredPreyShape={
            "ScenarioID": [16],
            "PredID": [496],
            "PreyID": [511],
            "ShapeID": [900],
            "FunctionType": [1],
        },
    )

    with pytest.raises(EwEDatabaseError, match="ecosim_scenario_from_ewemdb"):
        read_mediation(path)


def test_an_ewe_database_that_applies_no_mediation_has_none(tmp_path):
    """The response functions of capacity drivers came back as mediation
    shapes, flat at 1."""
    path = _database(
        tmp_path,
        EcosimShape=EWE_SHAPES,
        EcosimShapeMediation=EWE_MEDIATION_SHAPES,
        EcosimScenarioPredPreyShape={
            "ScenarioID": [15],
            "PredID": [488],
            "PreyID": [488],
            "ShapeID": [398],  # a forcing function, not a mediation shape
            "FunctionType": [6],
        },
    )

    collection = read_mediation(path)

    assert collection.shapes == []
    assert collection.links == []


def _export_with_mediation(tmp_path, collection):
    params = load_example_model(list_example_models()[0].name)
    path = tmp_path / "model.ewecsv.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        export_model_to_ewe(params, str(path), backend="csv", mediation=collection)
    return str(path)


def test_a_mediation_collection_is_read_back_as_it_was_exported(tmp_path):
    """The group a landing link is about came back as its mediator."""
    collection = MediationCollection(
        shapes=[
            make_positive_shape(shape_id=3, name="shelter", n_points=5),
            make_ushape(shape_id=8, name="crowding"),
        ],
        links=[
            MediationLink(
                shape_id=3, mediator_idx=0, prey_idx=1, pred_idx=2, weight=0.5
            ),
            MediationLink(shape_id=8, mediator_idx=2, fleet_idx=1),
            MediationLink(
                shape_id=3,
                mediator_idx=1,
                landing_group_idx=2,
                landing_fleet_idx=0,
                weight=2.0,
            ),
        ],
    )

    back = read_mediation(_export_with_mediation(tmp_path, collection))

    assert [(s.shape_id, s.name) for s in back.shapes] == [
        (3, "shelter"),
        (8, "crowding"),
    ]
    for ours, theirs in zip(collection.shapes, back.shapes):
        np.testing.assert_allclose(theirs.x_points, ours.x_points)
        np.testing.assert_allclose(theirs.y_points, ours.y_points)
    assert back.links == collection.links


def test_a_shape_the_tables_cannot_hold_is_not_cut_to_fit(tmp_path):
    """A shape is written as up to nine values at even steps from 0 to 2.
    One with twelve points lost three; one on other x values moved."""
    x = np.linspace(0.0, 3.0, 12)
    shape = MediationShape(shape_id=1, name="fine", x_points=x, y_points=1.0 + x)

    with pytest.raises(ValueError, match="nine"):
        _export_with_mediation(tmp_path, MediationCollection([shape], []))


def test_a_database_that_cannot_be_read_is_not_one_without_mediation(tmp_path):
    with pytest.raises((EwEDatabaseError, FileNotFoundError)):
        read_mediation(str(tmp_path / "missing.eweaccdb"))


# --- protected areas ----------------------------------------------------------

# A grid of three rows of four cells. One cell of the first row and one of
# the third are land (depth 0), and the last cell of the second row is
# excluded from the model: nine patches, numbered along the rows.
#
#     0  1  .  2
#     3  4  5  x
#     .  6  7  8
SPACE_SCENARIOS = {
    "ScenarioID": [1, 2],
    "ScenarioName": ["Closures", "Another"],
    "Inrow": [3, 3],
    "Incol": [4, 4],
    "DepthMap": ["5,5,0,5;5,5,5,5;0,5,5,5;"] * 2,
    "ExclusionMap": [",,,;,,,1;,,,;"] * 2,
}
# EwE writes an area's map for the water cells of each row only, and its
# months as twelve characters, 1 for a month the area is open to fishing
AREAS = {
    "ScenarioID": [1, 1, 2],
    "MPAID": [70, 60, 80],
    "Sequence": [2, 1, 1],
    "MPAname": ["Reserve", "Spawning ground", "Of another scenario"],
    "MPAmonth": ["000000000000", "000111111111", "000000000000"],
    "MPAMap": ["0,1,0;0,1,0,1;0,0,1;", ";1,,1;;", "1;;;"],
}
# The fleets of an Ecospace scenario have ids of their own
SPACE_FLEETS = {
    "ScenarioID": [1, 1, 2, 2],
    "FleetID": [11, 12, 21, 22],
    "EcopathFleetID": [5, 3, 5, 3],
}
# A row lets a fleet fish in an area: the Gillnet (3, here 12) in the Reserve
AREA_FLEETS = {"ScenarioID": [1], "FleetID": [12], "MPAID": [70]}


def _space_database(tmp_path, **more):
    tables = {
        "EcospaceScenario": SPACE_SCENARIOS,
        "EcospaceScenarioMPA": AREAS,
        "EcospaceScenarioFleet": SPACE_FLEETS,
        "EcospaceScenarioMPAFishery": AREA_FLEETS,
        **more,
    }
    return _database(tmp_path, **tables)


def _areas(path, n_patches=9, **more):
    return read_mpa_config(path, n_patches=n_patches, fleet_ids=[5, 3], **more)


def test_a_protected_area_covers_the_patches_of_its_cells(tmp_path):
    """The reader looked for a table of patches that EwE does not have, and
    every area came back covering nothing."""
    config = _areas(_space_database(tmp_path))

    assert [(zone.mpa_id, zone.name) for zone in config.zones] == [
        (60, "Spawning ground"),
        (70, "Reserve"),
    ]
    assert config.zones[0].patches == [3, 5]
    # its cell that the model excludes is no patch
    assert config.zones[1].patches == [1, 4, 8]


def test_a_fleet_listed_for_an_area_may_fish_in_it(tmp_path):
    """A row of the fishery table was looked up for an Excluded mark it does
    not have; without one every fleet could fish everywhere."""
    config = _areas(_space_database(tmp_path))

    assert config.zones[0].excluded_fleets is None  # nobody is listed
    assert config.zones[1].excluded_fleets == [0]  # the Trawl is not


def test_an_area_is_in_force_in_the_months_it_is_closed(tmp_path):
    """The twelve marks were read as one number: the month the area starts."""
    config = _areas(_space_database(tmp_path))

    spawning, reserve = config.zones
    assert spawning.active_months == (True, True, True) + (False,) * 9
    assert reserve.active_months is None  # closed all year
    assert (spawning.start_month, spawning.end_month) == (0, None)
    assert config.is_closed(patch=3, fleet=0, month=14)  # February of year 2
    assert not config.is_closed(patch=3, fleet=0, month=16)  # April


def test_the_areas_of_the_scenario_asked_for_are_read(tmp_path):
    config = _areas(_space_database(tmp_path), scenario_id=2)

    assert [zone.name for zone in config.zones] == ["Of another scenario"]
    assert config.zones[0].patches == [0]
    assert config.zones[0].excluded_fleets is None


def test_areas_cannot_be_read_onto_another_grid(tmp_path):
    """An area of EwE is cells of the database's own grid."""
    with pytest.raises(ValueError, match="9 water cells"):
        _areas(_space_database(tmp_path), n_patches=12)


def test_a_database_without_protected_areas_has_none(tmp_path):
    assert _areas(_database(tmp_path)).zones == []


def test_a_database_that_cannot_be_read_is_not_one_without_areas(tmp_path):
    with pytest.raises((EwEDatabaseError, FileNotFoundError)):
        _areas(str(tmp_path / "missing.eweaccdb"))


def test_protected_areas_are_read_back_as_they_were_exported(tmp_path):
    """Of a zone only its name and first month were written: not its
    patches, its last month or its capacity bonus. And a no-take zone came
    back open to all when another zone named its fleets."""
    config = MPAConfig(
        zones=[
            MPAZone(mpa_id=4, name="Reserve", patches=[0, 3, 4]),
            MPAZone(
                mpa_id=9,
                name="Trawl ban",
                patches=[7],
                start_month=13,
                end_month=61,
                excluded_fleets=[1],
                capacity_bonus=1.25,
                active_months=(False,) * 3 + (True,) * 3 + (False,) * 6,
            ),
            MPAZone(mpa_id=2, name="On paper", patches=[5], excluded_fleets=[]),
        ]
    )
    params = load_example_model(list_example_models()[0].name)
    path = tmp_path / "model.ewecsv.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        export_model_to_ewe(params, str(path), backend="csv", mpa_config=config)

    back = read_mpa_config(str(path), n_patches=8, fleet_ids=[1, 2])

    assert back.zones == config.zones


# --- Ecosampler ---------------------------------------------------------------

# EwE records a sample as one whole set of inputs: a row of EcopathSample,
# and under its SampleID a row for each group, diet link and catch. Here
# three samples, listed out of order; -9999 marks what is not an input.
SAMPLES = {
    "SampleID": [4, 2, 7],
    "Hash": ["a8"] * 3,
    "Source": ["DESKTOP"] * 3,
    "Generated": [44685.5] * 3,
    "Rating": [0, 0, 0],
    "SS": [80.7, 91.1, 75.7],
}
GROUP_SAMPLES = pd.DataFrame(
    [
        # SampleID, GroupID, B, P/B, Q/B, EE, BiomAcc, ImpVar, BiomAccRate
        (4, 20, 2.4, 14.0, 44.0, -9999.0, 0.0, 0.0, 0.04),
        (4, 10, 9.4, 140.0, -9999.0, -9999.0, 0.0, 0.0, 0.0),
        (4, 30, 54.0, -9999.0, -9999.0, -9999.0, 0.0, -9999.0, 0.0),
        (2, 20, 2.2, 12.0, 42.0, -9999.0, 0.0, 0.0, 0.02),
        (2, 10, 9.2, 120.0, -9999.0, -9999.0, 0.0, 0.0, 0.0),
        (2, 30, 52.0, -9999.0, -9999.0, -9999.0, 0.0, -9999.0, 0.0),
        (7, 20, 2.7, 17.0, 47.0, -9999.0, 0.0, 0.0, 0.07),
        (7, 10, 9.7, 170.0, -9999.0, -9999.0, 0.0, 0.0, 0.0),
        (7, 30, 57.0, -9999.0, -9999.0, -9999.0, 0.0, -9999.0, 0.0),
        # of a sample that is not listed, and of a group the model lacks
        (99, 20, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
        (2, 55, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    ],
    columns=[
        "SampleID",
        "GroupID",
        "Biomass",
        "ProdBiom",
        "ConsBiom",
        "EcoEfficiency",
        "BiomAcc",
        "ImpVar",
        "BiomAccRate",
    ],
)
# Zooplankton (20) eats Algae (10) and Detritus (30). EwE writes a link's
# row only where the diet is above 0: sample 4 has none for the Detritus
DIET_SAMPLES = {
    "SampleID": [4, 2, 2, 7, 7],
    "PredID": [20, 20, 20, 20, 20],
    "PreyID": [10, 10, 30, 10, 30],
    "Diet": [1.0, 0.8, 0.2, 0.7, 0.3],
}
CATCH_SAMPLES = {
    "SampleID": [7, 7, 4, 4, 2, 2],
    "GroupID": [20, 20, 20, 20, 20, 20],
    "FleetID": [5, 3, 5, 3, 5, 3],
    "Landing": [1.7, 0.57, 1.4, 0.54, 1.2, 0.52],
    "Discards": [0.47, 0.0, 0.44, 0.0, 0.42, 0.0],
}


def _samples_database(tmp_path, **more):
    tables = {
        "EcopathFleet": FLEETS,
        "EcopathSample": SAMPLES,
        "EcopathGroupSample": GROUP_SAMPLES,
        "EcopathDietCompSample": DIET_SAMPLES,
        "EcopathGroupCatchSample": CATCH_SAMPLES,
        **more,
    }
    return _database(tmp_path, **tables)


def test_the_samples_of_a_database_come_as_one_container(tmp_path):
    """Each sample came as a container of its own, of one replicate: a
    hundred containers for a hundred samples, where an ensemble takes one
    container of a hundred replicates."""
    samples = read_ewe_samples(_samples_database(tmp_path))

    assert samples.n_replicates == 3
    assert samples.sample_ids == [2, 4, 7]  # a replicate for each, in this order
    assert set(samples.group_samples) == {"Zooplankton", "Algae", "Detritus"}
    zooplankton = samples.group_samples["Zooplankton"]
    assert list(zooplankton.biomass_samples) == [2.2, 2.4, 2.7]
    assert list(zooplankton.pb_samples) == [12.0, 14.0, 17.0]
    assert list(zooplankton.qb_samples) == [42.0, 44.0, 47.0]
    assert list(zooplankton.ee_samples) == [-9999.0] * 3  # not an input
    assert list(samples.group_samples["Algae"].biomass_samples) == [9.2, 9.4, 9.7]
    trawl = samples.catch_samples[("Zooplankton", "Trawl")]
    assert list(trawl.catch_samples) == [1.2, 1.4, 1.7]


def test_a_diet_link_a_sample_lacks_is_not_given_in_it(tmp_path):
    samples = read_ewe_samples(_samples_database(tmp_path))

    algae = samples.diet_samples[("Zooplankton", "Algae")]
    detritus = samples.diet_samples[("Zooplankton", "Detritus")]
    assert list(algae.diet_fraction_samples) == [0.8, 1.0, 0.7]
    # -9999: the ensemble leaves the model's own link, as EwE does
    assert list(detritus.diet_fraction_samples) == [0.2, -9999.0, 0.3]


def test_a_sample_keeps_its_discards_and_accumulation_rate(tmp_path):
    """Both are part of the set EwE recorded, and both were dropped."""
    samples = read_ewe_samples(_samples_database(tmp_path))

    trawl = samples.catch_samples[("Zooplankton", "Trawl")]
    gillnet = samples.catch_samples[("Zooplankton", "Gillnet")]
    assert list(trawl.discard_samples) == [0.42, 0.44, 0.47]
    assert list(gillnet.discard_samples) == [0.0, 0.0, 0.0]
    zooplankton = samples.group_samples["Zooplankton"]
    assert list(zooplankton.ba_rate_samples) == [0.02, 0.04, 0.07]


def test_one_sample_can_be_asked_for(tmp_path):
    sample = read_ewe_samples(_samples_database(tmp_path), sample_id=4)

    assert sample.n_replicates == 1
    assert sample.sample_ids == [4]
    assert list(sample.group_samples["Zooplankton"].biomass_samples) == [2.4]
    assert ("Zooplankton", "Detritus") not in sample.diet_samples
    with pytest.raises(ValueError, match="99"):
        read_ewe_samples(_samples_database(tmp_path), sample_id=99)


def test_a_sample_table_that_cannot_be_read_is_not_an_empty_one(tmp_path):
    """A table that failed was a warning in the log, and the samples came
    back without their diets."""
    broken = {"SampleID": [2, 4, 7], "PredID": [20, 20, 20], "PreyID": [10, 10, 10]}
    path = _samples_database(tmp_path, EcopathDietCompSample=broken)

    with pytest.raises(EwEDatabaseError, match="EcopathDietCompSample"):
        read_ewe_samples(path)


def test_a_database_without_samples_says_so(tmp_path):
    with pytest.raises(EwEDatabaseError, match="[Ss]ample"):
        read_ewe_samples(_database(tmp_path))
