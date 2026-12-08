"""
Tests for EcoBase connector module.
"""

from unittest.mock import patch

import pandas as pd
import pytest

from pypath.io.ecobase import (
    EcoBaseGroupData,
    EcoBaseModel,
    ecobase_to_rpath,
    get_ecobase_model,
    list_ecobase_models,
    search_ecobase_models,
)

# Sample XML responses for mocking
SAMPLE_MODEL_LIST_XML = """<?xml version="1.0" encoding="UTF-8"?>
<models>
    <model>
        <model_number>123</model_number>
        <model_name>Baltic Sea Model</model_name>
        <year>2015</year>
        <author>Test Author</author>
        <country>Sweden</country>
        <ecosystem_type>Marine</ecosystem_type>
        <number_group>10</number_group>
        <reference>Test et al. 2015</reference>
        <dissemination_allow>true</dissemination_allow>
    </model>
    <model>
        <model_number>456</model_number>
        <model_name>Lake Model</model_name>
        <year>2018</year>
        <author>Another Author</author>
        <country>Finland</country>
        <ecosystem_type>Freshwater</ecosystem_type>
        <number_group>8</number_group>
        <reference>Author et al. 2018</reference>
        <dissemination_allow>true</dissemination_allow>
    </model>
    <model>
        <model_number>789</model_number>
        <model_name>Private Model</model_name>
        <year>2020</year>
        <author>Private Author</author>
        <country>Norway</country>
        <ecosystem_type>Marine</ecosystem_type>
        <number_group>5</number_group>
        <reference>Private et al. 2020</reference>
        <dissemination_allow>false</dissemination_allow>
    </model>
</models>
"""

SAMPLE_MODEL_DATA_XML = """<?xml version="1.0" encoding="UTF-8"?>
<model>
    <model_number>123</model_number>
    <model_name>Baltic Sea Model</model_name>
    <year>2015</year>
    <author>Test Author</author>
    <country>Sweden</country>
    <ecosystem_type>Marine</ecosystem_type>
    <reference>Test et al. 2015</reference>
    <group>
        <group_seq>1</group_seq>
        <group_name>Phytoplankton</group_name>
        <trophic_level>1.0</trophic_level>
        <biomass>10.0</biomass>
        <prod_biom>100.0</prod_biom>
        <cons_biom>0</cons_biom>
        <ecotrophic_eff>0.95</ecotrophic_eff>
        <prod_cons>0</prod_cons>
        <habitat_area>1.0</habitat_area>
    </group>
    <group>
        <group_seq>2</group_seq>
        <group_name>Zooplankton</group_name>
        <trophic_level>2.1</trophic_level>
        <biomass>5.0</biomass>
        <prod_biom>40.0</prod_biom>
        <cons_biom>150.0</cons_biom>
        <ecotrophic_eff>0.90</ecotrophic_eff>
        <prod_cons>0.267</prod_cons>
        <habitat_area>1.0</habitat_area>
    </group>
    <group>
        <group_seq>3</group_seq>
        <group_name>Fish</group_name>
        <trophic_level>3.2</trophic_level>
        <biomass>2.0</biomass>
        <prod_biom>1.5</prod_biom>
        <cons_biom>5.0</cons_biom>
        <ecotrophic_eff>0.80</ecotrophic_eff>
        <prod_cons>0.3</prod_cons>
        <habitat_area>1.0</habitat_area>
    </group>
    <diet>
        <prey>Phytoplankton</prey>
        <predator>Zooplankton</predator>
        <diet_comp>0.9</diet_comp>
    </diet>
    <diet>
        <prey>Zooplankton</prey>
        <predator>Fish</predator>
        <diet_comp>0.8</diet_comp>
    </diet>
    <diet>
        <prey>Phytoplankton</prey>
        <predator>Fish</predator>
        <diet_comp>0.1</diet_comp>
    </diet>
</model>
"""


class TestEcoBaseDataClasses:
    """Tests for EcoBase data classes."""

    def test_ecobase_model_creation(self):
        """Test EcoBaseModel dataclass creation."""
        model = EcoBaseModel(
            model_number=123,
            model_name="Test Model",
            author="Test Author",
            country="Sweden",
            ecosystem_type="Marine",
        )
        assert model.model_number == 123
        assert model.model_name == "Test Model"
        assert model.author == "Test Author"
        assert model.country == "Sweden"
        assert model.ecosystem_type == "Marine"
        assert model.year == 0  # Default

    def test_ecobase_group_data_creation(self):
        """Test EcoBaseGroupData dataclass creation."""
        group = EcoBaseGroupData(
            group_seq=1,
            group_name="Phytoplankton",
            trophic_level=1.0,
            biomass=10.0,
            prod_biom=100.0,
            cons_biom=0.0,
            ecotrophic_eff=0.95,
        )
        assert group.group_seq == 1
        assert group.group_name == "Phytoplankton"
        assert group.trophic_level == 1.0
        assert group.biomass == 10.0
        assert group.prod_biom == 100.0
        assert group.cons_biom == 0.0
        assert group.ecotrophic_eff == 0.95


class TestListModels:
    """Tests for list_ecobase_models function."""

    @patch("pypath.io.ecobase.fetch_url")
    def test_list_models_success(self, mock_fetch):
        """Test successful model listing."""
        mock_fetch.return_value = SAMPLE_MODEL_LIST_XML

        models = list_ecobase_models(filter_public=True)

        # Should return DataFrame
        assert isinstance(models, pd.DataFrame)
        assert len(models) == 2  # Only public models
        assert 123 in models["model_number"].values
        assert 456 in models["model_number"].values
        assert 789 not in models["model_number"].values  # Private

    @patch("pypath.io.ecobase.fetch_url")
    def test_list_models_no_filter(self, mock_fetch):
        """Test listing all models without public filter."""
        mock_fetch.return_value = SAMPLE_MODEL_LIST_XML

        models = list_ecobase_models(filter_public=False)

        assert len(models) == 3  # All models including private

    @patch("pypath.io.ecobase.fetch_url")
    def test_list_models_network_error(self, mock_fetch):
        """Test network error handling."""
        mock_fetch.side_effect = Exception("Network error")

        with pytest.raises(ConnectionError) as exc_info:
            list_ecobase_models()
        assert "Network error" in str(exc_info.value)


class TestGetModel:
    """Tests for get_ecobase_model function."""

    @patch("pypath.io.ecobase.fetch_url")
    def test_get_model_success(self, mock_fetch):
        """Test successful model retrieval."""
        mock_fetch.return_value = SAMPLE_MODEL_DATA_XML

        model_data = get_ecobase_model(123)

        # Should return dict with metadata and groups
        assert isinstance(model_data, dict)
        assert "groups" in model_data
        assert "diet" in model_data

        # Check groups (should have parsed 3 groups)
        assert len(model_data["groups"]) == 3

        # Check first group
        first_group = model_data["groups"][0]
        assert first_group["group_name"] == "Phytoplankton"

    @patch("pypath.io.ecobase.fetch_url")
    def test_get_model_network_error(self, mock_fetch):
        """Test network error handling."""
        mock_fetch.side_effect = Exception("Connection refused")

        with pytest.raises(ConnectionError) as exc_info:
            get_ecobase_model(99999)
        assert "Connection refused" in str(exc_info.value)


class TestSearchModels:
    """Tests for search_ecobase_models function."""

    def test_search_by_name(self):
        """Test searching models by name."""
        # Create test DataFrame
        models_df = pd.DataFrame(
            {
                "model_number": [1, 2, 3],
                "model_name": ["Baltic Sea", "North Sea", "Lake Erie"],
                "country": ["Sweden", "UK", "USA"],
                "ecosystem_type": ["Marine", "Marine", "Freshwater"],
                "author": ["Author A", "Author B", "Author C"],
            }
        )

        results = search_ecobase_models("Sea", models_df=models_df)

        assert len(results) == 2
        assert "Baltic Sea" in results["model_name"].values
        assert "North Sea" in results["model_name"].values

    def test_search_by_field(self):
        """Test searching specific field."""
        models_df = pd.DataFrame(
            {
                "model_number": [1, 2, 3],
                "model_name": ["Model 1", "Model 2", "Model 3"],
                "country": ["Sweden", "Finland", "Sweden"],
                "ecosystem_type": ["Marine", "Freshwater", "Marine"],
                "author": ["Author A", "Author B", "Author C"],
            }
        )

        results = search_ecobase_models("Sweden", field="country", models_df=models_df)

        assert len(results) == 2
        assert all(r == "Sweden" for r in results["country"].values)

    def test_search_case_insensitive(self):
        """Test case-insensitive search."""
        models_df = pd.DataFrame(
            {
                "model_number": [1, 2],
                "model_name": ["Baltic SEA", "NORTH sea"],
                "country": ["Sweden", "UK"],
                "ecosystem_type": ["Marine", "Marine"],
                "author": ["Author A", "Author B"],
            }
        )

        results = search_ecobase_models("sea", models_df=models_df)

        assert len(results) == 2


class TestEcobaseToRpath:
    """Tests for ecobase_to_rpath function."""

    def test_convert_basic_model(self):
        """Test converting a basic EcoBase model to RpathParams."""
        model_data = {
            "metadata": {
                "model_number": 123,
                "model_name": "Test Model",
            },
            "groups": [
                {
                    "group_name": "Phytoplankton",
                    "trophic_level": 1.0,
                    "biomass": 10.0,
                    "prod_biom": 100.0,
                    "cons_biom": 0.0,
                    "ecotrophic_eff": 0.95,
                    "prod_cons": 0.0,
                    "habitat_area": 1.0,
                },
                {
                    "group_name": "Zooplankton",
                    "trophic_level": 2.1,
                    "biomass": 5.0,
                    "prod_biom": 40.0,
                    "cons_biom": 150.0,
                    "ecotrophic_eff": 0.90,
                    "prod_cons": 0.267,
                    "habitat_area": 1.0,
                },
            ],
            "diet": {
                "Zooplankton": {
                    "Phytoplankton": 1.0,
                },
            },
        }

        params = ecobase_to_rpath(model_data)
        # EcoBase holds EwE models (roadmap decision D1)
        assert params.compat == "ewe"

        # Check groups (use len(model) instead of ngroups)
        assert len(params.model) == 2
        assert "Phytoplankton" in params.model["Group"].values
        assert "Zooplankton" in params.model["Group"].values

        # Check diet was converted
        assert "Zooplankton" in params.diet.columns, (
            "Zooplankton should be a predator column"
        )

        # Find Phytoplankton row and check diet value
        phyto_row = params.diet[params.diet["Group"] == "Phytoplankton"]
        assert len(phyto_row) == 1, "Should have one Phytoplankton row"
        phyto_idx = phyto_row.index[0]
        diet_val = params.diet.at[phyto_idx, "Zooplankton"]
        assert pd.notna(diet_val), f"Diet value should not be NaN, got: {diet_val}"
        assert diet_val == 1.0, f"Expected 1.0, got: {diet_val}"

    def test_convert_with_detritus(self):
        """Test converting model with detritus."""
        model_data = {
            "metadata": {"model_name": "Test"},
            "groups": [
                {
                    "group_name": "Phytoplankton",
                    "trophic_level": 1.0,
                    "biomass": 10.0,
                    "prod_biom": 100.0,
                    "cons_biom": 0.0,
                    "ecotrophic_eff": 0.95,
                },
                {
                    "group_name": "Detritus",
                    "trophic_level": 1.0,
                    "biomass": 100.0,
                    "prod_biom": 0.0,
                    "cons_biom": 0.0,
                    "ecotrophic_eff": 0.0,
                    "group_type": "detritus",
                },
            ],
            "diet": {},
        }

        params = ecobase_to_rpath(model_data)

        assert len(params.model) == 2
        # Check that detritus is properly typed
        assert "Detritus" in params.model["Group"].values

    @staticmethod
    def _cycling_model():
        group = {"trophic_level": 1.0, "prod_biom": 0.0, "cons_biom": 0.0}
        return {
            "metadata": {"model_name": "Test"},
            "groups": [
                {**group, "group_name": "Phyto", "biomass": 10.0, "prod_biom": 50.0},
                {
                    **group,
                    "group_name": "Zoo",
                    "biomass": 2.0,
                    "prod_biom": 20.0,
                    "cons_biom": 80.0,
                },
                {
                    **group,
                    "group_name": "Detritus",
                    "biomass": 50.0,
                    "group_type": "detritus",
                },
                {
                    **group,
                    "group_name": "Sediment",
                    "biomass": 50.0,
                    "group_type": "detritus",
                },
            ],
            "diet": {"Zoo": {"Phyto": 0.7, "Detritus": 0.3}},
            "fleets": [{"fleet_name": "Trawl"}],
            "catches": {"Zoo": {"Trawl": {"landings": 0.5}}},
        }

    def test_no_detritus_fate_goes_to_the_first_detritus_group(self, caplog):
        """EcoBase gives no detritus fate; without one Ecopath exports all
        detritus, so the import sends it to the first detritus group, the
        detritus eaten has an inflow and the flow network cycles."""
        import logging

        from pypath.core.ecopath import rpath
        from pypath.core.indicators import finn_cycling_index

        with caplog.at_level(logging.INFO, logger="pypath.io.ecobase"):
            params = ecobase_to_rpath(self._cycling_model())
        assert "no detritus fate" in caplog.text
        model = params.model.set_index("Group")
        for group in ("Phyto", "Zoo", "Trawl"):
            assert model.loc[group, "Detritus"] == 1.0
            assert model.loc[group, "Sediment"] == 0.0
        balanced = rpath(params)
        det = list(balanced.Group).index("Detritus")
        assert 0 < balanced.EE[det] < 1
        assert finn_cycling_index(balanced) > 0

    def test_a_detritus_fate_already_given_is_kept(self):
        from pypath.io.ecobase import _default_detritus_fate

        params = ecobase_to_rpath(self._cycling_model())
        model = params.model
        model.loc[:, ["Detritus", "Sediment"]] = 0.0
        model.loc[model["Group"] == "Zoo", "Sediment"] = 0.5
        before = model[["Detritus", "Sediment"]].copy()
        _default_detritus_fate(params)
        pd.testing.assert_frame_equal(model[["Detritus", "Sediment"]], before)


def _diet(prey_seq, proportion, fate):
    return (
        f"<diet><prey_seq>{prey_seq}</prey_seq><proportion>{proportion}"
        f"</proportion><detritus_fate>{fate}</detritus_fate></diet>"
    )


def _group(seq, name, pp, b, pb, qb, ee, gs, diets):
    return (
        f"<group><group_seq>{seq}</group_seq><group_name>{name}</group_name>"
        f"<biomass>{b}</biomass><pb>{pb}</pb><qb>{qb}</qb><ee>{ee}</ee>"
        f"<pp>{pp}</pp><gs>{gs}</gs><biomass_accum>0</biomass_accum>"
        f"<detritus_import>0</detritus_import>"
        f"<diet_descr>{''.join(diets)}</diet_descr></group>"
    )


# In EcoBase's real shape: types in pp, -9999 for a detritus group's rates,
# detritus fate on the diet entry of the receiving pool, discard fate
# numbered among the detritus groups in group_seq order, and a group list
# not in group_seq order (Detritus, seq 5, listed among the living groups
# and before Discards, seq 4)
REAL_SHAPE_XML = (
    "<?xml version='1.0' encoding='UTF-8'?><EcoBaseModel>"
    + _group(1, "Phyto", 1, 10, 50, 0, 0.5, 0, [_diet(5, 0, 1)])
    + _group(5, "Detritus", 2, 50, -9999, -9999, 0, 0, [])
    + _group(2, "Zoo", 0, 2, 20, 80, 0.9, 0.2, [_diet(1, 0.7, 0), _diet(5, 0.3, 1)])
    + _group(3, "Fish", 0, 1, 2, 6, 0.5, 0.2, [_diet(2, 1, 0), _diet(5, 0, 1)])
    + _group(4, "Discards", 2, 1, -9999, -9999, 0, 0, [])
    + "<fleet><fleet_name>Trawl</fleet_name><fleet_seq>1</fleet_seq><catch_descr>"
    "<catch><group_seq>3</group_seq><catch_value>0.3</catch_value>"
    "<catch_type>total landings</catch_type></catch>"
    "<catch><group_seq>3</group_seq><catch_value>0.1</catch_value>"
    "<catch_type>discards</catch_type></catch>"
    "<catch><group_seq>3</group_seq><catch_value>1</catch_value>"
    "<catch_type>prop mort</catch_type></catch></catch_descr>"
    "<discard_fate_descr><discard_fate><group_seq>1</group_seq><amount>1</amount>"
    "</discard_fate></discard_fate_descr></fleet></EcoBaseModel>"
)


_PROP_MORT_1 = (
    "<catch><group_seq>3</group_seq><catch_value>1</catch_value>"
    "<catch_type>prop mort</catch_type></catch>"
)


def _prop_mort(value):
    return _PROP_MORT_1.replace("<catch_value>1<", f"<catch_value>{value}<")


class TestRealShape:
    """Types, placeholders, discards and fates as EcoBase stores them."""

    @pytest.fixture
    def params(self):
        with patch("pypath.io.ecobase.fetch_url", return_value=REAL_SHAPE_XML):
            return ecobase_to_rpath(get_ecobase_model(1))

    def test_types_come_from_pp(self, params):
        types = dict(zip(params.model["Group"], params.model["Type"]))
        assert types == {
            "Phyto": 1,
            "Zoo": 0,
            "Fish": 0,
            "Detritus": 2,
            "Discards": 2,
            "Trawl": 3,
        }

    def test_groups_follow_group_seq_so_ecosim_takes_the_model(self, params):
        from pypath.core.ecopath import rpath
        from pypath.core.ecosim import rsim_scenario

        assert list(params.model["Group"]) == [
            "Phyto",
            "Zoo",
            "Fish",
            "Discards",
            "Detritus",
            "Trawl",
        ]
        rsim_scenario(rpath(params), params, years=range(1, 3))

    def test_a_detritus_group_has_no_rates(self, params):
        det = params.model.set_index("Group").loc["Detritus"]
        assert det["Biomass"] == 50
        assert pd.isna(det["PB"]) and pd.isna(det["QB"]) and pd.isna(det["EE"])
        assert det["DetInput"] == 0

    def test_detritus_and_discard_fates(self, params):
        model = params.model.set_index("Group")
        for group in ("Phyto", "Zoo", "Fish"):
            assert model.loc[group, "Detritus"] == 1
        # discard fate 1 = the first detritus group in group_seq order
        assert model.loc["Trawl", "Discards"] == 1
        assert not model.loc["Trawl", "Detritus"] > 0
        assert model.loc["Fish", "Trawl"] == 0.3
        assert model.loc["Fish", "Trawl.disc"] == 0.1

    def test_a_fractional_pp_is_a_mixotroph(self):
        xml = REAL_SHAPE_XML.replace(
            _group(
                2, "Zoo", 0, 2, 20, 80, 0.9, 0.2, [_diet(1, 0.7, 0), _diet(5, 0.3, 1)]
            ),
            _group(
                2, "Zoo", 0.4, 2, 20, 80, 0.9, 0.2, [_diet(1, 0.7, 0), _diet(5, 0.3, 1)]
            ),
        )
        with patch("pypath.io.ecobase.fetch_url", return_value=xml):
            params = ecobase_to_rpath(get_ecobase_model(1))
        types = dict(zip(params.model["Group"], params.model["Type"]))
        assert types["Zoo"] == pytest.approx(0.4)

    def test_fates_given_as_zero_are_kept(self):
        """As the EwE database reader: the default applies only when the data
        hold no fate field; zero fates stay zero, so Ecopath exports that
        detritus."""
        xml = REAL_SHAPE_XML.replace(
            "<detritus_fate>1</detritus_fate>", "<detritus_fate>0</detritus_fate>"
        )
        xml = xml.replace("<amount>1</amount>", "<amount>0</amount>")
        with patch("pypath.io.ecobase.fetch_url", return_value=xml):
            data = get_ecobase_model(1)
        assert data["fate_given"]
        model = ecobase_to_rpath(data).model.set_index("Group")
        for group in ("Phyto", "Zoo", "Fish", "Trawl"):
            assert (
                not model.loc[group, ["Detritus", "Discards"]]
                .astype(float)
                .fillna(0)
                .any()
            )

    def test_hand_built_data_with_name_and_b_keys(self):
        """Data built by hand may give a group's ``name`` and ``b`` in place
        of EcoBase's ``group_name`` and ``biomass``; the detritus rows and
        discard fates follow the same names as the model's rows."""
        with patch("pypath.io.ecobase.fetch_url", return_value=REAL_SHAPE_XML):
            data = get_ecobase_model(1)
        for g in data["groups"]:
            if g["group_name"] in ("Detritus", "Discards"):
                g["name"] = g.pop("group_name")
                g["b"] = g.pop("biomass")
        model = ecobase_to_rpath(data).model.set_index("Group")
        assert model.loc["Detritus", "Biomass"] == pytest.approx(50)
        assert model.loc["Discards", "Biomass"] == pytest.approx(1)
        assert model.loc["Trawl", "Discards"] == pytest.approx(1)

    def test_a_placeholder_fate_is_not_a_fate(self):
        xml = REAL_SHAPE_XML.replace("<amount>1</amount>", "<amount>-9999</amount>")
        with patch("pypath.io.ecobase.fetch_url", return_value=xml):
            data = get_ecobase_model(1)
        assert data["discard_fate"] == {}
        model = ecobase_to_rpath(data).model.set_index("Group")
        assert (
            model.loc["Trawl", ["Detritus", "Discards"]].astype(float).fillna(0) >= 0
        ).all()

    def test_detritus_biomass_accumulation_aliases(self):
        with patch("pypath.io.ecobase.fetch_url", return_value=REAL_SHAPE_XML):
            data = get_ecobase_model(1)
        for g in data["groups"]:
            if g["group_name"] == "Detritus":
                g.pop("biomass_accum", None)
                g["ba"] = 3
        model = ecobase_to_rpath(data).model.set_index("Group")
        assert model.loc["Detritus", "BioAcc"] == pytest.approx(3)

    def test_placeholder_catches_are_not_catches(self):
        with patch("pypath.io.ecobase.fetch_url", return_value=REAL_SHAPE_XML):
            data = get_ecobase_model(1)
        for fleets in data["catches"].values():
            for catch in fleets.values():
                catch["landings"] = -9999
                catch["discards"] = -9999
        model = ecobase_to_rpath(data).model.set_index("Group")
        assert (
            (model.loc[:"Fish", ["Trawl", "Trawl.disc"]].astype(float).fillna(0) >= 0)
            .all()
            .all()
        )

    def test_partial_group_seq_numbers_discard_fates_in_the_model_order(self):
        """When some group has no group_seq the groups keep their order, and
        the discard fate numbers the detritus groups in that same order."""
        with patch("pypath.io.ecobase.fetch_url", return_value=REAL_SHAPE_XML):
            data = get_ecobase_model(1)
        for g in data["groups"]:
            if g["group_name"] == "Discards":
                g.pop("group_seq")
        model = ecobase_to_rpath(data).model.set_index("Group")
        dets = [g for g, t in zip(model.index, model["Type"]) if t == 2]
        assert dets == ["Detritus", "Discards"]
        assert model.loc["Trawl", "Detritus"] == pytest.approx(1)

    def test_placeholder_rates_of_a_living_group_are_missing(self):
        with patch("pypath.io.ecobase.fetch_url", return_value=REAL_SHAPE_XML):
            data = get_ecobase_model(1)
        for g in data["groups"]:
            if g["group_name"] == "Zoo":
                g["gs"] = -9999
                g["biomass_accum"] = -9999
        model = ecobase_to_rpath(data).model.set_index("Group")
        assert model.loc["Zoo", "Unassim"] == pytest.approx(0.2)
        assert model.loc["Zoo", "BioAcc"] == pytest.approx(0)

    def test_only_the_discards_that_die_are_kept(self):
        """EcoBase's "prop mort" is EwE's discard mortality: the share of the
        discards that die. As in EwE's Ecopath (and the EwE database
        reader), only that share is catch."""
        xml = REAL_SHAPE_XML.replace(_PROP_MORT_1, _prop_mort("0.25"))
        with patch("pypath.io.ecobase.fetch_url", return_value=xml):
            data = get_ecobase_model(1)
        assert data["catches"]["Fish"]["Trawl"]["prop_mort"] == pytest.approx(0.25)
        model = ecobase_to_rpath(data).model.set_index("Group")
        assert model.loc["Fish", "Trawl"] == pytest.approx(0.3)
        assert model.loc["Fish", "Trawl.disc"] == pytest.approx(0.025)

    def test_a_missing_or_placeholder_prop_mort_means_none_die(self):
        """EcoBase stores no prop mort for some catches; EwE's database
        reader reads a missing discard mortality as 0, which reproduces
        EwE's results (EcoBase model 780)."""
        for stored in ("", _prop_mort("-9999"), _prop_mort("nan"), _prop_mort("")):
            xml = REAL_SHAPE_XML.replace(_PROP_MORT_1, stored)
            with patch("pypath.io.ecobase.fetch_url", return_value=xml):
                data = get_ecobase_model(1)
            assert data["catches"]["Fish"]["Trawl"]["prop_mort"] == 0.0, stored
            model = ecobase_to_rpath(data).model.set_index("Group")
            assert model.loc["Fish", "Trawl"] == pytest.approx(0.3)
            assert not model.loc["Fish", "Trawl.disc"] > 0

    def test_data_without_prop_mort_keep_every_discard(self):
        with patch("pypath.io.ecobase.fetch_url", return_value=REAL_SHAPE_XML):
            data = get_ecobase_model(1)
        for value in ("drop", None, -9999, float("nan"), 2.0):
            catch = data["catches"]["Fish"]["Trawl"]
            if value == "drop":
                catch.pop("prop_mort", None)
            else:
                catch["prop_mort"] = value
            model = ecobase_to_rpath(data).model.set_index("Group")
            assert model.loc["Fish", "Trawl.disc"] == pytest.approx(0.1), value

    def test_the_discards_reach_their_pool(self, params):
        from pypath.core.ecopath import rpath
        from pypath.core.indicators import _build_flow_matrix

        r = rpath(params)
        groups = list(r.Group)
        T, _ = _build_flow_matrix(r)
        assert T[groups.index("Discards"), groups.index("Fish")] == pytest.approx(0.1)


class TestIntegration:
    """Integration tests (require network, skip by default)."""

    @pytest.mark.skip(reason="Requires network access to EcoBase")
    def test_list_models_live(self):
        """Test listing models from live EcoBase."""
        models = list_ecobase_models()
        assert len(models) > 0
        assert "model_number" in models.columns
        assert "model_name" in models.columns

    @pytest.mark.skip(reason="Requires network access to EcoBase")
    def test_download_model_live(self):
        """Test downloading a model from live EcoBase."""
        # Use a known model ID
        model_data = get_ecobase_model(1)
        assert "groups" in model_data
        assert len(model_data["groups"]) > 0

    @pytest.mark.skip(reason="Requires network access to EcoBase")
    def test_search_live(self):
        """Test searching models on live EcoBase."""
        results = search_ecobase_models("Baltic")
        assert len(results) >= 0  # May or may not have results

    @pytest.mark.skip(reason="Requires network access to EcoBase")
    def test_full_pipeline_live(self):
        """Test full pipeline: list -> download -> convert."""
        # List models
        models = list_ecobase_models()

        if len(models) > 0:
            # Get first model
            model_id = models.iloc[0]["model_number"]

            # Download
            model_data = get_ecobase_model(model_id)

            # Convert
            params = ecobase_to_rpath(model_data)

            assert params.ngroups > 0
