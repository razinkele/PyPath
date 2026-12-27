"""An ensemble applies every kind of sample its container holds.

``run_ensemble_rpath`` wrote a replicate's biomass, P/B, Q/B and EE into
the model and left the diet and catch samples of the same container
unread, so every replicate was balanced on the base model's diet and
catch. It also wrote EwE's "not an input" placeholder, -9999, as a value:
on a database with recorded samples a replicate came back with an EE of
-9999 in every living group. And it seeded NumPy's global generator
though it draws nothing.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pypath.core.ecopath import rpath
from pypath.core.ensemble import run_ensemble_rpath
from pypath.core.sampling import (
    EcopathDietCompSample,
    EcopathGroupCatchSample,
    EcopathGroupSample,
    SampleContainer,
)

N = 3
MISSING = -9999.0  # EwE's placeholder for a parameter that is not an input
LT2022 = Path(__file__).parents[3] / "Data" / "LT2022_calibrated.eweaccdb"


@pytest.fixture
def params(spatial_scenario):
    """Phyto -> Zoo -> Fish, with a fleet; Fish also eats detritus and imports.

    Fish's EE is left for the balance to find.
    """
    params = spatial_scenario[1]
    params.diet["Fish"] = [0.0, 0.6, 0.0, 0.1, 0.3]  # Phyto Zoo Fish Det Import
    params.model.loc[2, "EE"] = np.nan
    return params


def _container(fish_ee=(MISSING,) * N):
    container = SampleContainer(n_replicates=N)
    container.add_group_sample(
        EcopathGroupSample(
            group_name="Fish",
            biomass_samples=np.array([2.0, 2.2, 1.8]),
            pb_samples=np.array([1.0, 1.1, 0.9]),
            qb_samples=np.array([5.0, 5.5, 4.5]),
            ee_samples=np.array(fish_ee, dtype=float),
        )
    )
    return container


def _diet(replicate_params, predator, prey):
    diet = replicate_params.diet
    return float(diet.loc[diet["Group"] == prey, predator].iloc[0])


def test_a_diet_sample_reaches_each_replicates_diet(params):
    container = _container()
    sampled = np.array([0.5, 0.6, 0.65])
    container.add_diet_sample(EcopathDietCompSample("Fish", "Zoo", sampled))

    result = run_ensemble_rpath(params, container)

    assert _diet(result.replicate_params[0], "Fish", "Zoo") == 0.6  # the base
    for i in range(N):
        replicate = result.replicate_params[i + 1]
        assert _diet(replicate, "Fish", "Zoo") == sampled[i]
        assert _diet(replicate, "Fish", "Det") == 0.1  # not sampled: as it was


def test_import_takes_what_a_sampled_diet_leaves(params):
    """A recorded sample lists a predator's prey and not its import."""
    container = _container()
    container.add_diet_sample(
        EcopathDietCompSample("Fish", "Zoo", np.array([0.5, 0.6, 0.65]))
    )

    result = run_ensemble_rpath(params, container)

    for i, expected in enumerate([0.4, 0.3, 0.25]):
        replicate = result.replicate_params[i + 1]
        assert _diet(replicate, "Fish", "Import") == pytest.approx(expected)
        assert replicate.diet["Fish"].sum() == pytest.approx(1.0)


def test_import_keeps_the_total_the_predators_diet_had(params):
    """A diet that sums to less than 1 with its import keeps that sum.

    A mixotroph's diet may be entered as the consumed share of its intake.
    """
    params.diet["Fish"] = [0.0, 0.3, 0.0, 0.05, 0.15]  # sums to 0.5
    container = _container()
    container.add_diet_sample(
        EcopathDietCompSample("Fish", "Zoo", np.array([0.25, 0.3, 0.35]))
    )

    result = run_ensemble_rpath(params, container)

    for i, expected in enumerate([0.2, 0.15, 0.1]):
        replicate = result.replicate_params[i + 1]
        assert _diet(replicate, "Fish", "Import") == pytest.approx(expected)
        assert replicate.diet["Fish"].sum() == pytest.approx(0.5)


def test_a_predator_without_import_gets_none(params):
    container = _container()
    container.add_diet_sample(
        EcopathDietCompSample("Zoo", "Phyto", np.array([0.98, 1.0, 0.99]))
    )

    result = run_ensemble_rpath(params, container)

    for i, expected in enumerate([0.98, 1.0, 0.99]):
        replicate = result.replicate_params[i + 1]
        assert _diet(replicate, "Zoo", "Phyto") == expected
        assert _diet(replicate, "Zoo", "Import") == 0.0


def test_a_catch_sample_reaches_each_replicates_landings(params):
    container = _container()
    sampled = np.array([0.4, 0.5, 0.6])
    container.add_catch_sample(EcopathGroupCatchSample("Fish", "Fleet", sampled))

    result = run_ensemble_rpath(params, container)

    assert result.base_model.Landings[2, 0] == 0.5
    for i in range(N):
        assert result.replicate_params[i + 1].model.loc[2, "Fleet"] == sampled[i]
        assert result.replicate_models[i + 1].Landings[2, 0] == sampled[i]


def test_a_catch_sample_gives_the_discards_too(params):
    """EwE records what a fleet discards beside what it lands; the ensemble
    took the landings and left every replicate the model's discards."""
    params.model.loc[2, "Fleet.disc"] = 0.02
    container = _container()
    container.add_catch_sample(
        EcopathGroupCatchSample(
            "Fish",
            "Fleet",
            np.array([0.4, 0.5, 0.6]),
            discard_samples=np.array([0.04, MISSING, 0.06]),
        )
    )

    result = run_ensemble_rpath(params, container)

    assert result.base_model.Discards[2, 0] == 0.02
    # where the sample gives none, the model's own stay
    for i, discarded in enumerate([0.04, 0.02, 0.06]):
        assert result.replicate_params[i + 1].model.loc[2, "Fleet.disc"] == discarded
        assert result.replicate_models[i + 1].Discards[2, 0] == discarded


def test_a_group_sample_gives_the_accumulation_rate(params):
    """EwE's samples vary a group's biomass accumulation rate."""
    params.model["BioAccRate"] = [0.0, 0.0, 0.05, 0.0, np.nan]
    container = _container()
    container.group_samples["Fish"].ba_rate_samples = np.array([0.02, MISSING, 0.07])

    result = run_ensemble_rpath(params, container)

    assert result.base_model.BA[2] == pytest.approx(0.05 * 2.0)
    biomass = [2.0, 2.2, 1.8]
    for i, rate in enumerate([0.02, 0.05, 0.07]):
        assert result.replicate_params[i + 1].model.loc[2, "BioAccRate"] == rate
        # and the balance counts it: the rate times the biomass
        assert result.replicate_models[i + 1].BA[2] == pytest.approx(rate * biomass[i])


def test_a_sampled_rate_counts_where_the_model_had_none(params):
    """EwE takes a sample's rate whatever the model's own was, 0 included."""
    params.model["BioAccRate"] = [0.0, 0.0, 0.0, 0.0, np.nan]
    container = _container()
    container.group_samples["Fish"].ba_rate_samples = np.array([0.02, 0.0, 0.07])

    result = run_ensemble_rpath(params, container)

    assert result.base_model.BA[2] == 0.0
    biomass = [2.0, 2.2, 1.8]
    for i, rate in enumerate([0.02, 0.0, 0.07]):
        assert result.replicate_params[i + 1].model.loc[2, "BioAccRate"] == rate
        assert result.replicate_models[i + 1].BA[2] == pytest.approx(rate * biomass[i])


def test_a_model_without_a_rate_column_gets_one(params):
    """A model made from tables has no such column until a rate is given."""
    assert "BioAccRate" not in params.model.columns
    container = _container()
    container.group_samples["Fish"].ba_rate_samples = np.array([0.02, 0.04, 0.07])

    result = run_ensemble_rpath(params, container)

    assert "BioAccRate" not in params.model.columns  # the caller's model is left
    biomass = [2.0, 2.2, 1.8]
    for i, rate in enumerate([0.02, 0.04, 0.07]):
        table = result.replicate_params[i + 1].model
        assert table["BioAccRate"].tolist() == [0.0, 0.0, rate, 0.0, 0.0]
        assert result.replicate_models[i + 1].BA[2] == pytest.approx(rate * biomass[i])


def test_an_accumulation_entered_as_an_amount_outranks_a_sampled_rate(params):
    """A rate counts where the amount is 0: in EwE's balance, and in this one.

    EwE keeps both for a group whose biomass is known (the amount is the
    rate times the biomass) and varies only the rate between samples, so a
    recorded sample's rate for such a group changes nothing in its balance.
    The reader gives such a group the amount and no rate; a replicate keeps
    it so.
    """
    params.model.loc[2, "BioAcc"] = -0.3
    params.model["BioAccRate"] = [0.0, 0.0, 0.0, 0.0, np.nan]
    container = _container()
    container.group_samples["Fish"].ba_rate_samples = np.array([-0.11, -0.1, -0.09])

    result = run_ensemble_rpath(params, container)

    for i in range(N):
        assert result.replicate_params[i + 1].model.loc[2, "BioAccRate"] == 0.0
        assert result.replicate_models[i + 1].BA[2] == -0.3


def test_a_stage_of_a_multi_stanza_group_gets_no_rate(params):
    """EwE leaves a stage's accumulation out of its balance; so does the
    reader, and a sample does not bring it back."""
    params.model["BioAccRate"] = [0.0, 0.0, 0.0, 0.0, np.nan]
    params.stanzas.n_stanza_groups = 1
    params.stanzas.stindiv = pd.DataFrame(
        {"StGroupNum": [1], "StanzaNum": [1], "Group": ["Fish"]}
    )
    container = _container()
    container.group_samples["Fish"].ba_rate_samples = np.array([0.02, 0.04, 0.07])

    result = run_ensemble_rpath(params, container)

    for i in range(N):
        assert result.replicate_params[i + 1].model.loc[2, "BioAccRate"] == 0.0
        assert result.replicate_models[i + 1].BA[2] == 0.0


def test_a_placeholder_leaves_the_parameter_for_the_balance(params):
    result = run_ensemble_rpath(params, _container())

    for i in range(N):
        assert np.isnan(result.replicate_params[i + 1].model.loc[2, "EE"])
        balanced = result.replicate_models[i + 1].EE[2]
        assert 0.0 <= balanced < 5.0, balanced  # found by the balance, not -9999


def test_a_sampled_value_replaces_the_models(params):
    result = run_ensemble_rpath(params, _container())

    for i, biomass in enumerate([2.0, 2.2, 1.8]):
        assert result.replicate_params[i + 1].model.loc[2, "Biomass"] == biomass


def test_a_name_the_model_does_not_have_is_reported(params, caplog):
    container = _container()
    container.add_diet_sample(
        EcopathDietCompSample("Shark", "Zoo", np.array([0.5, 0.5, 0.5]))
    )
    container.add_diet_sample(
        EcopathDietCompSample("Fish", "Krill", np.array([0.5, 0.5, 0.5]))
    )
    container.add_catch_sample(
        EcopathGroupCatchSample("Fish", "Trawlers", np.array([0.1, 0.1, 0.1]))
    )

    with caplog.at_level(logging.WARNING, logger="pypath.core.ensemble"):
        result = run_ensemble_rpath(params, container)

    assert len(result.replicate_models) == N + 1
    reported = caplog.text
    assert "Shark" in reported and "Krill" in reported and "Trawlers" in reported
    # said once, not once per replicate
    assert reported.count("Shark") == 1


def test_the_callers_random_numbers_are_left_alone(params):
    """The samples are drawn before the call: nothing here is random."""
    np.random.seed(123)
    expected = np.random.rand(3)

    np.random.seed(123)
    result = run_ensemble_rpath(params, _container(), random_seed=7)

    assert np.array_equal(np.random.rand(3), expected)
    assert result.random_seed == 7  # still recorded with the result


@pytest.mark.skipif(not LT2022.exists(), reason="LT2022 database not found")
def test_the_samples_recorded_in_a_database_balance():
    """EwE recorded 100 balanced parameter sets beside this model.

    Each has its own biomasses, rates, diets and catches, with -9999 where
    a parameter is the balance's to find. However the reader groups them
    into containers, every one of them balances.
    """
    from pypath.io.ewemdb import read_ewe_samples, read_ewemdb

    params = read_ewemdb(str(LT2022))
    living = np.asarray(rpath(params).type) < 2
    samples = read_ewe_samples(str(LT2022))
    containers = list(samples.values()) if isinstance(samples, dict) else [samples]
    assert sum(container.n_replicates for container in containers) == 100

    own = params.model.set_index("Group")
    stages = {str(group) for group in params.stanzas.stindiv["Group"]}
    checked = diets = landings = discards = amounts_kept = rates = 0
    gives_discards = gives_rates = False
    for container in containers:
        if checked >= 10:
            break
        result = run_ensemble_rpath(params, container)
        for i in range(container.n_replicates):
            if checked >= 10:
                break
            checked += 1
            model, replicate = (
                result.replicate_models[i + 1],
                result.replicate_params[i + 1],
            )

            ee = model.EE[living]
            assert np.all(np.isfinite(ee)) and ee.min() >= 0.0, checked
            assert ee.max() <= 1.0 + 1e-6, (checked, ee.max())
            for (predator, prey), sample in container.diet_samples.items():
                sampled = sample.diet_fraction_samples[i]
                assert _diet(replicate, predator, prey) == sampled
                diets += 1
            table = replicate.model.set_index("Group")
            for (group, fleet), sample in container.catch_samples.items():
                assert table.loc[group, fleet] == sample.catch_samples[i]
                landings += 1
                if sample.discard_samples is None:
                    continue
                gives_discards = True
                if sample.discard_samples[i] != MISSING:
                    discarded = table.loc[group, f"{fleet}.disc"]
                    assert discarded == sample.discard_samples[i], (group, fleet)
                    discards += 1
            for group, sample in container.group_samples.items():
                if sample.ba_rate_samples is None:
                    continue
                gives_rates = True
                amount = own.loc[group, "BioAcc"]
                if pd.notna(amount) and amount != 0:
                    # entered as an amount: it outranks the sampled rate
                    assert table.loc[group, "BioAccRate"] == 0.0, group
                    assert table.loc[group, "BioAcc"] == amount, group
                    amounts_kept += 1
                elif group not in stages and sample.ba_rate_samples[i] != MISSING:
                    sampled = sample.ba_rate_samples[i]
                    assert table.loc[group, "BioAccRate"] == sampled, group
                    rates += 1
    assert checked == 10
    assert diets > 0 and landings > 0
    # Only a reader that hands over the samples' discards and rates lets the
    # checks of those run; then they must have run.
    if gives_discards:
        assert discards == landings
    if gives_rates:
        # the model's two groups with an accumulation have it as an amount
        assert amounts_kept == 10 * 2 and rates > 0
