"""A 6-group toy model and a scripted stub IBM, for the IBM coupling and
rate-forcing tests."""

import warnings

import numpy as np

from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_scenario
from pypath.core.params import create_rpath_params
from pypath.ibm.base import IBMGroup, IBMStepResult

SMELT, ZOO = 3, 2  # Ecosim (1-based) indices


class StubIBM(IBMGroup):
    """Biomass falls by ``factor`` a step; eats ``cons`` (t) a step."""

    def __init__(self, n_groups, b0=3.0, factor=0.99, cons=None):
        super().__init__(SMELT, n_groups)
        self.b = b0
        self.factor = factor
        self.cons = np.zeros(n_groups) if cons is None else cons
        self.calls = 0
        self.months = []
        self.temperatures = []
        self.migration = []

    def initialize_from_ecosim(self, biomass, params, n_super_individuals=500):
        self.b = biomass

    def get_aggregate_biomass(self):
        return self.b

    def get_consumption_by_prey(self):
        return self.cons

    def apply_migration(self, immigration, emigration_rate, dt):
        self.migration.append((immigration, emigration_rate))
        self.b = self.b * np.exp(-emigration_rate * dt) + immigration * dt

    def compute_step(
        self, prey_available, predation_pressure, env_forcing, dt, spatial_context=None
    ):
        self.calls += 1
        self.predation = getattr(self, "predation", []) + [predation_pressure]
        self.months.append(env_forcing.get("month"))
        self.temperatures.append(env_forcing.get("temperature"))
        self.b *= self.factor
        return IBMStepResult(
            biomass=self.b,
            production=0.0,
            consumption_by_prey=self.cons.copy(),
            mortality_count=0.0,
            recruitment_count=0.0,
        )


def _model():
    p = create_rpath_params(
        groups=["Phyto", "Zoo", "Smelt", "Cod", "Det", "Fleet"],
        types=[1, 0, 0, 0, 2, 3],
    )
    m = p.model
    rows = [(20.0, 150.0, None, 0.8), (10.0, 30.0, 60.0, 0.9)]
    rows += [(3.0, 1.5, 4.0, 0.8), (2.0, 0.5, 2.5, 0.3)]
    for i, (b, pb, qb, ee) in enumerate(rows):
        m.loc[i, ["Biomass", "PB", "EE"]] = [b, pb, ee]
        if qb is not None:
            m.loc[i, "QB"] = qb
    m.loc[4, "Biomass"] = 100.0
    m["BioAcc"] = 0.0
    m["Unassim"] = 0.2
    m.loc[[0, 4], "Unassim"] = 0.0
    m.loc[5, ["BioAcc", "Unassim"]] = np.nan
    m["Det"] = 1.0
    m.loc[4, "Det"] = 0.0
    m.loc[5, "Det"] = np.nan
    p.diet["Zoo"] = [1.0, 0, 0, 0, 0, 0]
    p.diet["Smelt"] = [0, 1.0, 0, 0, 0, 0]
    p.diet["Cod"] = [0, 0.3, 0.6, 0.1, 0, 0]
    p.diet["Phyto"] = 0.0
    m.loc[3, "Fleet"] = 0.2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rpath(p), p


def _scenario(years=2):
    model, p = _model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_scenario(model, p, years=range(1, years + 1)), model
