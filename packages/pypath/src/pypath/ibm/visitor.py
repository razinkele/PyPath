"""
A visiting stock as an IBM: adults that arrive, feed, are eaten and leave.

``VisitorSmeltIBM`` is a ``SmeltIBM`` whose population is made of arrivals
only: immigrants enter as new super-individuals of adult age (drawn from
the von Bertalanffy curve), every super-individual emigrates at the group's
emigration rate, and nobody spawns in the system (spawners leave). Under the
monthly coupling (``rsim_run``) the arrival flow is the group's Ecopath
immigration times the month's immigration forcing (``ForcedImmig``, EwE-F
rate forcing code 9), and the emigration rate is its ``Emig``.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Dict, Tuple

import numpy as np

from pypath.ibm.base import SuperIndividual
from pypath.ibm.smelt import SmeltIBM, SmeltParams

logger = logging.getLogger(__name__)


class VisitorSmeltIBM(SmeltIBM):
    """Visiting smelt: arrivals of adult age, emigration, no spawning here.

    Parameters
    ----------
    group_index : int
        One-based Ecosim index of the group.
    n_groups : int
        Number of functional groups in the model.
    params : SmeltParams
        Species parameters; ``spawn_in_system`` is set to False.
    arrival_ages : tuple of float
        Range of ages (years) of arriving and initial fish.
    cohorts_per_arrival : int
        Super-individuals created for each month's arrivals.
    seed : int
        Seed of the random generator (ages, growth parameters, sexes).
    """

    def __init__(
        self,
        group_index: int,
        n_groups: int,
        params: SmeltParams,
        arrival_ages: Tuple[float, float] = (2.0, 4.0),
        cohorts_per_arrival: int = 8,
        seed: int = 42,
    ) -> None:
        params = dataclasses.replace(params, spawn_in_system=False)
        super().__init__(group_index, n_groups, params)
        lo, hi = arrival_ages
        if not 0.0 < lo <= hi < params.max_age:
            raise ValueError(
                f"arrival_ages {arrival_ages} must lie in (0, max_age {params.max_age})"
            )
        if cohorts_per_arrival < 1:
            raise ValueError("cohorts_per_arrival must be at least 1")
        self.arrival_ages = (float(lo), float(hi))
        self.cohorts_per_arrival = int(cohorts_per_arrival)
        self._rng = np.random.default_rng(seed)

    def _new_fish(self, biomass: float, n: int) -> list:
        """``n`` super-individuals of arrival age holding ``biomass`` tonnes."""
        sp = self.params
        lo, hi = self.arrival_ages
        ages = self._rng.uniform(lo, hi, n)
        k = np.clip(self._rng.normal(sp.vbgf_k_mean, sp.vbgf_k_sd, n), 0.05, None)
        linf = np.clip(
            self._rng.normal(sp.vbgf_linf_mean, sp.vbgf_linf_sd, n), 5.0, None
        )
        lengths = np.clip(linf * (1.0 - np.exp(-k * ages)), 0.1, None)
        a, b = sp.bioenerg.a_length, sp.bioenerg.b_length
        weights = np.clip((lengths / a) ** (1.0 / b), 0.1, None)
        # equal biomass per super-individual: n_i * w_i / 1e6 = biomass / n
        n_rep = biomass / n * 1e6 / weights
        sexes = self._rng.integers(0, 2, n)
        fish = []
        for i in range(n):
            fish.append(
                SuperIndividual(
                    id=self._next_id,
                    n_represented=float(n_rep[i]),
                    weight=float(weights[i]),
                    length=float(lengths[i]),
                    age=float(ages[i]),
                    energy_reserve=float(weights[i]) * 0.1,
                    patch_idx=0,
                    is_mature=True,
                    sex=int(sexes[i]),
                    life_stage=4,
                )
            )
            self._next_id += 1
        return fish

    def initialize_from_ecosim(
        self,
        biomass: float,
        params: Dict[str, Any],
        n_super_individuals: int = 100,
    ) -> None:
        """Start with ``biomass`` tonnes of fish of arrival age."""
        self.individuals = []
        self._next_id = 0
        if biomass > 0.0:
            self.individuals = self._new_fish(biomass, n_super_individuals)
        self._last_consumption = np.zeros(self.n_groups)

    def apply_migration(
        self, immigration: float, emigration_rate: float, dt: float
    ) -> None:
        """Thin every fish by ``exp(-emigration_rate * dt)``; arrivals
        (``immigration * dt`` tonnes) join as new fish of arrival age."""
        if emigration_rate > 0.0:
            keep = float(np.exp(-emigration_rate * dt))
            for ind in self.individuals:
                ind.n_represented *= keep
        if immigration > 0.0:
            self.individuals.extend(
                self._new_fish(immigration * dt, self.cohorts_per_arrival)
            )
            if len(self.individuals) > self.params.max_super_individuals:
                self._consolidate_population()
