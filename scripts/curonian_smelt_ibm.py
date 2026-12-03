"""Run the Curonian winter-visitor smelt as an IBM beside its biomass group.

Builds the EwE-F Curonian_Cohorts_Smelt case twice: once with Smelt in
Ecosim's biomass equation, once with Smelt run by a VisitorSmeltIBM (arrivals
of adult age from the Ecopath immigration times the case's seasonal rate
forcing, emigration at its EmigRate, no spawning in the lagoon). Both runs
use the same seasonal forcing (immigration and predator access in
December-April, read from the case's RateForcing file), method RK4.

Writes, to OUT:
- curonian_smelt_ibm.csv: month, Smelt biomass in both runs, the summed
  biomass of Smelt's predators and of zooplankton, and the IBM's monthly
  consumption and mass-balance check;
- curonian_smelt_ibm.png: the same as a figure.
Prints the annual means and the IBM's Q/B.

The case is E. Ivanauskas's unpublished cohort model: it is read from its
EPath folders at run time and nothing derived from it is kept in this
repository.

Usage:
    python scripts/curonian_smelt_ibm.py ECOPATH_CASE ECOSIM_CASE
        [--years 17] [--out .] [--temperature T1 ... T12] [--seed 42]
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pypath.core.ecosim import rsim_run
from pypath.ibm import SmeltParams, VisitorSmeltIBM
from pypath.ibm.integration import check_ibm_mass_balance
from pypath.io.ewef import ecosim_scenario_from_ewef

PREDATOR_PREFIXES = ("Pikeperch", "Perch", "Cormorant")
ZOO_WORDS = ("zooplankton",)


def _scenario(ecopath, ecosim, years):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ecosim_scenario_from_ewef(ecopath, ecosim, years=range(1, years + 1))


def _columns(names, test):
    return [i for i, n in enumerate(names) if i > 0 and test(str(n))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ecopath", help="ecopath-f/testcases/Curonian_Cohorts_Smelt")
    ap.add_argument("ecosim", help="ecosim-f/testcases/Curonian_Cohorts_Smelt")
    ap.add_argument("--years", type=int, default=17)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument(
        "--temperature",
        type=float,
        nargs=12,
        metavar="T",
        help="lagoon water temperature (deg C) for each calendar month, "
        "January first; without it the IBM runs at its default 10 deg C",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    base_sc = _scenario(args.ecopath, args.ecosim, args.years)
    names = list(base_sc.params.spname)
    smelt = names.index("Smelt")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = rsim_run(base_sc, method="RK4").out_Biomass

    sc = _scenario(args.ecopath, args.ecosim, args.years)
    p = SmeltParams.baltic_defaults()
    n = sc.params.NUM_GROUPS + 1
    p.foraging.energy_content = np.full(n, 4.0)
    p.foraging.handling_time = np.ones(n)
    ibm = VisitorSmeltIBM(smelt, sc.params.NUM_GROUPS, p, seed=args.seed)
    ibm.initialize_from_ecosim(float(sc.start_state.Biomass[smelt]), {})
    sc.params.ibm_groups = {smelt: ibm}
    n_months = 12 * args.years
    if args.temperature:
        sc.params.ibm_forcing = {"temperature": np.tile(args.temperature, args.years)}

    consumption, balance_ok = [], []
    step = ibm.compute_step

    def recording_step(*a, **k):
        res = step(*a, **k)
        consumption.append(float(np.sum(res.consumption_by_prey)))
        balance_ok.append(bool(check_ibm_mass_balance(res)[0]))
        return res

    ibm.compute_step = recording_step
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = rsim_run(sc, method="RK4").out_Biomass

    preds = _columns(names, lambda s: s.startswith(PREDATOR_PREFIXES))
    zoo = _columns(names, lambda s: any(w in s.lower() for w in ZOO_WORDS))
    months = np.arange(1, n_months + 1)
    table = pd.DataFrame(
        {
            "month": months,
            "smelt_biomass_run": base[1 : n_months + 1, smelt],
            "smelt_ibm_run": out[1 : n_months + 1, smelt],
            "predators_biomass_run": base[1 : n_months + 1, preds].sum(axis=1),
            "predators_ibm_run": out[1 : n_months + 1, preds].sum(axis=1),
            "zooplankton_biomass_run": base[1 : n_months + 1, zoo].sum(axis=1),
            "zooplankton_ibm_run": out[1 : n_months + 1, zoo].sum(axis=1),
            "ibm_consumption": consumption[:n_months],
            "ibm_mass_balance_ok": balance_ok[:n_months],
        }
    )
    table.to_csv(args.out / "curonian_smelt_ibm.csv", index=False)

    b_ibm = table["smelt_ibm_run"].to_numpy()
    print(f"groups: predators {len(preds)}, zooplankton {len(zoo)}")
    print("annual mean Smelt biomass (t/km2), biomass run vs IBM run:")
    for y in range(args.years):
        sl = slice(12 * y, 12 * (y + 1))
        print(
            f"  year {y + 1:2d}: {table['smelt_biomass_run'][sl].mean():.3f}"
            f"  {b_ibm[sl].mean():.3f}"
        )
    qb = np.sum(consumption[:12]) / np.mean(b_ibm[:12])
    print(f"IBM Q/B in year 1: {qb:.3f} /yr")
    print(
        f"months failing the IBM mass-balance check: {sum(not ok for ok in balance_ok)}"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    years = months / 12.0
    for ax, key, title in (
        (axes[0], "smelt", "Smelt (t/km²)"),
        (axes[1], "predators", "Smelt's predators (t/km²)"),
        (axes[2], "zooplankton", "Zooplankton (t/km²)"),
    ):
        ax.plot(years, table[f"{key}_biomass_run"], label="biomass group")
        ax.plot(years, table[f"{key}_ibm_run"], label="VisitorSmeltIBM", ls="--")
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("year")
    fig.tight_layout()
    fig.savefig(args.out / "curonian_smelt_ibm.png", dpi=120)
    print(f"wrote {args.out / 'curonian_smelt_ibm.csv'} and the figure")


if __name__ == "__main__":
    main()
