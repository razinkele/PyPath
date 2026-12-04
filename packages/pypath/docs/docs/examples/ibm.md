# Individual-Based Model (IBM) Example

This guide demonstrates how to attach an IBM group to an Ecosim
simulation. The IBM replaces the standard ODE derivative for one or more
functional groups, while keeping the rest of the food web coupled via
the normal Ecosim solver.

For parameter tuning advice, see the
[IBM Parameterization Guide](../guides/ibm-parameterization.md).

## Quick Start: Ecosim + SmeltIBM

```python
from pypath import (
    create_rpath_params, rpath, rsim_scenario, rsim_run,
    SmeltIBM, SmeltParams,
)

# 1. Build and balance a model (abbreviated)
params = create_rpath_params(
    groups=["Phytoplankton", "Zooplankton", "Smelt", "Cod", "Detritus"],
    types=[1, 0, 0, 0, 2],
)
# ... fill in model table and diet matrix ...
model = rpath(params)

# 2. Create Ecosim scenario
scenario = rsim_scenario(model, params, years=range(1, 51))

# 3. Set up the IBM
ng = scenario.params.NUM_GROUPS + 1
smelt = SmeltIBM(
    group_index=3,   # Smelt is group 3 in this model
    n_groups=ng,
    params=SmeltParams.baltic_defaults(),
)

# 4. Initialize population from Ecopath biomass
smelt.initialize_from_ecosim(
    biomass=scenario.start_state.Biomass[3],
    params={},
    n_super_individuals=500,
)

# 5. Register and run
scenario.params.ibm_groups = {3: smelt}
output = rsim_run(scenario)
```

## How It Works

When `ibm_groups` is set on the scenario, `rsim_run` couples each IBM
group to Ecosim once a month, under every method (RK4 and AB; the
continuous methods refuse IBMs):

1. At the month's start it computes the consumption matrix of the
   month-start state and calls `step_ibm_groups_month`. Each group first
   takes its Ecopath migration (`IBMGroup.apply_migration`: emigration thins
   every super-individual, immigrants join with the current size structure;
   override it for immigrants of their own kind), then `compute_step()` runs
   once with `dt = 1/12`. `env_forcing` carries the month's Ecosim forcing,
   the calendar month (`"month"`, 1-12) and the month's value of every series
   in `scenario.params.ibm_forcing` (`{"temperature": monthly array}`, say).
2. Through the month's integration the IBM group is held, and its column of
   the consumption matrix holds the IBM's `consumption_by_prey / dt` in
   place of Ecosim's, so prey and detritus derivatives, other-mortality
   compensation, stanza survival and the unassimilated food to detritus all
   see the IBM's consumption once. An IBM group eaten by another IBM stays
   held (its biomass is its own IBM's). Under AB the monthly charge, like any
   forcing that changes from month to month, enters the next month's
   two-step history with weight -0.5; RK4 takes each month's charge alone.
3. At the month's end the group's biomass is set to the IBM's.

Predators keep eating the IBM group through the consumption matrix; the IBM
receives that as `predation_pressure`. Its feeding time is not updated (its
Ecosim consumption is replaced by the IBM's). Known gaps: the IBM does not take the
group's fishing (its catch is still reported as F x B), detritus still
receives the group's Ecopath other mortality (M0 x B) and none of the IBM's
dead. Ecospace (`rsim_run_spatial`) still uses the
per-derivative override (`apply_ibm_to_derivative`).

## SmeltIBM 5-Phase Timestep

Each call to `compute_step()` executes:

| Phase | Module | Action |
|-------|--------|--------|
| 1. Forage + Grow | `bioenergetics`, `behavior` | Adaptive prey selection, Wisconsin growth |
| 2. Reproduce | `reproduction` | Spawning, Cushing larval survival |
| 3. Predation | `predation` | Size-structured mortality |
| 4. Bookkeeping | -- | Aging, senescence removal, recruit addition |
| 5. Movement | `behavior` | Spatial patch selection (Ecospace only) |

## Multiple IBM Groups

Multiple species can be IBM-managed simultaneously:

```python
smelt = SmeltIBM(group_index=3, n_groups=ng, params=SmeltParams.baltic_defaults())
smelt.initialize_from_ecosim(scenario.start_state.Biomass[3], {}, 500)

herring = SmeltIBM(group_index=4, n_groups=ng, params=SmeltParams.baltic_defaults())
herring.initialize_from_ecosim(scenario.start_state.Biomass[4], {}, 300)

scenario.params.ibm_groups = {3: smelt, 4: herring}
output = rsim_run(scenario)
```

Each IBM group is processed independently. They share the same prey
biomass pool, so consumption by one group affects prey available to the
other.

## Customizing SmeltParams

Override individual parameter sub-modules while keeping defaults for the
rest:

```python
from pypath.ibm.bioenergetics import BioenergParams
from pypath.ibm.smelt import SmeltParams

# Start from defaults
sp = SmeltParams.baltic_defaults()

# Override just bioenergetics for a warmer-water species
sp.bioenerg = BioenergParams(
    ra=0.0040,
    rb=-0.25,
    q10=2.5,
    t_ref=15.0,
    sda_fraction=0.15,
    unassimilated_fraction=0.22,
    a_length=4.8,   # length (cm) = a_length x weight (g) ** b_length
    b_length=0.333,
    energy_density=6.0,
    reproduction_fraction=0.25,
)

# Adjust growth parameters
sp.vbgf_linf_mean = 30.0  # larger asymptotic length
sp.max_age = 12.0          # longer-lived

ibm = SmeltIBM(group_index=3, n_groups=ng, params=sp)
```

## Temperature and Appetite

Under the monthly coupling, each month's temperature reaches the IBM through
`scenario.params.ibm_forcing`, one value per month of the run:

```python
import numpy as np

lagoon_temperature = np.array([...])           # 12 monthly means, degrees C
years = 50
scenario.params.ibm_forcing = {"temperature": np.tile(lagoon_temperature, years)}
```

Without it the IBM assumes 10 °C; it says so only once, at DEBUG log level, so check that the series is set.

`SmeltParams.adult_appetite_temperature` scales adults' maximum consumption
with a `TemperatureResponse`, a Thornton–Lessem curve set to 1 at its
reference temperature `t_ref`. Following Fish Bioenergetics 4.0, the curve is
evaluated at every temperature, so appetite falls off below `CQ` and above
`CTL` but never drops straight to zero. `SmeltParams.baltic_defaults()` uses
adult rainbow smelt values (Lantry & Stewart, 1993):

```python
from pypath.ibm.bioenergetics import TemperatureResponse

sp = SmeltParams.baltic_defaults()
sp.adult_appetite_temperature                  # CQ 3, CTO 10, CTM 12, CTL 18 °C
sp.adult_appetite_temperature.factor(15.0)     # appetite at 15 °C relative to 10 °C

# another species' curve, or None for weight-only appetite
sp.adult_appetite_temperature = TemperatureResponse(
    CQ=4.0, CTO=16.0, CTM=20.0, CTL=26.0, CK1=0.4, CK4=0.01, t_ref=16.0)
```

A `TemperatureResponse` is frozen: to change it, make a new one.

## Visiting Stocks

`VisitorSmeltIBM` models a stock that visits the system: adults arrive, feed,
are eaten and leave, and none spawn there. Its population is made of
arrivals only. Each month's arrivals are the group's Ecopath immigration
times that month's immigration forcing (`ForcedImmig`), and every
super-individual leaves at the group's Ecopath emigration rate:

```python
from pypath.ibm import VisitorSmeltIBM

visitor = VisitorSmeltIBM(
    group_index=3, n_groups=ng, params=SmeltParams.baltic_defaults(),
    arrival_ages=(2.0, 4.0),        # ages (years) of arriving fish
    cohorts_per_arrival=8,          # super-individuals per month's arrivals
)
visitor.initialize_from_ecosim(scenario.start_state.Biomass[3], {}, 200)
scenario.params.ibm_groups = {3: visitor}
output = rsim_run(scenario)
```

The group needs an immigration and an emigration rate in Ecopath. To have
the visitors arrive in some months only, force immigration with a monthly
series.

## Creating a Custom IBM Species

Subclass `IBMGroup` and implement four methods:

```python
from pypath.ibm.base import IBMGroup, IBMStepResult, SpatialContext
import numpy as np

class CustomIBM(IBMGroup):
    def __init__(self, group_index, n_groups, my_params):
        super().__init__(group_index, n_groups)
        self.my_params = my_params
        self.individuals = []

    def initialize_from_ecosim(self, biomass, params, n_super_individuals=200):
        # Create initial population matching target biomass
        ...

    def compute_step(self, prey_available, predation_pressure,
                     env_forcing, dt, spatial_context=None):
        # Run one timestep: growth, mortality, reproduction, movement
        biomass = ...
        consumption = np.zeros(self.n_groups)
        return IBMStepResult(
            biomass=biomass,
            production=0.0,
            consumption_by_prey=consumption,
            mortality_count=0.0,
            recruitment_count=0.0,
        )

    def get_aggregate_biomass(self):
        return sum(ind.weight * ind.n_represented / 1e6
                   for ind in self.individuals)

    def get_consumption_by_prey(self):
        return self._last_consumption.copy()
```

See `pypath.ibm.smelt.SmeltIBM` for a complete 530-line reference
implementation.

## Inspecting IBM State

After running, inspect the super-individual population:

```python
# Total biomass
print(f"IBM biomass: {smelt.get_aggregate_biomass():.4f} t/km2")

# Population size
print(f"Super-individuals: {len(smelt.individuals)}")

# Age distribution
ages = [ind.age for ind in smelt.individuals]
print(f"Age range: {min(ages):.1f} - {max(ages):.1f} years")

# Size distribution
weights = [ind.weight for ind in smelt.individuals]
print(f"Weight range: {min(weights):.1f} - {max(weights):.1f} g")

# Consumption breakdown
consumption = smelt.get_consumption_by_prey()
for i, c in enumerate(consumption):
    if c > 0:
        print(f"  Consumed from group {i}: {c:.6f} t/km2")
```

## Visualization in the Shiny App

The PyPath Shiny app provides a dedicated IBM page with:

- **Biomass comparison**: IBM vs standard Ecosim trajectories
- **Size distribution**: Histogram of individual body weights
- **Age structure**: Population age pyramid
- **Energy reserves**: Distribution of condition factor
- **Spatial distribution**: Patch-level biomass map (Ecospace mode)

Launch the app and navigate to Advanced > Individual-Based Model.

## References

Lantry, B. F., & Stewart, D. J. (1993). Ecological energetics of rainbow
smelt in the Laurentian Great Lakes: an interlake comparison. *Transactions
of the American Fisheries Society*, 122, 951–976.
[doi:10.1577/1548-8659(1993)122<0951:EEORSI>2.3.CO;2](https://doi.org/10.1577/1548-8659(1993)122%3C0951:eeorsi%3E2.3.co;2)
