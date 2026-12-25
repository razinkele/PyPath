# IBM Bioenergetics & Spatial Movement Guide

Practical guide for parameterizing Individual-Based Model (IBM) groups
in PyPath, covering the Wisconsin bioenergetics model and the spatial
movement algorithm used in Ecospace simulations.

---

## 1. Wisconsin Bioenergetics Model

The IBM uses a classic **Wisconsin bioenergetics** framework
(`pypath.ibm.bioenergetics`). Each super-individual's energy budget per
timestep is:

```
net_energy = assimilated_consumption - metabolism - SDA - reproduction_cost
```

### The Energy Budget Pipeline

```
Consumption (C)
  |
  +---> Unassimilated fraction ---> lost (faeces + excretion)
  |       C x unassimilated_fraction
  |
  +---> Assimilated (A) = C x (1 - unassimilated_fraction)
  |
  +---> SDA = C x sda_fraction  (cost of digestion)
  |
  +---> Metabolism (M) = ra x weight^rb x Q10^((T-Tref)/10) x dt x 365
  |
  +---> Net = A - M - SDA
          |
          +---> If mature & net > 0: subtract reproduction_fraction x net
          |
          +---> weight_change = remaining_net / energy_density
```

### Parameter Reference

| Parameter | Symbol | Baltic Smelt | Typical Range | How to Find |
|-----------|--------|-------------|---------------|-------------|
| `ra` | Metabolic intercept | 0.0033 g O2/g/d | 0.001--0.01 | FishBase metabolism table, or Hanson et al. (1997) |
| `rb` | Metabolic weight exponent | -0.227 | -0.1 to -0.4 | Negative = larger fish have lower per-gram metabolism |
| `q10` | Temperature sensitivity | 2.1 | 1.5--3.0 | 2.0 is a safe default; cold-water fish tend toward 2.5+ |
| `t_ref` | Reference temperature | 10.0 C | Species-specific | Temperature at which `ra` was measured |
| `sda_fraction` | Specific dynamic action | 0.172 | 0.10--0.20 | ~17% of consumption; higher for protein-rich prey |
| `unassimilated_fraction` | Faecal + excretion loss | 0.27 | 0.20--0.35 | ~27% lost; varies by prey quality |
| `a_length` | Length-weight coefficient | 5.5 | Species-specific | Length (cm) = a x weight (g)^b; see the note below the table |
| `b_length` | Length-weight exponent | 0.333 | ~1/3 (isometric) | Cube root relationship for isometric growth |
| `energy_density` | Tissue energy content | 5.0 kJ/g | 3.0--7.0 | Higher for fatty species (herring ~6.5, lean whitefish ~4.0) |
| `reproduction_fraction` | Energy to gonads | 0.3 | 0.15--0.50 | Higher for capital breeders, lower for income breeders |

Length-weight tables such as FishBase's give weight from length,
W = a x L^b. The IBM takes length from weight, so `b_length` is 1 over that
b and `a_length` is (1 / a) to the power `b_length`. The smelt's 5.5 stands
for W = 0.006 x L^3: a 50 g fish is 20 cm long.

### Temperature Dependence (Q10)

The Q10 factor scales metabolic rate to the current water temperature,
`q10 ** ((temp - t_ref) / 10)`:

```python
from pypath.ibm.bioenergetics import q10_temperature_factor

print(round(q10_temperature_factor(20.0, t_ref=10.0, q10=2.1), 2))  # 2.1
print(round(q10_temperature_factor(5.0, t_ref=10.0, q10=2.1), 2))   # 0.69
```

This means:

- At `t_ref` (10 C for smelt): factor = 1.0 (no adjustment)
- At 20 C with Q10=2.1: factor = 2.1 (metabolism doubles)
- At 5 C with Q10=2.1: factor = 0.69 (metabolism drops 31%)

**Practical tip**: If your species lives in a narrow temperature range
(e.g., deep-water fish), Q10 matters less. For species with wide thermal
ranges (e.g., perch, pike), get Q10 from species-specific respirometry
studies.

### How Consumption Feeds Into Growth

In `SmeltIBM.compute_step()`, a feeding fish's timestep is, for one
immature 20 g fish in a month at 10 C:

```python
from pypath.ibm.behavior import adaptive_forage
from pypath.ibm.bioenergetics import allometric_length, growth_step
from pypath.ibm.smelt import SmeltParams

smelt_params = SmeltParams.baltic_defaults()
weight, energy_reserve, temperature, dt = 20.0, 1.0, 10.0, 1.0 / 12.0

# 1. Appetite: by weight, times the adult temperature curve (1 at 10 C)
max_consumption = 0.1 * weight**0.7 * dt * 365.0
max_consumption *= smelt_params.adult_appetite_temperature.factor(temperature)

# 2. Adaptive foraging shares it out over the prey on offer (one here)
allocation = adaptive_forage(
    {1: 15.0}, max_consumption, 14.9, smelt_params.foraging,
    cap_by_availability=False,
)

# 3. What was eaten goes through the energy budget
eaten = sum(allocation.values())
new_weight, new_reserve = growth_step(
    weight, energy_reserve, eaten, temperature, False, dt, smelt_params.bioenerg
)

# 4. Length follows the new weight
length = allometric_length(
    new_weight, smelt_params.bioenerg.a_length, smelt_params.bioenerg.b_length
)
print(round(eaten, 1), round(new_weight, 1), round(length, 1))  # 24.8 22.8 15.6
```

The fish eats 24.8 g, keeps 18.1 g after the unassimilated part, spends
4.3 g on digestion and 0.05 g on metabolism, and turns the rest into
2.8 g of growth.

The 0.7 exponent in `max_consumption` is a standard allometric scaling --
smaller fish eat more per gram than larger fish.

That is each fish's appetite. The population as a whole eats at most what is
on offer in the step: where the fish together would eat more of a prey,
every fish's intake of it is scaled down alike. Under `rsim_run` the offer
is the flow that Ecosim's feeding would give the group.

### Batch Processing (Performance)

For populations with hundreds of super-individuals, the vectorized
`growth_step_batch` processes all individuals at once using NumPy arrays
instead of a per-individual Python loop:

```python
import numpy as np

from pypath.ibm.bioenergetics import growth_step_batch

new_weights, new_energies = growth_step_batch(
    weights=np.array([5.0, 10.0, 20.0]),
    energy_reserves=np.array([0.5, 1.0, 0.2]),
    consumptions=np.array([3.0, 5.0, 1.0]),
    temperature=15.0,
    is_mature=np.array([False, True, False]),
    dt=1.0 / 12.0,
    params=smelt_params.bioenerg,
)
print(new_weights.round(2))  # [ 5.31 10.38 20.1 ]
```

`SmeltIBM.compute_step()` uses this automatically in Phase 1 (forage + grow).

### Customizing for a New Species

To parameterize for, say, **pike-perch (Sander lucioperca)** (the numbers
show the pattern; they are not a parameter set for the species):

```python
from pypath.ibm.bioenergetics import BioenergParams

pikeperch_bioenerg = BioenergParams(
    ra=0.0028,                    # Lower basal metabolism than smelt
    rb=-0.20,                     # Similar weight scaling
    q10=2.3,                      # Slightly higher temperature sensitivity
    t_ref=15.0,                   # Warmer preference species
    sda_fraction=0.15,            # Lower SDA (piscivore, efficient digestion)
    unassimilated_fraction=0.20,  # Fish prey = high assimilation
    a_length=4.6,                 # length (cm) = 4.6 x weight (g)^0.333: 46 cm at 1 kg
    b_length=0.333,               # Isometric
    energy_density=5.5,           # Slightly higher than smelt
    reproduction_fraction=0.25,   # Moderate spawner
)
```

**Where to find parameters:**

1. **FishBase** -- Search species -- Metabolism tab -- ra, rb values
2. **Hanson et al. (1997)** Wisconsin bioenergetics manual -- Q10, SDA
3. **Published bioenergetics models** -- Search "[species name]
   bioenergetics model" on Google Scholar
4. **If no data**: Use a closely related species and adjust body size
   parameters

---

## 2. Spatial Movement Algorithm

The movement system (`pypath.ibm.behavior`) uses a **score-based
stochastic patch selection** over a sparse adjacency graph.

### Movement Decision Algorithm

For each super-individual each timestep:

```
1. Get reachable patches = {current_patch} U neighbors(current_patch)
2. For each reachable patch p:
     score(p) = habitat_weight x habitat_quality[p]
              + food_weight x food_density[p]
              + predator_weight x 1/(1 + predator_density[p])
3. Normalize the scores to probabilities
4. Add the inertia (1 - base_speed) to the current patch's probability
   and normalize again
5. Stochastically select destination patch
```

### Movement Parameters

| Parameter | Baltic Smelt | Effect | Tuning Guidance |
|-----------|-------------|--------|-----------------|
| `base_speed` | 0.3 | Low = sedentary, high = mobile | 0.1 for benthic species, 0.5+ for pelagic |
| `habitat_weight` | 0.4 | Importance of habitat quality | Higher for species with strong habitat preferences |
| `food_weight` | 0.4 | Importance of food availability | Higher for actively foraging species |
| `predator_weight` | 0.2 | Importance of predator avoidance | Higher for prey species, lower for apex predators |
| `migration_temp_threshold` | 4.0 C | Temperature trigger for migration | Species-specific spawning temperature |
| `migration_months` | (3,4,5) | Months when migration is allowed | Match spawning season |

### Inertia Mechanism

The key behavioral feature is the **inertia**: after the scores are made
into probabilities, `1 - base_speed` is added to the current patch's and the
probabilities are normalized again. With `base_speed = 0.3` and patches of
equal quality:

```python
import scipy.sparse as sp

from pypath.ibm.behavior import calculate_movement_probabilities

# Four patches in a line (0-1-2-3)
adjacency = sp.csr_matrix([
    [0, 1, 0, 0],   # patch 0 connects to 1
    [1, 0, 1, 0],   # patch 1 connects to 0, 2
    [0, 1, 0, 1],   # patch 2 connects to 1, 3
    [0, 0, 1, 0],   # patch 3 connects to 2
])
equal = np.ones(4)
no_predators = np.zeros(4)

for patch in (0, 1):
    probabilities = calculate_movement_probabilities(
        patch, adjacency, equal, equal, no_predators, smelt_params.movement
    )
    print(patch, probabilities.round(2))
# 0 [0.71 0.29 0.   0.  ]
# 1 [0.2  0.61 0.2  0.  ]
```

- A fish with one neighbouring patch stays with a probability of 0.71, one
  with two neighbours 0.61
- A better neighbouring patch draws more fish: with three times the habitat
  quality in patch 2, a fish in patch 1 moves there with 0.28 and stays
  with 0.57
- Higher `base_speed` leads to more exploratory movement; at 1 there is no
  inertia

### Predator Avoidance

The sigmoid avoidance term `1/(1 + predator_density[p])`:

- When `predator_density = 0`: avoidance score = 1.0 (safe patch)
- When `predator_density = 1`: avoidance score = 0.5 (moderate risk)
- When `predator_density = 10`: avoidance score = 0.09 (high risk,
  strongly avoided)

### Adjacency Matrix Structure

The adjacency matrix is a **scipy sparse CSR matrix** representing which
patches are directly reachable, as in the example above. A run on a grid
(`rsim_run_spatial`) passes the grid's own.

### Migration Trigger

The spawning migration is gated by `should_migrate()`: true when the
temperature is above `migration_temp_threshold` in one of the
`migration_months`:

```python
from pypath.ibm.behavior import should_migrate

print(should_migrate(6.0, 4, smelt_params.movement))  # True: April, above 4 C
print(should_migrate(6.0, 7, smelt_params.movement))  # False: July is not in (3, 4, 5)
```

The gate acts in the zonal mode (`SmeltParams.zones`): mature adults for
which it is true move to zone 0, the spawning zone. On a grid it is not
used: every fish takes the movement step above at each timestep, all year.

### Adaptive Foraging (Prey Selection)

The foraging algorithm uses a **profitability-based allocation** with
availability caps:

```
profitability(prey) = (energy_content / handling_time) x available_biomass
```

Consumption is allocated proportionally to profitability. If a prey group
runs out (availability cap), surplus is redistributed to remaining prey
in a second pass. (`SmeltIBM` allocates without the cap and then caps what
the whole population eats.)

**Practical example** -- a pike-perch eating 3 prey groups. The arrays have
a position for each group of the model and none for "Outside": position `i`
is group `i + 1`.

```python
from pypath.ibm.behavior import ForagingParams

foraging_params = ForagingParams(
    energy_content=np.array([0.0, 0.0, 3.5, 4.0, 0.0, 6.0]),  # kJ/g
    #                                  gr3  gr4       gr6
    handling_time=np.array([1.0, 1.0, 1.0, 1.2, 1.0, 2.0]),   # time/g
)
on_offer = {2: 1.0, 3: 1.0, 5: 1.0}  # the same amount of groups 3, 4 and 6
shares = adaptive_forage(
    on_offer, 10.0, 40.0, foraging_params, cap_by_availability=False
)
print({position + 1: round(float(amount), 2) for position, amount in shares.items()})
# {3: 3.56, 4: 3.39, 6: 3.05}
```

With the same amount of each on offer, the profitabilities are 3.5, 3.33
and 3.0, and the pike-perch eats most of group 3, then 4, then 6. A prey
that is more plentiful gets a larger share in proportion.

### Movement Profiles for Different Species Types

**Pelagic schooling fish** (herring, sprat):

```python
from pypath.ibm.behavior import MovementParams

MovementParams(
    base_speed=0.6,          # Highly mobile
    habitat_weight=0.2,      # Less tied to bottom habitat
    food_weight=0.6,         # Strongly follows plankton patches
    predator_weight=0.2,     # School provides some protection
    migration_temp_threshold=6.0,
    migration_months=(4, 5, 6, 9, 10),  # Spring + autumn migrations
)
```

**Benthic/demersal fish** (flounder, cod):

```python
MovementParams(
    base_speed=0.15,         # Sedentary
    habitat_weight=0.6,      # Strong bottom-type preference
    food_weight=0.2,         # Feeds locally
    predator_weight=0.2,
    migration_temp_threshold=8.0,
    migration_months=(3, 4),  # Short spawning migration
)
```

**Apex predator** (pike, perch):

```python
MovementParams(
    base_speed=0.25,         # Moderate movement
    habitat_weight=0.5,      # Territory/structure dependent
    food_weight=0.4,         # Follows prey concentrations
    predator_weight=0.1,     # Low predation risk
    migration_temp_threshold=12.0,
    migration_months=(4, 5),
)
```

---

## 3. Size-Structured Predation

Predation mortality is distributed across super-individuals using a
**log-normal size selectivity** (`pypath.ibm.predation`):

```
selectivity(length) = exp(-0.5 x (ln(length / optimal_prey_length) / selectivity_sd)^2)
```

- Fish at `optimal_prey_length` get selectivity = 1.0 (maximum
  vulnerability)
- Smaller/larger fish are progressively less vulnerable
- `selectivity_sd = 0.5` (Baltic smelt default) = moderately selective
  predator

### Tuning `selectivity_sd`

| Value | Predator Type | Example |
|-------|---------------|---------|
| 0.2--0.3 | Very size-selective (gape-limited) | Small-mouthed bass, zander juveniles |
| 0.4--0.6 | Moderate selectivity (default) | Most fish predators |
| 0.8--1.0 | Generalist predator | Seals, marine mammals, cormorants |

### Predation Parameters

```python
from pypath.ibm.predation import PredationParams

PredationParams(
    optimal_prey_length=10.0,  # cm -- peak vulnerability length
    selectivity_sd=0.5,        # log-normal width
)
```

---

## 4. Reproduction

Reproduction (`pypath.ibm.reproduction`) uses a **Cushing match/mismatch
hypothesis** for larval survival:

```
survival = base_survival x exp(-0.5 x (mismatch / match_window)^2)
```

where `mismatch = |spawn_day - zooplankton_peak_day|`.

### Reproduction Parameters

| Parameter | Baltic Smelt | Description |
|-----------|-------------|-------------|
| `fecundity_coefficient` | 200.0 | Eggs per g^exponent |
| `fecundity_exponent` | 1.2 | Weight-fecundity power law exponent |
| `larval_base_survival` | 0.01 | 1% survival at perfect match |
| `zooplankton_match_window` | 15.0 days | Gaussian width of match window |
| `maturity_energy_threshold` | 0.5 | Minimum energy reserve to spawn |
| `spawning_temp_threshold` | 4.0 C | Minimum temperature for spawning |
| `larval_duration_days` | 30 | Larval phase duration |
| `recruit_weight` | 0.5 g | Weight of newly recruited individual |
| `recruit_length` | 3.0 cm | Length of newly recruited individual |

---

## 5. Practical Tips

**Choosing `n_super_individuals`**: More super-individuals = smoother
dynamics but slower. 200--500 is typical for a single species. Each
super-individual represents many real fish via `n_represented`.

**Group numbers**: `group_index` is the group's number in Ecosim, counting
from 1 (0 is "Outside"); `scenario.params.spname` lists the names in that
order. The IBM's arrays (the prey on offer, what was eaten, the foraging
parameters) have a position for each group and none for "Outside":
position `i` is group `i + 1`.

**Timestep coupling**: under `rsim_run` the IBM's `compute_step()` is called
once a month, with `dt = 1/12`, whatever the integration method. A run on a
grid (`rsim_run_spatial`) still calls it at every evaluation of the
derivative.

**Debugging**: Run with a simple 2-group model first (1 IBM group + 1
prey) to verify biomass conservation before scaling up.

**Visualization**: The Shiny app's IBM page (`pages/ibm.py`) provides
ready-made plots for biomass comparison, size distribution, age
structure, energy reserves, and spatial distribution.

---

## References

- Hanson, P.C., Johnson, T.B., Schindler, D.E., Kitchell, J.F. (1997).
  *Fish Bioenergetics 3.0*. University of Wisconsin Sea Grant Institute.
- Cushing, D.H. (1990). Plankton production and year-class strength in
  fish populations: an update of the match/mismatch hypothesis.
  *Advances in Marine Biology*, 26, 249--293.
- FishBase (https://www.fishbase.se) -- Species-specific metabolism,
  length-weight, and growth parameters.
