# Example model files (a test fixture)

Twelve groups of a coastal shelf food web as CSV files, written by
`create_example_model.py` at the root of the repository. The core tests read
this folder: a model with two producers, eight consumers, two detritus
groups, a full diet matrix and a pair of stanza rows.

It is a fixture, not a model to learn from. The models shipped with the
package are balanced and come with their Ecosim settings: see
[Example models](https://razinkele.github.io/PyPath/examples/example-models/).

## Groups

| | Group | Type |
|---|---|---|
| 1 | Phytoplankton | producer |
| 2 | Macroalgae | producer |
| 3 | Zooplankton | consumer |
| 4 | Meiobenthos | consumer |
| 5 | Benthic invertebrates | consumer |
| 6 | Small pelagics (juv) | consumer, stanza 0-11 months |
| 7 | Small pelagics (adult) | consumer, stanza 12-60 months (leading) |
| 8 | Demersal fish | consumer |
| 9 | Large pelagics | consumer |
| 10 | Seabirds | consumer |
| 11 | Detritus | detritus |
| 12 | Discards | detritus |

The diet matrix has 35 links. Living biomass is 44.85 t/km², production
3371.68 and consumption 740.80 t/km²/year.

## Files

| File | Holds | Read by |
|---|---|---|
| `model.csv` | the basic inputs of the twelve groups | `read_rpath_params` |
| `diet.csv` | diet shares, a column for each living group | `read_rpath_params` |
| `stanza_groups.csv`, `stanza_individual.csv` | the small pelagics' stanzas | `read_rpath_params(..., stanza_group_file=, stanza_file=)` |
| `landing.csv`, `discard.csv`, `discard_fate.csv`, `detritus_fate.csv` | three fleets and the fates of detritus and discards, as the script laid them out | nothing |

## Loading it

```python
from pathlib import Path

from pypath.core.ecopath import rpath
from pypath.core.params import read_rpath_params

folder = Path("packages/pypath/example_model_data")  # from the repository root
params = read_rpath_params(
    folder / "model.csv",
    folder / "diet.csv",
    stanza_group_file=folder / "stanza_groups.csv",
    stanza_file=folder / "stanza_individual.csv",
)
model = rpath(params)
print(model.NUM_GROUPS, model.NUM_LIVING)  # 12 10
```

## What the model is not

- **It has no fishery.** `model.csv` has no fleet rows and no catch columns;
  the three fleets are only in `landing.csv` and `discard.csv`, which no
  function reads. The detritus fate columns of `model.csv` are empty too.
- **It is not balanced.** Biomass, P/B, Q/B and EE are all entered for every
  group, so `rpath()` has nothing to solve and keeps the entered EE. The diet
  matrix does not bear them out: left to Ecopath, the EE of the small
  pelagics comes to 2.33 (juveniles) and 2.08 (adults).
- **Its stanza rows do not fit its biomass.** The juveniles are entered at
  0.5 t/km² and the age structure gives 0.084; `rsim_run()` warns, and runs
  the two groups without an age structure.
- **An Ecosim run from it does not hold.** Meiobenthos falls under a
  hundredth of its biomass within three years.

Tests that need a model's arrays in their real shapes use it for that.
