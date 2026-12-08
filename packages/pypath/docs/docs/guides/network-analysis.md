# Ecological Network Analysis

PyPath turns a balanced Ecopath model into a flow network and computes the
indices of ecological network analysis (ENA) from it: Ulanowicz's
ascendency family, Finn's cycling indices, the average path length, the
ratios of indirect to direct flow, EwE's total system throughput and B/TST,
the food web's structure, mixed trophic impacts and keystoneness. This page says what each index is, how PyPath
computes it, what it was checked against, and where the app shows it.

The indices are in `pypath.core.indicators` and `pypath.core.analysis`
(API: [`flow_analysis`](../api/core.md#pypath.core.indicators.flow_analysis),
[`flow_analysis_from_matrix`](../api/core.md#pypath.core.indicators.flow_analysis_from_matrix),
[`system_maturity`](../api/core.md#pypath.core.indicators.system_maturity),
[`calculate_network_indices`](../api/core.md#pypath.core.analysis.calculate_network_indices)).
pypath-ewe 1.35 completed the flow network (imports, every compartment
balanced, EwE's TST); 1.36 added the cycling decomposition and the indirect /
direct ratios, and 1.37 the `integral_matrix_defined` flag. The app shows
the indices on the Analysis page's **Network Analysis** tab.

## Quick start

```python
from pypath.core.ecopath import rpath
from pypath.core.indicators import flow_analysis, system_maturity
from pypath.examples import load_example_model

model = rpath(load_example_model("Central_Baltic"))

fa = flow_analysis(model)      # FlowAnalysis: the flow-matrix indices
sm = system_maturity(model)    # SystemMaturityIndices: EwE's TST, B/TST, ...

print(f"Finn cycling index  {fa.finn_cycling_index:.3f}")
print(f"Relative ascendency {fa.relative_ascendency:.3f}")
print(f"EwE TST             {sm.total_system_throughput:.1f} t/km²/yr")
```

For the shipped Central Baltic model (1974) this gives:

| Index | Field | Value |
|---|---|---|
| Total system throughput, all flows (T..) | `fa.total_system_throughput` | 6670.2 t/km²/yr |
| Total throughflow | `fa.total_throughflow` | 5186.6 t/km²/yr |
| Ascendency | `fa.ascendency` | 13174.4 flow bits |
| Development capacity | `fa.capacity` | 33549.2 flow bits |
| Overhead | `fa.overhead` | 20374.7 flow bits |
| Relative ascendency (A/C) | `fa.relative_ascendency` | 0.393 |
| Finn cycling index (FCI) | `fa.finn_cycling_index` | 0.133 |
| Cycled throughflow (TSTc) | `fa.total_cycled_throughflow` | 689.0 t/km²/yr |
| Straight throughflow (TSTs) | `fa.total_straight_throughflow` | 4497.6 t/km²/yr |
| Finn cycling index on all flows (FCIb) | `fa.finn_cycling_index_all_flows` | 0.103 |
| Average path length (APL) | `fa.average_path_length` | 3.50 |
| Indirect / direct flow, realized | `fa.indirect_direct_ratio` | 1.50 |
| Indirect / direct flow, output oriented | `fa.indirect_direct_ratio_output` | 1.48 |
| Indirect / direct flow, input oriented | `fa.indirect_direct_ratio_input` | 2.05 |
| EwE total system throughput | `sm.total_system_throughput` | 5191.1 t/km²/yr |
| Living biomass / EwE TST (B/TST) | `sm.b_tst_ratio` | 0.0147 yr |

The groups that cycle most are the two detritus pools and microzooplankton
(`fa.node_cycled_throughflow`: water-column detritus 250.7, microzooplankton
180.6, sediment detritus 142.7 t/km²/yr).

To analyse a network that does not come from Ecopath, pass its flow matrix
to `flow_analysis_from_matrix(T, n_internal)`, laid out as described below.

## The flow network

`flow_analysis` builds the matrix with `_build_flow_matrix` and passes it to
`flow_analysis_from_matrix`.

**Layout.** `T[destination, source]`, the orientation of NetIndices' `Tij`.
Rows and columns `0 .. n_internal - 1` are the internal compartments: the
living groups, then the detritus pools (fleets are not compartments).
Ulanowicz's three boundary nodes follow:

- row `n_internal`: the respiration sink;
- row `n_internal + 1`: the export sink;
- column `n_internal + 2`: the import source.

**Flows.**

- Consumption: `DC[prey, pred] * Q[pred]`, with `Q = QB * B`. Where a
  predator's diet takes more than all of its intake from internal groups,
  the excess goes to export (logged).
- A living group's deaths and egestion, `M0 * B + Unassim * Q`, go to the
  detritus pools in its `DetFate` fractions.
- Discards go from the group to the detritus pools in the fractions of the
  fleet's `DetFate` row; landings go to export.
- Detritus a pool passes on to other pools follows the routing of the
  model's `compat` (EwE's or Rpath's).
- Respiration, `(1 - Unassim) * Q - P`, goes to the respiration sink for
  every group with consumption (`QB * B > 0`). A producer without a Q/B has
  none, so its production enters as net primary production. A producer
  given a Q/B gets respiration when that is positive, and Ecopath sends its
  egestion to detritus.
- To the export sink: landings, emigration (`Emigration` plus `EmigRate * B`),
  positive biomass accumulation, any share of deaths, egestion or discards
  that a fate leaves unrouted, and each detritus pool's remainder. A group
  or fleet whose fate row is all zero (a new model can leave it empty)
  exports all of it, as `rpath()` and EwE's Ecopath do, with a log message
  when the model has detritus groups (without any, all detritus leaves the
  system anyway). An EcoBase import whose model has detritus groups the
  importer recognises and no fate at all has each living group's and
  fleet's detritus sent to the first detritus group. The importer does not
  yet read EcoBase's group types (its `pp` field), so real imports come in
  without detritus groups and do not reach this.
- From the import column: a producer's production `PB * B` (for a producer
  given a Q/B, what it sends out: production, egestion and any positive
  respiration, which is its consumption when `(1 - Unassim) * Q >= P`), the
  share of a
  consumer's diet taken from outside the model (the diet's import row, or a
  diet column summing below 1), immigration, negative biomass accumulation
  and detritus import (`DetInput`).

With these flows every compartment of a balanced model balances (inflow,
imports included, equals outflow) as long as no flow comes out negative.
Flows that would (`M0 < 0` where EE > 1, negative respiration, a pool eaten
beyond its inflow, a diet column summing above 1) are left out and logged
with a warning, and the compartments they belong to then do not balance.

**Group order.** Ecopath balances groups in any order. `flow_analysis`
needs them in block order (living groups, then detritus, then fleets) and
raises `ValueError` otherwise: its per-compartment results, such as each
group's cycled throughflow, are indexed by position. Ecosim refuses such
models too. `finn_cycling_index`, `transfer_efficiency`, `system_maturity`
and `calculate_network_indices` work in any order: they put the model in
block order first, keeping each block's own order, which does not change
their values (they return no per-group results).

!!! note "pypath-ewe 1.37.0 and earlier"
    In these versions a producer given a Q/B imports only its production,
    so its compartment does not balance; `finn_cycling_index` and
    `system_maturity` raise for a model out of block order (and
    `calculate_network_indices` reports 0.0 for its cycling index), and
    transfer efficiency takes the first `NUM_LIVING` groups as the living
    ones.

!!! note "pypath-ewe 1.37.1 and earlier"
    In these versions the flow network sends the detritus of a group or
    fleet with no detritus fate to the first detritus pool, though the
    model's own balance exports it, and an EcoBase import is given no
    detritus fate.

## Four throughputs

Four totals carry the name "throughput" in PyPath. They measure different
things:

| Total | Where | Definition | Central Baltic |
|---|---|---|---|
| All flows, T.. | `FlowAnalysis.total_system_throughput` | every entry of the flow matrix, imports, exports and respiration included (NetIndices' `T..`) | 6670.2 |
| Total throughflow | `FlowAnalysis.total_throughflow` | the internal compartments' outflows, sinks included (NetIndices' `TST`) | 5186.6 |
| EwE TST | `SystemMaturityIndices.total_system_throughput` | consumption + exports + flows into detritus + respiration, as EwE's Ecopath Statistics report it | 5191.1 |
| Consumption + production | `NetworkIndices.total_throughput` | `Σ (QB·B + PB·B)` over the living groups | 4366.5 |

T.. is what ascendency and capacity are computed from. Total throughflow is
the denominator of Finn's cycling index and the numerator of the path
length. EwE's TST is a different sum (`ewe_total_system_throughput`): it adds
consumption, exports, flows into detritus and respiration, so it counts
discards twice (in the catch and as flow to detritus) and nets immigration
against export. For Central Baltic it comes out close to the total
throughflow, but the two are not the same quantity. The fourth is a quick
sum that no reference defines; the app shows it as "Consumption +
production, living groups".

## Ascendency, capacity and overhead

From the flow matrix, with `T_i.` the row sums (inflow to `i`), `T_.j` the
column sums (outflow from `j`) and `T..` the total, in log base 2, as
NetIndices computes them (see Ulanowicz, 2004, for the methods):

```text
Ascendency      A = Σ_ij T_ij · log2( T_ij · T.. / (T_i. · T_.j) )
Capacity        C = −Σ_ij T_ij · log2( T_ij / T.. )
Overhead        Φ = C − A
Relative ascendency = A / C
```

The units are flow × bits. Ascendency measures how organised the flows are;
overhead is the reserve of redundant, parallel and dissipative flows (on its
symmetry see Ulanowicz & Norden, 1990). Christensen (1995) discusses such
indices as measures of ecosystem maturity.

!!! note "Boundary nodes matter"
    How the boundary flows are split into nodes changes A and Φ: merging two
    kinds of export into one sink row changes the ascendency. PyPath uses one
    respiration sink, one export sink and one import source. Compare values
    across models built the same way, not with numbers from software that
    splits the boundary differently.

## Cycling: Finn's indices

Finn (1976) splits each compartment's throughflow into a cycled part (flow
that comes back to the compartment it left) and a straight part. With the
output-oriented flow intensities `G_ij = T_ij / T_j` (flow from `j` to `i`
over `j`'s throughflow, internal flows only) and the integral flow matrix
`N = (I − G)^-1`:

```text
cycled throughflow of j   = (N_jj − 1) / N_jj · T_j
TSTc  = Σ_j cycled throughflow of j          (total cycled throughflow)
TSTs  = total throughflow − TSTc             (straight throughflow)
FCI   = TSTc / total throughflow             (Finn cycling index)
FCIb  = TSTc / T..                           (the same over all flows)
```

`T_j` is the compartment's throughflow, taken as its outflow (column sum,
sinks included); at steady state it equals the inflow. FCI is the fraction
of the throughflow that is recycled: near 0 for a linear chain, larger where
detritus and microbial loops recycle material. FCIb uses all flows,
imports included, as its denominator, so it is smaller. Each compartment's
cycled throughflow is in `node_cycled_throughflow`; the entries sum to
TSTc, so each one's share is its contribution to cycling.

`finn_cycling_index(model)` returns FCI alone.

## Average path length

```text
APL = total throughflow / total imports
```

The number of compartments a unit of inflow passes through, on average,
before it leaves the system (Finn, 1976; NetIndices' `APL`). The imports are
the flows from the import column into the compartments. Without imports the
path length is not defined and is NaN. It is also
`SystemMaturityIndices.mean_path_length`.

## Indirect and direct flow

Flow between two compartments can go straight (direct) or pass through
other compartments first (indirect). Following enaR's `enaFlow` (Borrett &
Lau, 2014; on indirect effects in networks see Fath & Patten, 1999), direct
flow is `G` and indirect flow `N − I − G`:

```text
realized          = Σ (N − I − G)·z / Σ G·z        z = the model's imports (enaR ID.F)
output oriented   = Σ (N − I − G)   / Σ G          unit input to every compartment (ID.F.O)
input oriented    = Σ (N' − I − G') / Σ G'         G'_ij = T_ij / T_i, N' = (I − G')^-1 (ID.F.I)
```

A ratio above 1 means more of the flow is indirect than direct. The realized
ratio weighs the paths by where the model's own imports enter; the two
idealized ones give every compartment a unit input, the input-oriented one
with the intensities over the destination's throughflow. The realized ratio
is NaN without imports.

## When an index is not defined

- **No imports:** the average path length and the realized indirect /
  direct ratio are NaN.
- **Singular `I − G`:** a closed loop of internal flows that loses nothing
  makes `I − G` singular, so `N` does not exist. Then
  `integral_matrix_defined` is `False`: TSTc, each compartment's cycled
  throughflow, FCI and FCIb hold zeros that are not results, TSTs equals the
  total throughflow, and all three indirect / direct ratios are NaN. A
  warning is logged once. With nothing to invert (no compartment or no
  throughflow) the flag stays `True`.
- **Unbalanced matrix:** the cycling decomposition, the path length and the
  ratios assume a balanced network, as NetIndices and enaR do. A matrix
  built from a balanced Ecopath model balances unless a flow comes out
  negative (see [The flow network](#the-flow-network)); for another one PyPath takes
  each throughflow as the outflow, and the references do not define the
  result.
- **Group order:** see [The flow network](#the-flow-network).

The app's Cycling and Indirect Flow Indices card shows an undefined index as
a dash with the reason. The Flow Indices card is different: it shows Finn's
cycling index as 0.0% both when the index is zero and when it could not be
computed; the log then has a warning.

## Transfer efficiency

`transfer_efficiency(model)` (also `FlowAnalysis.transfer_efficiency`, for a
model in block order) is a
simplification by whole trophic levels: each living group goes into the bin
`floor(TL)`, and for each bin `L` from 2 upward

```text
TE[L] = consumption of bin-L groups by bin-(L+1) groups / consumption by bin-L groups
```

Groups are assigned whole trophic levels, so compare its values only with
values computed the same way. It works in any group order.
`NetworkIndices.transfer_efficiency` is the mean of the non-zero bins.

## Ecosystem maturity

`system_maturity(model)` returns `SystemMaturityIndices`, after Odum's
(1969) attributes of ecosystem development:

| Field | Definition |
|---|---|
| `total_system_throughput` | EwE's TST, as above |
| `total_biomass` | biomass of the living groups (detritus left out) |
| `b_tst_ratio` | living biomass / EwE TST, in years |
| `total_production` | `Σ PB·B` over the living groups |
| `total_respiration` | producers (type 1): `PB·B·(1 − EE)`; every other living group, mixotrophs included: `QB·B·(1 − Unassim) − PB·B` (never below 0) |
| `net_production`, `pr_ratio` | production − respiration, production / respiration |
| `mean_path_length` | Finn's average path length, as above |

EwE's TST and B/TST were checked against EwE 6.7.144. The production and
respiration totals are PyPath's own: the producer term `PB·B·(1 − EE)` is not
EwE's, and the flow matrix gives a producer without a Q/B no respiration.
Read P/R from them as a rough indicator, not as EwE's value.

## Food-web structure

`calculate_network_indices(model)` in `pypath.core.analysis` returns
`NetworkIndices`:

| Field | Definition |
|---|---|
| `n_links` | diet entries above 0 (living and detritus prey, living predators) |
| `connectance` | links / (living groups)² |
| `linkage_density` | links / living groups |
| `omnivory_index` | mean over consumers with more than one prey of the diet-weighted variance of their prey's trophic levels |
| `system_omnivory` | the same variances weighted by each consumer's consumption |
| `mean_trophic_level`, `max_trophic_level` | biomass-weighted mean, and maximum, of the living groups' trophic levels |
| `total_biomass` | living and detritus biomass |
| `total_throughput` | consumption + production of the living groups (see [Four throughputs](#four-throughputs)) |
| `transfer_efficiency` | mean of the non-zero transfer-efficiency bins |
| `finn_cycling_index` | Finn's FCI, as above |

All of them work in any group order: the structure indices pick groups by
type, and the last two are computed on the model put in block order. If
the cycling index cannot be computed it is reported as 0, with a warning.

## Mixed trophic impacts

`mixed_trophic_impacts(model)` in `pypath.core.analysis` gives the total
(direct and indirect) impact of each group on every other group, fleets
included, as Rpath 1.2.0's `MTI()` computes it (checked to 1e-7; see
below). The direct impact of group `i` on group `j` is

```text
direct[i, j] = D[i, j] - FC[j, i]
```

`D[i, j]` is the share of `j`'s diet that is `i` among the model's own
groups: the diet without its import row, each column rescaled to sum to 1
(unlike the raw `DC` the flow matrix uses; a diet of 0.35, 0.35 and 0.30
import becomes 0.5 and 0.5). A fleet's "diet" is its landings, rescaled the
same way. `FC[j, i]` is the share of `j`'s outflow that `i` takes: `i`'s
consumption of `j` (`B·QB` times the rescaled diet), or its landings plus
discards of `j` if `i` is a fleet. Detritus is never a predator. The total
impact is

```text
MTI = pinv(I - direct) - I
```

with each detritus group's impact on itself set to 0; the pseudo-inverse
uses the tolerance of R's `MASS::ginv`, as Rpath does. The result is a
matrix `[impacting, impacted]` over every group in model order;
`direct_impact_matrix(model)` returns the direct part. Positive values mean
the impacted group gains.

## Keystoneness

`keystoneness_index(model)` is Libralato et al.'s (2006) keystoneness
index, one value per group in model order:

```text
eps_i = sqrt( sum over the other living groups j of MTI[i, j]^2 )
p_i   = B_i / (total living biomass)
KS_i  = log10( eps_i * (1 - p_i) )
```

`eps_i` is the group's overall effect: its impact on itself, on detritus
and on fleets is left out. A high value marks a group whose effect is large
for its biomass. Detritus and fleets get NaN, and so does a living group
with no overall effect (its logarithm is undefined). The paper's logarithm
base was not checked; it changes the scale only, not the ranking or the
sign. Pass a computed MTI matrix as `mti=` to reuse it.

For Central Baltic the highest values are cod (the "Cod 2 / Cod 3" group,
0.011), adult sprat (-0.003) and *Pseudocalanus* (-0.229).

## What the indices were checked against

| Check | Reference | Test |
|---|---|---|
| Ascendency, capacity, overhead and relative ascendency (NetIndices' total row), T.., total throughflow, TSTc, TSTs, FCI, FCIb, APL, idealized output ratio | NetIndices 1.4.4.1 (Kones et al., 2009) on its two example networks, Takapoto and Cone Spring; relative tolerance 1e-10 | `tests/test_ena_reference.py` |
| Cycling decomposition and all three indirect / direct ratios | a two-compartment network worked by hand with enaR's definitions; the singular and no-import cases | `tests/test_ena_indirect_cycling.py` |
| The flow matrix | every compartment balances (a producer given a Q/B included), the import column holds exactly the imports, the detritus pools' EE match the model, no negative flows, discards and migration reach their pools and the boundary | `tests/test_ena_flow_balance.py` |
| Group order | the same model in block order and with its blocks interleaved two ways (four trophic levels, two detritus pools passing detritus, a mixotroph, two fleets, both `compat` values) gives the same Finn's cycling index, transfer efficiency and maturity indices to 1e-10; `flow_analysis` still refuses | `tests/test_network_indices_any_order.py` |
| Mixed trophic impacts, fleets included | Rpath 1.2.0's `MTI()` on its REco model, as shipped and with seals taking 30 % of their diet as import; relative tolerance 1e-7 | `tests/test_mti_rpath.py` |
| EwE's TST, B/TST and connectance | EwE 6.7.144's Ecopath Statistics on test models, relative tolerance 1e-6 (the databases are not in the repository; the test skips without them) | `tests/test_ewe_ecopath_stats.py` |

The NetIndices numbers are regenerated with
`tests/data/ena_reference/make_netindices_reference.R`. enaR itself was not
run: its definitions were coded and checked on the hand-worked network.
Keystoneness has not been checked against EwE's own values.

## In the app

The Analysis page's **Network Analysis** tab shows:

- **System Indices:** "Consumption + production, living groups"; EwE's total
  system throughput; living biomass / total throughput (EwE); living biomass;
  mean and maximum trophic level; mean and system omnivory.
- **Flow Indices:** Finn cycling index, mean transfer efficiency,
  connectance, linkage density, number of links.
- **Cycling and Indirect Flow Indices:** total, cycled and straight
  throughflow, FCIb, average path length and the three indirect / direct
  ratios.
- **Cycled Throughflow by Group:** for each group whose throughflow cycles,
  its cycled throughflow and its
  share of the total.

The **Trophic Impacts** tab shows the mixed trophic impacts as a heat map,
and the **Keystoneness** tab plots each living group's keystoneness against
the log of its biomass.

## References

Borrett, S. R., & Lau, M. K. (2014). enaR: An R package for Ecosystem
Network Analysis. *Methods in Ecology and Evolution*, 5, 1206–1213.
<https://doi.org/10.1111/2041-210X.12282>

Christensen, V. (1995). Ecosystem maturity — towards quantification.
*Ecological Modelling*, 77, 3–32.
<https://doi.org/10.1016/0304-3800(93)E0073-C>

Fath, B. D., & Patten, B. C. (1999). Review of the foundations of network
environ analysis. *Ecosystems*, 2, 167–179.
<https://doi.org/10.1007/s100219900067>

Finn, J. T. (1976). Measures of ecosystem structure and function derived
from analysis of flows. *Journal of Theoretical Biology*, 56, 363–380.
<https://doi.org/10.1016/S0022-5193(76)80080-X>

Kones, J. K., Soetaert, K., van Oevelen, D., & Owino, J. O. (2009). Are
network indices robust indicators of food web functioning? A Monte Carlo
approach. *Ecological Modelling*, 220, 370–382.
<https://doi.org/10.1016/j.ecolmodel.2008.10.012>

Libralato, S., Christensen, V., & Pauly, D. (2006). A method for identifying
keystone species in food web models. *Ecological Modelling*, 195,
153–171. <https://doi.org/10.1016/j.ecolmodel.2005.11.029>

Odum, E. P. (1969). The strategy of ecosystem development. *Science*,
164(3877), 262–270. <https://doi.org/10.1126/science.164.3877.262>

Ulanowicz, R. E. (2004). Quantitative methods for ecological network
analysis. *Computational Biology and Chemistry*, 28, 321–339.
<https://doi.org/10.1016/j.compbiolchem.2004.09.001>

Ulanowicz, R. E., & Norden, J. S. (1990). Symmetrical overhead in flow
networks. *International Journal of Systems Science*, 21, 429–437.
<https://doi.org/10.1080/00207729008910372>
