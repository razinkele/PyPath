# EwE 6.7.144 oracle numbers: Black Sea EwE-F test case, Ecospace scenario 1

These numbers come from a headless run of the **unmodified** EwE 6.7.144 core (tag `v6.7.144`, commit 2165a98), run on a Windows runner with the Access Database Engine x64. The run was ewe-oracle run 43288513485 (2026-11-12), with the optional Ecospace stage (`--ecospace 1`). It used `Data/BlackSea_EwEF_testcase.eweaccdb`, sha256 e4949ea9…6c44c6d.

Following roadmap decision D3, only numbers are committed here; the harness and EwE stay outside the repo. Only the rows the tests read are kept. The full run output (area means at every step, cell maps, habitat capacity) is in the private oracle repository; see `docs/parity/ecospace_spike.md`.

| File | Rows | Content |
|---|---|---|
| `ecospace_water_cells.csv` | the 304 water cells of the 31 x 42 grid | `cEcospaceDataStructures.Depth(row, col)` > 0, after `UpdateDepthMap`; rows and columns 1-based |
| `ecospace_habcap.csv` | the 304 water cells | `HabCap(group)(row, col)` for the 22 groups after `SetHabCap` (normalised, with the low-capacity gradient); rows and columns 1-based |
| `ecospace_maps.csv` | the 304 water cells at months 1 and 12 | each group's biomass density per cell (`ecospace_maps.csv` of the run, TimeStep 1 and 12); rows and columns 1-based |
| `ecospace_steps.csv` | 120 months | each group's mean biomass density over the water cells (the run's `ecospace_steps.csv`) |
| `ecospace_calibration_links.csv` | the 52 feeding links | Ecosim's Qlink, Alink and VulArena next to Ecospace's Aspace and Vspace after `AdjustSpaceParsNew` (oracle run 43500051427, harness f9d9a6d) |
| `ecospace_calibration_groups.csv` | the 22 groups | StartBiomass, the predator index, CmCo, TotHabCap and BRatio (same run) |
| `ecospace_link_flows.csv` | months 1 and 12 | map-wide consumption per link per unit area, `ResultsRegionConsumptionPredPrey` region 0 (oracle run 43498801657, harness 4f34dbc) |
| `ecopath_stats.csv` | 3 statistics | EwE's Ecopath Statistics of the balanced model (`cCore.LoadEcopathStats`, the run's autosave): total system throughput, B/TST and connectance; read by `test_ewe_ecopath_stats.py` |
