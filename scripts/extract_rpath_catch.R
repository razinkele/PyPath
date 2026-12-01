# REco under changing effort (x2 in years 3-5, x0.3 in years 6-8, all gears):
# biomass, catch and gear catch, RK4 and AB, for PyPath's Rpath-rule catch test.
# Usage: R_LIBS=<library with Rpath 1.2.0> Rscript scripts/extract_rpath_catch.R <outdir>
library(Rpath); library(data.table)
stopifnot(as.character(packageVersion("Rpath")) == "1.2.0")
out <- commandArgs(trailingOnly = TRUE)[1]; dir.create(out, showWarnings = FALSE)
REco <- rpath(REco.params)
for (m in c("RK4", "AB")) {
  sim <- rsim.scenario(REco, REco.params, years = 1:10)
  # effort x2 in years 3-5, x0.3 in years 6-8 (all gears)
  eff <- sim$fishing$ForcedEffort
  eff[25:60, ] <- eff[25:60, ] * 2
  eff[61:96, ] <- eff[61:96, ] * 0.3
  sim$fishing$ForcedEffort <- eff
  run <- rsim.run(sim, method = m, years = 1:10)
  write.csv(as.data.frame(run$out_Biomass), file.path(out, paste0("biomass_", m, ".csv")), row.names = FALSE)
  write.csv(as.data.frame(run$out_Catch), file.path(out, paste0("catch_", m, ".csv")), row.names = FALSE)
  write.csv(as.data.frame(run$out_Gear_Catch), file.path(out, paste0("gearcatch_", m, ".csv")), row.names = FALSE)
}
cat("Rpath", as.character(packageVersion("Rpath")), "->", out, "\n")
