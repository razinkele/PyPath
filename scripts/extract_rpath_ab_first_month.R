# Rpath reference for the first Adams-Bashforth month (PyPath).
#
# A five-group model without stanzas whose balance is disturbed from the
# first month: the crab's other mortality is 1.5 times its base in months
# 1 to 3. Rpath marks phytoplankton, both mussel groups and detritus as
# fast (other-mortality flow above 24) and integrates the crab. Writes two
# years of monthly out_Biomass from Adams_run into
# <output_dir>/ecosim/biomass_ab_first_month.csv.
#
# Adams_run writes a month's row before its step: row m is the state after
# m - 1 months (rk4_run writes it after the step).
#
# Usage: Rscript scripts/extract_rpath_ab_first_month.R \
#          packages/pypath/tests/data/rpath_reference

suppressMessages({
  library(Rpath)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) args[1] else "packages/pypath/tests/data/rpath_reference"
dir.create(file.path(output_dir, "ecosim"), recursive = TRUE, showWarnings = FALSE)

groups <- c("Phyto", "Juv", "Adult", "Crab", "Det", "Fleet")
types <- c(1, 0, 0, 0, 2, 3)
p <- create.rpath.params(group = groups, type = types)
p$model[, Biomass := c(100, 15, 27, 1, 10, NA)]
p$model[, PB := c(50, 1.94, 1.75, 1, NA, NA)]
p$model[, QB := c(NA, 13, 8, 4, NA, NA)]
p$model[, BioAcc := c(0, 0, 0, 0, 0, NA)]
p$model[, Unassim := c(0, 0.2, 0.2, 0.2, 0, NA)]
p$model[, Det := c(1, 1, 1, 1, 0, 1)]
p$model[, Fleet := c(0, 0, 0, 0, 0, NA)]
p$model[, Fleet.disc := c(0, 0, 0, 0, 0, NA)]
p$diet[Group == "Phyto", Juv := 1]
p$diet[Group == "Phyto", Adult := 1]
p$diet[Group == "Juv", Crab := 0.5]
p$diet[Group == "Adult", Crab := 0.5]

bal <- rpath(p, eco.name = "five groups")
sim <- rsim.scenario(bal, p, years = 1:2)
fast <- as.character(sim$params$spname)[as.numeric(sim$params$NoIntegrate) == 0]
stopifnot(identical(fast, c("Outside", "Phyto", "Juv", "Adult", "Det")))
sim <- adjust.forcing(sim, "ForcedMort", "Crab", sim.year = 1, sim.month = 1:3, value = 1.5)
run <- rsim.run(sim, method = "AB", years = 1:2)

bio <- as.data.frame(run$out_Biomass[, 1:6])
colnames(bio) <- sim$params$spname[1:6]
out <- cbind(Month = seq_len(nrow(bio)), bio)
file <- file.path(output_dir, "ecosim", "biomass_ab_first_month.csv")
write.csv(out, file, row.names = FALSE)

# Guard against a reference that does not move
stopifnot(abs(run$out_Biomass[2, "Crab"] / run$out_Biomass[1, "Crab"] - 1) > 0.01)
cat(sprintf("-> %s (%d rows)\n", basename(file), nrow(bio)))
cat("Rpath", as.character(packageVersion("Rpath")), "\n")
