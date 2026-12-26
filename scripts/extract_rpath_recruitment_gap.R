# Rpath reference for a recruitment gap longer than a first stanza (PyPath).
#
# Rpath's own example (REco: four stocks of two stanzas each) for ten years,
# with the recruitment of Roundfish1 switched off in the run's months 1 to
# 36. Its juvenile stanza lasts 24 months, so the stanza runs out of fish,
# stays without any for thirteen months, and is entered again by recruits
# that weigh nothing in their first month. Writes the monthly out_Biomass
# of every living group and detritus pool, from rk4_run and from Adams_run,
# into
#   <output_dir>/ecosim/biomass_recruitment_gap.csv      (RK4)
#   <output_dir>/ecosim/biomass_recruitment_gap_ab.csv   (Adams-Bashforth)
#
# Which rows of ForcedRecs act in a month. Rpath 1.1.0 reads a month's
# recruitment forcing thirteen rows further down than the month: SplitUpdate
# is called with the year counted from 1 and with month + 1, and asks for row
# year * 12 + month. So the run's months 1 to 36 are rows 14 to 49, rows 1
# to 13 are never read, and in a run's last thirteen months the row asked
# for lies past the end of the group's column. The stopifnot() lines below
# fail if a later Rpath reads the forcing in its own month.
#
# The forcing is read at the group of the stock's last stanza.
#
# Usage: Rscript scripts/extract_rpath_recruitment_gap.R \
#          packages/pypath/tests/data/rpath_reference

suppressMessages({
  library(Rpath)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) args[1] else "packages/pypath/tests/data/rpath_reference"
dir.create(file.path(output_dir, "ecosim"), recursive = TRUE, showWarnings = FALSE)

years <- 10
gap <- 36          # months without recruits; the juvenile stanza lasts 24
lead <- 13         # rows between a month and the row Rpath reads for it
juv <- "JuvRoundfish1"
adult <- "AduRoundfish1"

p <- copy(REco.params)
stopifnot(p$stanzas$stindiv[Group == juv, Last] == 23)
bal <- rpath(p, eco.name = "R Ecosystem")

for (method in c("RK4", "AB")) {
  sim <- rsim.scenario(bal, p, years = 1:years)
  sim$forcing$ForcedRecs[(lead + 1):(lead + gap), adult] <- 0
  run <- rsim.run(sim, method = method, years = 1:years)
  stopifnot(run$crash_year == -1)

  keep <- seq_len(sim$params$NUM_LIVING + sim$params$NUM_DEAD) + 1
  bio <- as.data.frame(run$out_Biomass[, keep])
  colnames(bio) <- sim$params$spname[keep]
  stopifnot(!anyNA(bio), all(bio > 0))

  # The juveniles are gone in rows 24 to 37 and in no other row: the last
  # cohort leaves the stanza after month 23, and the recruits of month 37
  # have a weight from month 38 on.
  gone <- which(bio[[juv]] < 1e-20)
  stopifnot(identical(gone, 24:37))
  # ... and the stock comes back: above its base two years after the gap
  stopifnot(bio[[juv]][60] > bio[[juv]][1], bio[[adult]][nrow(bio)] > 0.8 * bio[[adult]][1])

  out <- cbind(Month = seq_len(nrow(bio)), bio)
  name <- if (method == "RK4") "biomass_recruitment_gap.csv" else "biomass_recruitment_gap_ab.csv"
  write.csv(out, file.path(output_dir, "ecosim", name), row.names = FALSE)
  cat(sprintf("-> %s (%d rows, %d groups)\n", name, nrow(bio), ncol(bio)))
}
cat("Rpath", as.character(packageVersion("Rpath")), "\n")
