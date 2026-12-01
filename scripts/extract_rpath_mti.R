# Mixed trophic impacts from Rpath 1.2.0 (its MTI() matches EwE since 1.2.0),
# for PyPath's mixed_trophic_impacts tests.
#
# Usage: R_LIBS=<library with Rpath 1.2.0> Rscript scripts/extract_rpath_mti.R <outdir>
#
# Two cases on Rpath's own REco.params (no stanza calculation, as rpath()):
#   reco         as shipped (its Import row is empty)
#   reco_import  Seals take 30 % of their diet as import (the rest scaled by
#                0.7), so the import row's removal and renormalisation count
# For each case: mti_<case>.csv (rows impacting, columns impacted, all groups
# in model order), inputs_<case>.csv (B, QB, landings, discards per group) and
# diet_<case>.csv (the diet the case was balanced with).

library(Rpath)
library(data.table)

args <- commandArgs(trailingOnly = TRUE)
outdir <- if (length(args) > 0) args[1] else "."
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
stopifnot(as.character(packageVersion("Rpath")) == "1.2.0")

write_case <- function(params, name) {
  model <- rpath(params)
  mti <- MTI(model, params)
  write.csv(mti, file.path(outdir, paste0("mti_", name, ".csv")))
  inputs <- data.frame(
    Group = model$Group,
    Type = model$type,
    Biomass = model$Biomass,
    QB = model$QB,
    Landings = rowSums(model$Landings),
    Discards = rowSums(model$Discards)
  )
  write.csv(inputs, file.path(outdir, paste0("inputs_", name, ".csv")),
            row.names = FALSE)
  write.csv(params$diet, file.path(outdir, paste0("diet_", name, ".csv")),
            row.names = FALSE)
}

reco <- copy(REco.params)
write_case(reco, "reco")

imported <- copy(REco.params)
seals <- imported$diet[["Seals"]]
seals <- ifelse(is.na(seals), NA, seals * 0.7)
seals[imported$diet$Group == "Import"] <- 0.3
imported$diet[, Seals := seals]
write_case(imported, "reco_import")

cat("Rpath", as.character(packageVersion("Rpath")), "MTI written to", outdir, "\n")
