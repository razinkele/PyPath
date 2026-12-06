# Writes netindices_reference.json: the two example networks shipped with the
# R package NetIndices (Kones, Soetaert, van Oevelen & Owino 2009) and the
# package's own indices for them, used by tests/test_ena_reference.py.
# Run in this folder: Rscript make_netindices_reference.R
# (needs NetIndices and jsonlite from CRAN).

suppressMessages(library(NetIndices)); library(jsonlite)
data(Takapoto); data(Conesprings)
tk_args <- list(Import="CO2", Export=c("CO2","Sedimentation","Grazing"))
cs_args <- list(Import="Inflows", Export=c("Export","Dissipation"))
out <- list(
  takapoto=list(
    flow=Takapoto, rows=rownames(Takapoto), cols=colnames(Takapoto),
    gen=do.call(GenInd, c(list(Flow=Takapoto), tk_args)),
    asc=AscInd(Takapoto, Import="CO2", Export=c("CO2","Sedimentation","Grazing"), Dissipation="CO2"),
    path=do.call(PathInd, c(list(Flow=Takapoto), tk_args))[c("TSTC","TSTS","FCI","FCIb","APL")],
    env=do.call(EnvInd, c(list(Flow=Takapoto), tk_args))["ID"]),
  conesprings=list(
    tij=Conesprings, rows=rownames(Conesprings), cols=colnames(Conesprings),
    gen=do.call(GenInd, c(list(Tij=Conesprings), cs_args)),
    asc=AscInd(Tij=Conesprings, Import="Inflows", Export=c("Export","Dissipation"), Dissipation="Dissipation"),
    path=do.call(PathInd, c(list(Tij=Conesprings), cs_args))[c("TSTC","TSTS","FCI","FCIb","APL")],
    env=do.call(EnvInd, c(list(Tij=Conesprings), cs_args))["ID"]))
out$takapoto$gen <- out$takapoto$gen[sapply(out$takapoto$gen, length)==1]
out$conesprings$gen <- out$conesprings$gen[sapply(out$conesprings$gen, length)==1]
out$takapoto$asc <- as.data.frame(out$takapoto$asc); out$conesprings$asc <- as.data.frame(out$conesprings$asc)
out$meta <- list(netindices=as.character(packageVersion("NetIndices")), r=R.version.string)
writeLines(toJSON(out, digits=NA, auto_unbox=TRUE, rownames=TRUE, pretty=TRUE), "netindices_reference.json")
