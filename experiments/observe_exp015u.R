# Independent base R analysis of forecasts already recorded in the Python replay.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
readtab <- function(n, dir=2) {
  read.csv(file.path(args[dir], paste0(n, ".csv")), stringsAsFactors=FALSE,
           check.names=FALSE, na.strings="")
}
seeds <- readtab("seeds", 1)
logs <- readtab("contexts", 1)
scores <- readtab("scores")
diag <- readtab("contexts")
usage <- readtab("usage")
idx <- as.matrix(read.csv(file.path(args[2], "indices.csv"), header=FALSE))
stopifnot(identical(dim(idx), c(4000L,160L)), all(idx>=1 & idx<=160),
          nrow(seeds)==33600, nrow(logs)==13440, nrow(scores)==540, nrow(diag)==84,
          nrow(usage)==21, !anyDuplicated(scores[c("mode","level","window","control")]),
          !anyDuplicated(diag[c("mode","level","group")]), !anyDuplicated(usage[c("mode","level")]))
# Convert resamples to trajectory multiplicities. Every row still sums to 160.
mult <- t(apply(idx,1,tabulate,nbins=160))
stopifnot(all(rowSums(mult)==160))
ok <- function(x,y,tag) {
  x <- as.numeric(unlist(x, use.names=FALSE))
  y <- as.numeric(unlist(y, use.names=FALSE))
  if (length(x)!=length(y) || any(!is.finite(c(x,y))) ||
      any(abs(x-y)>1e-9+1e-11*abs(y))) stop(tag)
}
methods <- c("global_both","fast","half","inner","external","boundary",
             "equal","pooled","random","council")
groups <- c("inner","external","boundary","consensus")
key <- function(x,y,z) paste(x,y,z,sep="/")
grouped <- function(x,tag) {
  parts <- split(x,key(x$mode,x$level,x[[tag]]))
  for (p in parts) stopifnot(identical(p$seed,235000:235159))
  parts
}
S <- grouped(seeds,"method")
G <- grouped(logs,"group")
stopifnot(length(S)==210, length(G)==84, all(logs$minority_weight<=logs$steps),
          all(logs$minority_right+logs$minority_tied<=logs$steps),
          all(logs$repeat_steps<=logs$steps))
cuts <- rowSums(logs[c("cold","unchanged","better","tied","worse")])
stopifnot(all(cuts==ifelse(logs$group=="consensus",0,logs$steps)))
stats <- names(logs)[-(1:4)]
for (i in seq_len(nrow(diag))) {
  z <- diag[i,]
  d <- G[[key(z$mode,z$level,z$group)]]
  ok(colSums(d[stats]),z[stats],"observer rollup")
}
switches <- c(p20=20,p25=16,p40=10,p50=8,p100=4,jitter=10,stable=0)
for (i in seq_len(nrow(usage))) {
  u <- usage[i,]
  m <- u$mode
  l <- u$level
  methods_by_seed <- function(field) {
    sapply(methods,function(a) S[[key(m,l,a)]][[field]])
  }
  ctx <- function(field) sapply(groups,function(a) G[[key(m,l,a)]][[field]])
  ok(colMeans(methods_by_seed("alpha_sum"))/1100,u[methods],"mixing")
  lengths <- c(full=1100,repeat_loss=16*max(0,switches[[m]]-1),quiet=700)
  stopifnot(all(rowSums(ctx("steps"))==1100),
            all(rowSums(ctx("repeat_steps"))==lengths[["repeat_loss"]]))
  for (a in tail(methods,4)) {
    ok(rowSums(ctx(a)),S[[key(m,l,a)]]$full,"full context reconciliation")
    ok(ctx(a)[,4],ctx("equal")[,4],"consensus")
  }
  for (a in c("pooled","council")) {
    ok(rowSums(ctx(paste0("repeat_",a))),S[[key(m,l,a)]]$repeat_loss,"repeat reconciliation")
  }
  for (field in names(lengths)[lengths>0]) {
    x <- methods_by_seed(field)
    size <- lengths[[field]]
    draws <- mult %*% x
    part <- scores[scores$mode==m & scores$level==l & scores$window==field,]
    stopifnot(nrow(part)==9)
    for (a in head(methods,-1)) {
      z <- part[part$control==a,]
      change <- (x[,a]-x[,"council"])/size
      gain <- 100*(1-sum(x[,"council"])/sum(x[,a]))
      bounds <- quantile(100*(1-draws[,"council"]/draws[,a]),c(.025,.975),type=7)
      ok(c(160*size,mean(x[,"council"])/size,mean(x[,a])/size,gain,bounds,
           sum(change>1e-12),sum(abs(change)<=1e-12),sum(change< -1e-12)),z[5:13],"MSE or paired interval")
    }
  }
}
p <- subset(scores,mode=="p20" & level=="original" & window=="repeat_loss")
mix <- subset(p,control %in% c("equal","pooled","random"))
base <- subset(p,!control %in% mix$control)
guard <- subset(scores,control=="global_both" & window!="repeat_loss")
signal <- all(mix$gain_pct>=.10 & mix$low_pct>0)
benefit <- all(base$low_pct>0) && base$gain_pct[base$control=="global_both"]>=2
safe <- all(guard$gain_pct>= -1)
cat(R.version.string,"\n")
cat("PASS R: 540 contrasts, 84 context partitions, 21 mixing tables and matched wins\n")
cat("Signal",signal,"benefit",benefit,"safety",safe,"adopt",signal && benefit && safe,"\n")
