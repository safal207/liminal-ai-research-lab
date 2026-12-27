# Independent base R recomputation on held-out per-trajectory losses.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
readtab <- function(n, dir=2) {
  read.csv(file.path(args[dir], paste0(n, ".csv")), stringsAsFactors=FALSE,
           check.names=FALSE, na.strings="")
}
seeds <- readtab("seeds",1)
logs <- readtab("trace",1)
scores <- readtab("scores")
audit <- readtab("observer")
idx <- as.matrix(read.csv(file.path(args[2], "indices.csv"), header=FALSE))
stopifnot(identical(dim(idx),c(4000L,160L)),all(idx>=1 & idx<=160),
          nrow(seeds)==53760, nrow(logs)==9600, nrow(scores)==900, nrow(audit)==60,
          !anyDuplicated(scores[c("mode","level","window","control")]),
          !anyDuplicated(audit[c("mode","level","window")]))
mult <- t(apply(idx,1,tabulate,nbins=160))
stopifnot(all(rowSums(mult)==160))
ok <- function(x,y,tag) {
  x <- as.numeric(unlist(x,use.names=FALSE))
  y <- as.numeric(unlist(y,use.names=FALSE))
  if (length(x)!=length(y) || any(!is.finite(c(x,y))) ||
      any(abs(x-y)>1e-9+1e-11*abs(y))) stop(tag)
}
methods <- c("global_both","fast","half","inner","external","boundary","equal",
             "pooled","random","council","now","counts","recent","shuffled","scrambled","flow")
key <- function(x,y,z) paste(x,y,z,sep="/")
grouped <- function(x,tag) {
  parts <- split(x,key(x$mode,x$level,x[[tag]]))
  for (p in parts) stopifnot(identical(p$seed,247000:247159))
  parts
}
S <- grouped(seeds,"method")
G <- grouped(logs,"window")
cuts <- c("constant","same_features","same_forecast","better","tied","worse")
stopifnot(length(S)==336,length(G)==60,all(seeds$quiet+seeds$repeat_loss<=seeds$full+1e-9),
          all(seeds$alpha_sum>=0 & seeds$alpha_sum<=1100+1e-9),
          all(seeds$repeat_loss[seeds$mode=="stable"]==0),all(logs[cuts]>=0))
switches <- c(p20=20,p25=16,p40=10,p50=8,p100=4,jitter=10,stable=0)
for (i in seq_len(nrow(audit))) {
  u <- audit[i,]
  m <- u$mode
  l <- u$level
  f <- u$window
  size <- c(full=1100,repeat_loss=16*(switches[[m]]-1),quiet=700)[[f]]
  stopifnot(size>0,l %in% c("original","weak","strong"),u$steps==160*size)
  x <- sapply(methods,function(a) S[[key(m,l,a)]][[f]])
  d <- G[[key(m,l,f)]]
  stopifnot(all(rowSums(d[cuts])==size))
  ok(d$flow_loss,x[,"flow"],"ordered loss")
  ok(d$scrambled_loss,x[,"scrambled"],"permuted loss")
  for (a in c("flow","recent","council")) {
    w <- d[[paste0(a,"_alpha")]]
    stopifnot(all(w>=0 & w<=size+1e-9))
    if (f=="full") ok(w,S[[key(m,l,a)]]$alpha_sum,"mixing totals")
    ok(mean(w)/size,u[[paste0(a,"_share")]],"mixing mean")
  }
  totals <- c(cuts,"flow_loss","scrambled_loss")
  ok(colSums(d[totals]),u[totals],"binary observer")
  draws <- mult %*% x
  part <- scores[scores$mode==m & scores$level==l & scores$window==f,]
  stopifnot(nrow(part)==15)
  for (a in head(methods,-1)) {
    z <- part[part$control==a,]
    change <- (x[,a]-x[,"flow"])/size
    gain <- 100*(1-sum(x[,"flow"])/sum(x[,a]))
    limits <- quantile(100*(1-draws[,"flow"]/draws[,a]),c(.025,.975),type=7)
    ok(c(160*size,mean(x[,"flow"])/size,mean(x[,a])/size,gain,limits,
         sum(change>1e-12),sum(abs(change)<=1e-12),sum(change< -1e-12)),z[5:13],"MSE or paired interval")
  }
}
p <- subset(scores,mode=="p20" & level=="original" & window=="repeat_loss")
mix <- subset(p,control %in% c("counts","recent","shuffled"))
guard <- subset(scores,control=="global_both" & window!="repeat_loss")
core <- subset(guard,level=="original" & ((mode=="stable" & window=="full") |
                                         (mode=="p20" & window=="quiet")))
rivals <- subset(p,control %in% c("fast","half","inner","external","boundary","equal","council"))
base <- subset(p,control=="global_both")
stopifnot(nrow(core)==2,nrow(guard)==42,nrow(rivals)==7,nrow(mix)==3)
signal <- all(mix$gain_pct>=.1 & mix$low_pct>0)
balance <- all(core$gain_pct>= -1) && base$gain_pct>=2 && base$low_pct>0 &&
           p$gain_pct[p$control=="council"]>=0
adopt <- signal && balance && all(rivals$low_pct>0) && all(guard$gain_pct>= -1)
cat(R.version.string,"\n")
cat("PASS 900 paired comparisons, 60 partitions, all weights and matched wins\n")
cat("Order",signal,"balance",balance,"guard breaches",sum(guard$gain_pct < -1),"adopt",adopt,"\n")
