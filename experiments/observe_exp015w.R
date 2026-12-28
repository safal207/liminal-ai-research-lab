# Independent base R analysis of paired, per-trajectory loss sums.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
readtab <- function(n, dir=2) {
  read.csv(file.path(args[dir], paste0(n, ".csv")), stringsAsFactors=FALSE,
           check.names=FALSE, na.strings="")
}
seeds <- readtab("seeds",1)
logs <- readtab("trace",1)
grid <- readtab("calibration",1)
scores <- readtab("scores")
audit <- readtab("observer")
decision <- readtab("decisions")
idx <- as.matrix(read.csv(file.path(args[2],"indices.csv"), header=FALSE))
stopifnot(identical(dim(idx),c(4000L,160L)),all(idx>=1 & idx<=160),
          nrow(seeds)==53760,nrow(logs)==12480,nrow(scores)==1170,nrow(audit)==78,
          nrow(grid)==87,nrow(decision)==1,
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
gates <- c("cap","unsigned","random_sign","last","cumulative","consequence")
for (name in gates) {
  g <- grid[grid$method==name,]
  ok(g$parameter,if(name=="cap") (0:16)/16 else c(0,2^(-6:6)),"calibration grid")
  good <- g$worst_excess_pct<=.75
  win <- which.min(ifelse(good,round(g$mean_ratio,12),Inf))
  stopifnot(all(g$eligible==good),sum(g$selected)==1,g$selected[win]==1)
}
methods <- c("global_both","fast","half","inner","external","boundary","equal",
             "council","counts","flow",gates)
key <- function(x,y,z) paste(x,y,z,sep="/")
grouped <- function(x,tag) {
  parts <- split(x,key(x$mode,x$level,x[[tag]]))
  for (p in parts) stopifnot(identical(p$seed,259000:259159))
  parts
}
S <- grouped(seeds,"method")
G <- grouped(logs,"window")
cuts <- c("no_proposal","retained","same_forecast","better","tied","worse")
stopifnot(length(S)==336,length(G)==78,
          all(seeds$quiet+seeds$first+seeds$repeat_loss<=seeds$full+1e-9),
          all(seeds$repeat_loss[seeds$mode=="stable"]==0),all(seeds$first[seeds$mode=="stable"]==0),
          all(logs[cuts]>=0),all(logs$w_high<=logs$v_high),
          all(logs$w_weight<=logs$v_weight+1e-9),all(logs$high_lost<=logs$lost+1e-9),
          all(logs$high_saved<=logs$saved+1e-9))
switches <- c(p20=20,p25=16,p40=10,p50=8,p100=4,jitter=10,stable=0)
for (i in seq_len(nrow(audit))) {
  u <- audit[i,]
  m <- u$mode
  l <- u$level
  f <- u$window
  size <- c(full=1100,quiet=700,first=16*min(1,switches[[m]]),
            repeat_loss=16*(switches[[m]]-1))[[f]]
  stopifnot(size>0,l %in% c("original","weak","strong"),u$steps==160*size)
  x <- sapply(methods,function(a) S[[key(m,l,a)]][[f]])
  d <- G[[key(m,l,f)]]
  stopifnot(all(rowSums(d[cuts])==size),all(d$v_high<=size),all(d$v_weight<=size+1e-9))
  ok(d$v_loss,x[,"flow"],"V loss")
  ok(d$w_loss,x[,"consequence"],"W loss")
  ok(d$v_loss-d$w_loss,d$saved-d$lost,"net savings")
  totals <- names(d)[-(1:4)]
  ok(colSums(d[totals]),u[totals],"binary observer")
  draws <- mult %*% x
  part <- scores[scores$mode==m & scores$level==l & scores$window==f,]
  stopifnot(nrow(part)==15)
  for (a in head(methods,-1)) {
    z <- part[part$control==a,]
    change <- (x[,a]-x[,"consequence"])/size
    gain <- 100*(1-sum(x[,"consequence"])/sum(x[,a]))
    limits <- quantile(100*(1-draws[,"consequence"]/draws[,a]),c(.025,.975),type=7)
    ok(c(160*size,mean(x[,"consequence"])/size,mean(x[,a])/size,gain,limits,
         sum(change>1e-12),sum(abs(change)<=1e-12),sum(change< -1e-12)),z[5:13],"MSE or paired interval")
  }
}
p <- subset(scores,mode=="p20" & level=="original" & window=="repeat_loss")
mix <- subset(p,control %in% c("cap","unsigned","random_sign"))
guard <- subset(scores,control=="global_both" & window %in% c("full","quiet"))
core <- subset(scores,level=="original" & ((mode=="stable" & window=="full") |
                                         (mode=="p20" & window=="quiet")))
rivals <- subset(p,control %in% c("fast","half","inner","external","boundary","equal","council"))
base <- subset(p,control=="global_both")
flow <- subset(p,control=="flow")
first <- subset(scores,control=="flow" & window=="first")
stopifnot(nrow(core)==30,nrow(guard)==42,nrow(rivals)==7,nrow(mix)==3,nrow(first)==18)
signal <- all(mix$gain_pct>=.1 & mix$low_pct>0) && all(core$low_pct[core$control=="flow"]>0)
balance <- all(core$gain_pct[core$control=="global_both"]>= -1) &&
           base$gain_pct>=2 && base$low_pct>0 && p$gain_pct[p$control=="council"]>=0
speed <- flow$gain_pct>= -1 && flow$low_pct> -1
better <- all(rivals$low_pct>0)
adopt <- signal && balance && speed && better && all(guard$gain_pct>= -1)
ok(c(balance,speed,signal,better,sum(guard$gain_pct < -1),sum(first$gain_pct < -1),adopt),
   decision,"decision")
cat(R.version.string,"\n")
cat("PASS 87 calibration entries, 1170 paired comparisons, 78 partitions, decisions\n")
print(decision)
