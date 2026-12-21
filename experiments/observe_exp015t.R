# Base R check of intervals, event partitions and the decision on the raw paired runs.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
readtab <- function(n, dir=2) {
  read.csv(file.path(args[dir], paste0(n, ".csv")), stringsAsFactors=FALSE,
           check.names=FALSE, na.strings="")
}
raw <- readtab("seeds", 1)
ev <- readtab("events", 1)
scores <- readtab("scores")
diag <- readtab("diagnosis")
diffs <- readtab("contrast")
ix <- as.matrix(read.csv(file.path(args[2], "indices.csv"), header=FALSE))
stopifnot(identical(dim(ix), c(4000L,160L)), all(ix>=1 & ix<=160),
          nrow(raw)==10080, nrow(ev)==65280, nrow(scores)==21, nrow(diag)==90,
          nrow(diffs)==3, !anyDuplicated(scores[c("mode","level")]),
          !anyDuplicated(diag[c("mode","level","method","gap")]))
ok <- function(x,y,tag) {
  x <- as.numeric(unlist(x, use.names=FALSE))
  y <- as.numeric(unlist(y, use.names=FALSE))
  if (length(x)!=length(y) || any(!is.finite(c(x,y))) || max(abs(x-y))>1e-9) stop(tag)
}
boot <- function(x) c(mean(x), rowMeans(matrix(x[as.vector(ix)], nrow=4000)))
gain <- function(both,old) 100*(1-boot(both)/boot(old))
interval <- function(x) c(x[1], quantile(x[-1], c(.025,.975), type=7))
key <- function(x,y,z) paste(x,y,z,sep="/")
S <- split(raw, key(raw$mode, raw$level, raw$method))
E <- split(ev, key(ev$mode, ev$level, ev$method))
fields <- c("hit","new","wrong","lag","detector","memory","admission","local","timer")
stopifnot(length(S)==63, length(E)==36, all(ev$new<=ev$hit), all(ev$hit<=4),
          all(ev$wrong<=4), all(ev$lag<=64), all(ev$lag>=16*(4-ev$hit)),
          all(rowSums(ev[c("new",fields[5:9])])==4))
for (i in seq_len(nrow(diag))) {
  z <- diag[i,]
  d <- E[[key(z$mode,z$level,z$method)]]
  d <- d[d$ordinal>1,]
  if (z$gap!="all") d <- d[d$gap==as.integer(z$gap),]
  ok(c(4*nrow(d),colSums(d[fields])),z[c("targets",fields)],"observer partition")
}
bycase <- list()
for (i in seq_len(nrow(scores))) {
  z <- scores[i,]
  m <- z$mode
  l <- z$level
  group <- function(name) {
    d <- S[[key(m,l,name)]]
    stopifnot(identical(d$seed,223000:223159))
    d
  }
  a <- group("global_both")
  b <- group("global_old")
  mem <- group("memory")
  g <- gain(a$loss,b$loss)
  ok(c(mean(b$loss),mean(a$loss),mean(mem$loss))/1100,
     z[c("old_mse","both_mse","memory_mse")],"MSE")
  ok(interval(g),z[c("gain_pct","low_pct","high_pct")],"full bootstrap")
  safe <- g[1] >= -1
  if (m=="stable") {
    ok(sum(a$starts),z$pre_or_stable,"stable")
    safe <- safe && sum(a$starts)<=176 && sum(a$loss)<=1.01*sum(mem$loss)
    stopifnot(z$switches==0, is.na(z$useful), is.na(z$both_cov), is.na(z$early_gain))
  } else {
    k <- if (m=="jitter") 10 else 400/as.integer(substring(m,2))
    stopifnot(k==z$switches)
    inspect <- function(d) {
      f <- E[[key(m,l,d$method[1])]]
      stopifnot(identical(f$seed,rep(223000:223159,each=k)),
                all(f$ordinal==rep(seq_len(k),160)))
      times <- matrix(f$step,nrow=k)
      gaps <- apply(times,2,diff)
      stopifnot(all(times[1,]==400), all(times[k,]<=784), all(gaps>=16),
                all(rbind(0,gaps)==matrix(f$gap,nrow=k)))
      if (m=="jitter") {
        stopifnot(all(times[k,]==760),all(apply(gaps,2,sort)==seq(20,60,5)))
      } else {
        stopifnot(all(gaps==400/k))
      }
      ok(colSums(matrix(f$early,nrow=k)),d$early,"event rollup")
      rates <- function(v) 25*colMeans(matrix(v,nrow=k)[-1,,drop=FALSE])
      list(h=rates(f$hit),w=rates(f$wrong),times=times)
    }
    aa <- inspect(a)
    bb <- inspect(b)
    stopifnot(identical(aa$times,bb$times))
    early <- gain(a$early,b$early)
    ok(c(mean(b$early),mean(a$early))/(16*k),z[c("old_early","both_early")],"early loss")
    ok(interval(early),z[c("early_gain","early_low","early_high")],"early bootstrap")
    ok(c(mean(bb$h),mean(aa$h),mean(bb$w),mean(aa$w),sum(a$pre),sum(a$post)),
       z[c("old_cov","both_cov","old_wrong","both_wrong","pre_or_stable","post")],"rates")
    ok(interval(boot(aa$h-bb$h)),z[c("delta_pp","cov_low","cov_high")],"coverage bootstrap")
    safe <- safe && sum(a$pre)<=48 && sum(a$post)<=64 && mean(aa$w)<=5
    useful <- g[1]>=2 && early[1]>=2 && interval(g)[2]>0 && interval(early)[2]>0 && mean(aa$h)>=65
    stopifnot(z$useful==as.integer(useful))
    bycase[[paste(m,l)]] <- list(g=g,h=boot(aa$h))
  }
  stopifnot(z$safe==as.integer(safe))
}
for (i in seq_len(nrow(diffs))) {
  z <- diffs[i,]
  a <- bycase[[paste("jitter",z$level)]]
  b <- bycase[[paste("p40",z$level)]]
  ok(c(interval(a$g-b$g),interval(a$h-b$h)),z[-1],"matched schedule contrasts")
}
cat(R.version.string,"\n")
cat("PASS R: 21 conditions, 90 partitions, 3 paired schedule contrasts and decision flags\n")
