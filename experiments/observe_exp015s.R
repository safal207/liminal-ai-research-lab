# Independent base R observer. Python supplies the raw counts and one index matrix.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
raw <- args[1]
out <- args[2]
read_table <- function(dir, name) {
  read.csv(file.path(dir, paste0(name, ".csv")), stringsAsFactors = FALSE,
           check.names = FALSE, na.strings = "")
}
events <- read_table(raw, "events")
seeds <- read_table(raw, "seeds")
timeline <- read_table(out, "switches")
coverage <- read_table(out, "coverage")
scores <- read_table(out, "summary")
activity <- read_table(out, "activity")
obs <- read_table(raw, "observer")
idx <- as.matrix(read.csv(file.path(out, "indices.csv"), header = FALSE))
stopifnot(identical(dim(idx), c(4000L,160L)), all(idx >= 1L & idx <= 160L),
          nrow(seeds)==19520, nrow(events)==43200, nrow(scores)==288,
          nrow(coverage)==120, nrow(timeline)==270, nrow(activity)==122)
ok <- function(x,y,tag) {
  if (length(x)!=length(y) || any(!is.finite(x)) || any(!is.finite(y)) ||
      max(abs(x-y))>1e-9) stop(tag)
}
key <- function(x,y,z) paste(x,y,z,sep="/")
grouped <- function(frame,name) {
  bykey <- split(frame,name)
  lapply(bykey,function(df) {
    stopifnot(identical(df$seed,211000:211159))
    df
  })
}
E <- grouped(events,key(events$level,events$step,events$method))
S <- grouped(seeds,key(seeds$mode,seeds$level,seeds$method))
stopifnot(length(E)==270,length(S)==122)
for (i in seq_len(nrow(timeline))) {
  row <- timeline[i,]
  d <- E[[key(row$level,row$step,row$method)]]
  for (field in c("targets","hits","lag_sum","wrong","new_hits")) {
    ok(sum(d[[field]]),row[[field]],field)
  }
  ok(mean(d$early)/16,row$early_mse,"event loss")
}
for (i in seq_len(nrow(activity))) {
  z <- activity[i,]
  d <- S[[key(z$mode,z$level,z$method)]]
  for (field in c("events","targets","hits","lag_sum","wrong","starts","fast",
                  "pre_starts","post_starts","second_hits")) {
    ok(sum(d[[field]]),z[[field]],field)
  }
  ok(mean(d$loss)/1100,z$mse,"total MSE")
  if (sum(d$targets)>0) ok(sum(d$lag_sum)/sum(d$targets),z$mean_lag,"lag")
  if (z$mode=="cycle") ok(mean(d$active_loss)/400,z$active_mse,"active MSE")
}
stopifnot(nrow(obs)==20L, !anyDuplicated(key(obs$level,obs$step,obs$model)))
for (i in seq_len(nrow(obs))) {
  z <- obs[i,]
  d <- E[[key(z$level,z$step,z$model)]]
  ok(sum(d$hits),z$reached,"observer hits")
  ok(sum(d$new_hits),z$launched,"observer launches")
  ok(c(z$targets-z$paired,z$paired-z$remembered,z$remembered-z$ready,
       z$ready-z$launched),c(z$stop_detector,z$stop_memory,z$stop_confirmation,z$stop_timer),
     "binary partition")
}
ci <- function(x) as.numeric(quantile(x,c(.025,.975),type=7))
samplemeans <- function(v,index) rowMeans(matrix(v[as.vector(index)],nrow=nrow(index)))
for (i in seq_len(nrow(coverage))) {
  z <- coverage[i,]
  difference <- E[[key(z$level,z$step,z$method)]]$hits-E[[key(z$level,z$step,z$control)]]$hits
  delta <- 100*difference/4
  ok(c(mean(delta),ci(samplemeans(delta,idx))),c(z$gain_pp,z$low_pp,z$high_pp),"coverage")
}
for (i in seq_len(nrow(scores))) {
  z <- scores[i,]
  loss <- function(name) {
    d <- S[[key(z$mode,z$level,name)]]
    switch(z$metric,all=d$loss,early=d$early,outside=d$loss-d$early)
  }
  a <- loss(z$method)
  b <- loss(z$control)
  early <- 16*sum(S[[key(z$mode,z$level,z$method)]]$events)
  steps <- switch(z$metric,all=176000,early=early,outside=176000-early)
  dist <- 100*(1-samplemeans(a,idx)/samplemeans(b,idx))
  ok(c(steps,sum(a)/steps,sum(b)/steps,100*(1-sum(a)/sum(b)),ci(dist)),
     c(z$steps,z$mse,z$control_mse,z$gain_pct,z$low_pct,z$high_pct),"MSE comparison")
}
# Extra exploratory contrast. Draw whole trajectories again with R's own RNG.
set.seed(1002)
resamples <- matrix(sample.int(160,4000*160,replace=TRUE),nrow=4000)
interaction_rows <- list()
for (level in c("original","weak","strong")) {
  for (t in seq(400,760,40)) {
    h <- function(arm) E[[key(level,t,paste0("adaptive_",arm))]]$hits*25
    interaction_pp <- h("both")-h("score")-h("prior")+h("old")
    bounds <- ci(samplemeans(interaction_pp,resamples))
    interaction_rows[[length(interaction_rows)+1]] <- data.frame(
      level=level,step=t,effect_pp=mean(interaction_pp),low_pp=bounds[1],high_pp=bounds[2])
  }
}
write.csv(do.call(rbind,interaction_rows),file.path(out,"interaction.csv"),
          row.names=FALSE,quote=FALSE)
cat("PASS base R: 122 totals, 270 switches, 20 observer windows, 288 MSE and 120 coverage contrasts\n")
cat(R.version.string,"\n")

# Plot directly from raw events, independently of the Python tables.
curve_pct <- function(arm) {
  vapply(seq(400,760,40), function(t) {
    d <- E[[key("original",t,paste0("adaptive_",arm))]]
    100*sum(d$hits)/sum(d$targets)
  }, numeric(1))
}
old <- curve_pct("old")
both <- curve_pct("both")
x <- seq(86,878,88)
y <- function(p) 420-2.70*p
label <- function(x,y,s,size=16,ink="#334960",anchor="start",weight=400) {
  sprintf('<text x="%g" y="%g" text-anchor="%s" font-size="%d" font-weight="%d" fill="%s">%s</text>',
          x,y,anchor,size,weight,ink,s)
}
line <- function(a,b,c,d,ink="#dae3ea",thick=1) {
  sprintf('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="%g"/>',
          a,b,c,d,ink,thick)
}
series <- function(p,color,style) {
  pts <- paste(sprintf("%g,%.3f",x,y(p)),collapse=" ")
  c(sprintf('<polyline points="%s" stroke="%s" stroke-width="3.5" stroke-dasharray="%s" fill="none"/>',
            pts,color,style),
    sprintf('<circle cx="%g" cy="%.3f" r="5" stroke="white" stroke-width="1.5" fill="%s"/>',
            x,y(p),color))
}
teal <- "#00766d"
rust <- "#ae421e"
ticks <- seq(0,100,25)
svg <- c('<svg xmlns="http://www.w3.org/2000/svg" width="960" height="532" viewBox="0 0 960 532" role="img">',
         '<title>EXP-015S. Охват ускорением при повторных сменах надёжности</title>',
         '<rect width="960" height="532" rx="14" fill="#ffffff"/>',
         '<g font-family="DejaVu Sans, Arial, sans-serif">',
         label(36,38,"Сколько улучшившихся каналов получили ускорение",26,"#102d44","start",700),
         label(36,71,"Исходный контраст · адаптивное окно · первые 16 шагов после каждой смены",17),
         line(38,106,65,106,teal,4),label(78,112,"Обе поправки",17,teal,"start",700),
         line(263,106,290,106,rust,4),label(301,112,"Исходная схема",17,rust,"start",700),
         '<rect x="151" y="146" width="46" height="279" fill="#edf3fb"/>',
         line(86,y(ticks),880,y(ticks)),label(71,y(ticks)+5,paste0(ticks,"%"),15,"#46586d","end"),
         label(x,449,1:10,16,"#334960","middle"),
         series(old,rust,"8 5"),series(both,teal,"none"),
         label(x[2]+10,y(both[2])+30,chartr(".",",",sprintf("%.1f%%",both[2])),17,teal,"start",700),
         label(x[2]+36,y(old[2])-12,sprintf("%g%%",old[2]),17,rust,"start",700),
         label(482,478,"Номер смены надёжности",16,"#334960","middle",600),
         label(36,512,"EXP-015S   /   160 парных траекторий × 4 улучшившихся канала на каждую смену",15),
         '</g></svg>')
writeLines(enc2utf8(svg),file.path(out,"coverage.svg"),useBytes=TRUE)
