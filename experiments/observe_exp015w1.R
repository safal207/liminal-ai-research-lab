# EXP-015W.1 -- base R reconciliation, without Python's grouping code.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
options(stringsAsFactors = FALSE, warn = 2)
read_table <- function(dir, name) {
  path <- file.path(dir, name)
  con <- if (endsWith(path, ".gz")) gzfile(path, "rt") else file(path, "rt")
  on.exit(close(con))
  read.csv(con, check.names = FALSE, stringsAsFactors = FALSE)
}
close_enough <- function(a, b) {
  stopifnot(length(a) == length(b), all(is.finite(a)), all(is.finite(b)),
            all(abs(a - b) <= 1e-8 + 1e-10 * abs(b)))
}
raw <- read_table(args[1], "seeds.csv")
e <- read_table(args[2], "episodes.csv.gz")
m <- read_table(args[2], "manifest.csv.gz")
obs <- read_table(args[2], "observer.csv")
s <- read_table(args[2], "summary.csv")
key <- function(x) paste(x$mode, x$level, x$seed, sep = ".")
group <- function(x) paste(x$mode, x$level, x$window, sep = ".")
tags <- paste0("EXP-015W.", key(e))
stopifnot(nrow(raw) == 53760, nrow(e) == 12480, nrow(obs) == 78,
          nrow(m) == 3360, nrow(s) == 1, all(is.finite(m$bytes)), all(m$bytes > 0),
          !anyDuplicated(m$run_id), all(grepl("^[0-9a-f]{64}$", m$sha256)),
          all(m$max_sse_delta <= 1e-9), !anyDuplicated(paste(tags, e$window)),
          setequal(tags, m$run_id), setequal(e$seed, 259000:259159),
          all(m$checks == 4L * as.integer(table(tags)[m$run_id])),
          s$runs == nrow(m), s$bytes == sum(m$bytes), s$sse_checks == sum(m$checks),
          s$max_sse_delta == max(m$max_sse_delta),
          s$decisions == sum(e$steps[e$window == "full"]), s$events == 2 * s$decisions,
          sum(m$checks) == 49920, s$decisions == 3696000, all(e$steps > 0),
          all(e$veto >= e$after_reset), all(e$after_reset >= 0),
          all(e$veto <= e$steps), all(e$helped + e$tied + e$hurt == e$veto),
          all(e$saved >= 0), all(e$lost >= 0))
close_enough(e$v_loss - e$w_loss, e$saved - e$lost)

# Match by name, never by CSV row order. Stable has no switch windows.
windows <- c("full", "quiet", "first", "repeat_loss")
for (method in c("flow", "consequence")) {
  archive <- raw[raw$method == method, ]
  stopifnot(nrow(archive) == 3360, !anyDuplicated(key(archive)))
  ij <- cbind(match(key(e), key(archive)), match(e$window, windows))
  stopifnot(!anyNA(ij))
  expected <- as.matrix(archive[, windows])[ij]
  actual <- if (method == "flow") e$all_v_loss else e$all_w_loss
  close_enough(actual, expected)
}
stopifnot(!anyDuplicated(group(obs)), setequal(group(obs), group(e)))
fields <- names(e)[5:ncol(e)]
stopifnot(identical(fields, names(obs)[5:ncol(obs)]))
for (i in seq_len(nrow(obs))) {
  z <- e[group(e) == group(obs)[i], ]
  stopifnot(nrow(z) == 160, setequal(z$seed, 259000:259159),
            obs$active_seeds[i] == sum(z$veto > 0))
  close_enough(colSums(z[, fields]), unlist(obs[i, fields], use.names = FALSE))
}
cat("PASS base R: 24960 V/W sums vs W, 12480 per-window rows and 78 groups\n")
print(obs[obs$level == "original" & obs$mode %in% c("p20","stable"),
          c("mode","window","active_seeds","veto","after_reset","helped","tied","hurt","saved","lost")],
      row.names = FALSE)
