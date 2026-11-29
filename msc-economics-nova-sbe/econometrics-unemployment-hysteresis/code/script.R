knitr::opts_chunk$set(echo = FALSE, message = FALSE, warning = FALSE,
                      fig.align = "center", out.width = "90%")
library(knitr)
library(urca)
library(lmtest)

# Numbers quoted in the text are pulled from the estimated objects by inline
# code rather than typed, so the prose cannot drift from the results.
fmt <- function(x, d = 2) formatC(x, format = "f", digits = d)
pct <- function(x) sprintf("%.0f per cent", 100 * x)

read_raw <- function(f) {
  d <- read.csv(file.path("../data/raw", f))
  d$date <- as.Date(d$date)
  d[order(d$date), c("date", "value")]
}

# The document runs either from the raw CSVs, if they are present, or from the
# .RData file supplied with it, which holds the same three monthly series. The
# results are identical; the fallback exists so that the note reproduces for a
# reader who receives only the .Rmd and the data file.
csvs <- c("US_UNRATE_monthly.csv",
          "EA_OECD_LRHUTTTTEZM156S_monthly.csv",
          "EA_ECB_LFSI_EA20_monthly.csv")

if (all(file.exists(file.path("../data/raw", csvs)))) {
  us_raw  <- read_raw(csvs[1])
  ea_raw  <- read_raw(csvs[2])
  ecb_raw <- read_raw(csvs[3])
} else {
  load("../data/dados.RData")   # supplies us_raw, ea_raw and ecb_raw
}

stopifnot(exists("us_raw"), exists("ea_raw"), exists("ecb_raw"))

# Runs on every knit. The table is reported in the appendix; the audit exists
# here to fail loudly if the raw data ever contain anything other than the one
# gap documented below.
audit <- function(d, label) {
  expected <- length(seq(min(d$date), max(d$date), by = "month"))
  na_dates <- format(d$date[is.na(d$value)], "%Y-%m")
  data.frame(
    Series           = label,
    Start            = format(min(d$date), "%Y-%m"),
    End              = format(max(d$date), "%Y-%m"),
    Months           = nrow(d),
    Gaps             = expected - nrow(d),
    `Missing values` = sum(is.na(d$value)),
    `Dates missing`  = if (length(na_dates)) paste(na_dates, collapse = ", ") else "--",
    check.names      = FALSE
  )
}

audit_tab <- rbind(
  audit(us_raw,  "US, UNRATE"),
  audit(ea_raw,  "Euro area, OECD"),
  audit(ecb_raw, "Euro area, ECB EA20")
)

stopifnot(all(audit_tab$Gaps == 0),
          audit_tab$`Dates missing`[1] == "2025-10")

# Quarterly aggregation. A quarter enters if at least `min_months` of its months
# carry a value, which retains 2025Q4 without imputing its missing October.
to_quarterly <- function(d, min_months = 2L, how = c("mean", "point")) {
  how  <- match.arg(how)
  m    <- as.integer(format(d$date, "%m"))
  y    <- as.integer(format(d$date, "%Y"))
  key  <- y * 10L + ((m - 1L) %/% 3L + 1L)
  n_ok <- ave(as.integer(!is.na(d$value)), key, FUN = sum)
  keep <- n_ok >= min_months

  if (how == "mean") {
    v <- tapply(d$value[keep], key[keep], mean, na.rm = TRUE)
  } else {
    sel <- keep & (m %% 3L == 0L) & !is.na(d$value)
    v   <- tapply(d$value[sel], key[sel], identity)
  }
  k <- as.integer(names(v))
  stopifnot(all(diff(k %/% 10L * 4L + k %% 10L) == 1L))
  ts(as.numeric(v), start = c(k[1] %/% 10L, k[1] %% 10L), frequency = 4)
}

us  <- to_quarterly(us_raw)
ea  <- to_quarterly(ea_raw)
ecb <- to_quarterly(ecb_raw)

us_m     <- window(us, start = start(ea), end = end(ea))   # matched sample
us_trunc <- window(us, end = c(2025, 3))                   # robustness, 4.5

us_point <- to_quarterly(us_raw, how = "point")
ea_point <- to_quarterly(ea_raw, how = "point")

# The monthly US series still carries the absent October 2025 observation, and
# a unit-root test cannot be run on a series with an interior gap. For the
# monthly robustness check it is therefore truncated at the last month before
# the gap. The quarterly series is unaffected: 2025Q4 is built from the two
# months that exist.
first_na <- which(is.na(us_raw$value))[1]
n_keep   <- if (is.na(first_na)) nrow(us_raw) else first_na - 1L
us_mon   <- ts(us_raw$value[1:n_keep], start = c(1948, 1), frequency = 12)
ea_mon   <- ts(ea_raw$value, start = c(1990, 7), frequency = 12)
stopifnot(!anyNA(us_mon), !anyNA(ea_mon))

save(us, us_m, us_trunc, ea, ecb, us_raw, ea_raw, ecb_raw,
     file = "../data/dados.RData")

lab <- function(x) sprintf("%dQ%d", x[1], x[2])
L   <- list(us, us_m, ea)

tab1 <- data.frame(
  Series = c("US, full", "US, matched", "Euro area"),
  Start  = sapply(L, function(s) lab(start(s))),
  End    = sapply(L, function(s) lab(end(s))),
  T      = sapply(L, length),
  Mean   = round(sapply(L, mean), 2),
  SD     = round(sapply(L, sd), 2)
)

kable(tab1, row.names = FALSE, booktabs = TRUE,
      caption = "Series, samples and descriptive statistics.")

op <- par(mfrow = c(2, 1), mar = c(3.2, 4, 2, 1), mgp = c(2.2, 0.6, 0), cex = 0.85)

w0 <- 1990.5; w1 <- 2022.75
col_us <- "grey25"; col_ea <- "firebrick"

ticks  <- seq(1950, 2025, by = 5)
labels <- ifelse(ticks %% 10 == 0, ticks, "")
events <- c("1973 oil shock" = 1973.75, "GFC 2008" = 2008.75,
            "Euro crisis" = 2011.5, "COVID" = 2020.25)

draw_axis <- function() {
  axis(1, at = ticks, labels = labels, tcl = -0.3)
  axis(1, at = seq(1950, 2025, by = 10), labels = FALSE, tcl = -0.6, lwd.ticks = 1.4)
}

plot(us, type = "n", xlim = c(1948, 2027), ylim = range(c(us, ea)),
     ylab = "Unemployment rate (%)", xlab = "", main = "Levels", xaxt = "n")
rect(w0, par("usr")[3], w1, par("usr")[4], col = "grey92", border = NA)
abline(v = events, col = "grey65", lty = 3)
abline(h = mean(us_m), lty = 2, col = col_us)
abline(h = mean(ea),   lty = 2, col = col_ea)
lines(us, lwd = 1.6, col = col_us); lines(ea, lwd = 1.6, col = col_ea)
text(events, par("usr")[4], names(events), srt = 90,
     adj = c(1.05, -0.3), cex = 0.6, col = "grey35")
draw_axis(); box()
legend("topleft", bty = "n", lwd = 1.6, col = c(col_us, col_ea),
       legend = c("United States", "Euro area"))

d_us <- diff(us); d_ea <- diff(ea)
plot(d_us, type = "n", xlim = c(1948, 2027), ylim = range(c(d_us, d_ea)),
     ylab = expression(Delta * " unemployment (pp)"), xlab = "",
     main = "First differences", xaxt = "n")
rect(w0, par("usr")[3], w1, par("usr")[4], col = "grey92", border = NA)
abline(v = events, col = "grey65", lty = 3); abline(h = 0, col = "grey60")
lines(d_us, lwd = 1.2, col = col_us); lines(d_ea, lwd = 1.2, col = col_ea)
draw_axis(); box()
par(op)

# Lag selection is made explicitly rather than delegated to the test routine.
# Residual autocorrelation is checked up to four quarters. The table is
# reported in the appendix.
# The ADF regression is fitted directly, so that a residual test can be run on
# the fitted model rather than on a summary object.
# `drop` removes the first rows so that every candidate order is estimated on
# the same observations, which makes the information criteria comparable.
adf_reg <- function(x, p, drop = 0L) {
  dx <- as.numeric(diff(x))
  d  <- data.frame(dx = dx, lev = as.numeric(head(x, -1)))
  if (p > 0) for (j in seq_len(p)) d[[paste0("dl", j)]] <- c(rep(NA, j), head(dx, -j))
  if (drop > 0) d <- d[-seq_len(drop), , drop = FALSE]
  lm(dx ~ ., data = d)
}

lag_diag <- function(x, label, lags_max = 8L, bg_order = 4L) {
  do.call(rbind, lapply(0:lags_max, function(k) {
    fit <- adf_reg(x, k, drop = lags_max)
    e   <- residuals(fit); n <- length(e)
    np  <- length(coef(fit)); rss <- sum(e^2)
    data.frame(Series = label, `diff. lags` = k,
               AIC = round(n * log(rss / n) + 2 * np, 1),
               BIC = round(n * log(rss / n) + np * log(n), 1),
               `BG p` = round(bgtest(fit, order = bg_order)$p.value, 3),
               check.names = FALSE)
  }))
}

# Selection is made on samples ending in 2019Q4 (see Section 3.2), once per
# series: the matched US sample is the same series and uses the same order.
pre19 <- function(x) window(x, end = if (frequency(x) == 12) c(2019, 12) else c(2019, 4))
pick <- function(tab) {
  ok <- tab[tab[["BG p"]] >= 0.05, ]
  ok[["diff. lags"]][which.min(ok$BIC)]
}
lag_tab <- rbind(lag_diag(pre19(us), "US, to 2019Q4"),
                 lag_diag(pre19(ea), "Euro area, to 2019Q4"))
p_us <- pick(lag_tab[lag_tab$Series == "US, to 2019Q4", ])
p_ea <- pick(lag_tab[lag_tab$Series == "Euro area, to 2019Q4", ])

# Monthly robustness rows: same rule, up to 24 lags, residual test up to 12 months.
p_us_mon <- pick(lag_diag(pre19(us_mon), "m", lags_max = 24L, bg_order = 12L))
p_ea_mon <- pick(lag_diag(pre19(ea_mon), "m", lags_max = 24L, bg_order = 12L))

# Finite-sample five per cent critical value of DF-GLS (constant case), from
# the simulated null distribution. The asymptotic value of -1.94 is too lenient
# at these sample sizes.
cv_gls <- local({
  memo <- list()
  function(n, p, reps = 2000L) {
    key <- paste(n, p)
    if (is.null(memo[[key]])) {
      set.seed(n * 100 + p)
      st <- replicate(reps, as.numeric(ur.ers(ts(cumsum(rnorm(n))), type = "DF-GLS",
                                              model = "constant", lag.max = max(p, 1L))@teststat))
      memo[[key]] <<- unname(quantile(st, 0.05))
    }
    memo[[key]]
  }
})

# Lag orders read off Table A2 (samples to 2019Q4) and fixed for every sample of
# each series: lowest BIC among orders whose Breusch-Godfrey test (order 4)
# does not reject at 5%.
p_sel <- c(us = p_us, us_m = p_us, ea = p_ea)

run_tests <- function(x, label, p) {
  adf <- ur.df(x, type = "drift", lags = p, selectlags = "Fixed")
  pp  <- ur.pp(x, type = "Z-tau", model = "constant", lags = "short")
  kp  <- ur.kpss(x, type = "mu", lags = "short")
  gls <- ur.ers(x, type = "DF-GLS", model = "constant", lag.max = max(p, 1L))

  adf_stat <- as.numeric(adf@teststat[1]); adf_cv <- adf@cval[1, "5pct"]
  pp_stat  <- as.numeric(pp@teststat);     pp_cv  <- pp@cval[1, "5pct"]
  kp_stat  <- as.numeric(kp@teststat);     kp_cv  <- kp@cval[1, "5pct"]
  gls_stat <- as.numeric(gls@teststat);    gls_cv <- cv_gls(length(x), p)

  adf_rej <- adf_stat < adf_cv
  kp_rej  <- kp_stat  > kp_cv

  reading <- if ( adf_rej && !kp_rej) "supports I(0)"
        else if (!adf_rej &&  kp_rej) "compatible with I(1)"
        else if ( adf_rej &&  kp_rej) "conflicting"
        else                          "inconclusive"

  data.frame(Series = label, T = length(x), `diff. lags` = p,
             ADF = round(adf_stat, 2), `ADF 5%` = round(adf_cv, 2),
             PP = round(pp_stat, 2),
             `DF-GLS` = round(gls_stat, 2), `GLS 5%` = sprintf("%.2f", gls_cv),
             KPSS = round(kp_stat, 3),
             Reading = reading, check.names = FALSE)
}

levels_tab <- rbind(
  run_tests(us,   "US, full",    p_sel[["us"]]),
  run_tests(us_m, "US, matched", p_sel[["us_m"]]),
  run_tests(ea,   "Euro area",          p_sel[["ea"]]))

diffs_tab <- rbind(
  run_tests(diff(us),   "US, full",    p_sel[["us"]]),
  run_tests(diff(us_m), "US, matched", p_sel[["us_m"]]),
  run_tests(diff(ea),   "Euro area",          p_sel[["ea"]]))

# KPSS with the longer automatic bandwidth, as a check on the short-bandwidth
# figures in the table.
kpss_long <- sapply(list(us, us_m, ea), function(x)
  as.numeric(ur.kpss(x, type = "mu", lags = "long")@teststat))

# DF-GLS on the common pre-pandemic window, quoted in Section 4.2.
gls_stat_of <- function(x, p) as.numeric(ur.ers(x, type = "DF-GLS", model = "constant",
                                                lag.max = max(p, 1L))@teststat)
x_us_pre <- window(us_m, end = c(2019, 4)); x_ea_pre <- window(ea, end = c(2019, 4))
rob_pre_us_gls <- gls_stat_of(x_us_pre, p_sel[["us_m"]])
rob_pre_ea_gls <- gls_stat_of(x_ea_pre, p_sel[["ea"]])
rob_pre_us_cv  <- cv_gls(length(x_us_pre), p_sel[["us_m"]])

kable(levels_tab, row.names = FALSE, booktabs = TRUE,
      caption = "Unit-root and stationarity tests, levels, with a constant and no trend. Diff. lags counts lagged first differences. The Phillips-Perron critical value equals the ADF one shown, GLS 5% is the simulated finite-sample DF-GLS value and the KPSS value is 0.463. The reading combines ADF and KPSS, the pair with opposing nulls.")

kable(diffs_tab, row.names = FALSE, booktabs = TRUE,
      caption = "Unit-root and stationarity tests, first differences.")

# Persistence is summarised twice. The sum of the autoregressive coefficients is
# the AR(1)-equivalent parameter and feeds the half-life formula used in the
# course slides; for an AR(p) with p > 1 that formula is an approximation, so
# the half-life is also read off the impulse response directly.
persistence <- function(x, label, p_ar) {
  fit <- ar.ols(x, order.max = p_ar, aic = FALSE, demean = TRUE, intercept = TRUE)
  phi <- as.numeric(fit$ar); rho <- sum(phi)
  psi <- c(1, ARMAtoMA(ar = phi, ma = 0, lag.max = 4000))
  hl_irf <- if (any(psi < 0.5)) which(psi < 0.5)[1] - 1 else NA_real_
  data.frame(Series = label, T = length(x), `AR order` = p_ar,
             `Sum of AR coef.` = round(rho, 3),
             `Half-life, formula` = round(log(0.5) / log(rho) / 4, 1),
             `Half-life, IRF` = round(hl_irf / 4, 1),
             check.names = FALSE)
}

pre <- function(x) window(x, end = c(2019, 4))

# The last two rows give the common pre-pandemic window, discussed below and
# revisited in Section 4.5.
pers_tab <- rbind(
  persistence(us,        "US, full",               p_sel[["us"]]   + 1L),
  persistence(us_m,      "US, matched",            p_sel[["us_m"]] + 1L),
  persistence(ea,        "EA",                     p_sel[["ea"]]   + 1L),
  persistence(pre(us_m), "US, matched, to 2019Q4", p_sel[["us_m"]] + 1L),
  persistence(pre(ea),   "EA, to 2019Q4",          p_sel[["ea"]]   + 1L))

rho_us_pre <- pers_tab[["Sum of AR coef."]][4]
rho_ea_pre <- pers_tab[["Sum of AR coef."]][5]

kable(pers_tab, row.names = FALSE, booktabs = TRUE,
      caption = "Estimated persistence and implied half-lives, in years. The formula column applies the AR(1) expression to the sum of the autoregressive coefficients, and the IRF column reads the half-life off the impulse response. The last two rows end in 2019Q4. EA denotes the euro area.")

roll_window <- function(x, W, p) {
  n <- length(x); tt <- as.numeric(time(x))
  do.call(rbind, lapply(1:(n - W + 1), function(s) {
    w <- ts(as.numeric(x)[s:(s + W - 1)], start = tt[s], frequency = 4)
    a <- ur.df(w, type = "drift", lags = p, selectlags = "Fixed")
    f <- ar.ols(w, order.max = p + 1L, aic = FALSE, demean = TRUE, intercept = TRUE)
    data.frame(end = tt[s + W - 1], adf = as.numeric(a@teststat[1]),
               cv = a@cval[1, "5pct"], rho = sum(as.numeric(f$ar)))
  }))
}

W  <- length(window(ea, end = c(2019, 4)))
rw <- roll_window(window(us, end = c(2019, 4)), W, p_sel[["us"]])

rej_rate  <- mean(rw$adf < rw$cv)
rej_early <- mean(rw$adf[rw$end <  2000] < rw$cv[rw$end <  2000])
rej_late  <- mean(rw$adf[rw$end >= 2000] < rw$cv[rw$end >= 2000])
rej_dec   <- tapply(rw$adf < rw$cv, floor(rw$end / 10) * 10, mean)
# Sensitivity of the rejection rate to the lag order.
rw1       <- roll_window(window(us, end = c(2019, 4)), W, p_sel[["us"]] + 1L)
rej_rate1 <- mean(rw1$adf < rw1$cv)

op <- par(mfrow = c(2, 1), mar = c(3.2, 4, 2, 1), mgp = c(2.2, 0.6, 0), cex = 0.85)
plot(rw$end, rw$adf, type = "l", lwd = 1.6, col = "grey25",
     xlab = "", ylab = "ADF statistic", main = "Test statistic by window")
abline(h = rw$cv[1], col = "firebrick", lty = 2)
text(min(rw$end), rw$cv[1], "5% critical value", col = "firebrick",
     pos = 3, cex = 0.7, offset = 0.2); box()
plot(rw$end, rw$rho, type = "l", lwd = 1.6, col = "grey25",
     xlab = "", ylab = "Sum of AR coefficients",
     main = "Persistence by window"); box()
par(op)

kable(data.frame(
  Windows = nrow(rw), `Window length` = W,
  `Rejection rate` = sprintf("%.0f%%", 100 * rej_rate),
  `Ending before 2000` = sprintf("%.0f%%", 100 * rej_early),
  `Ending 2000 or later` = sprintf("%.0f%%", 100 * rej_late),
  check.names = FALSE), row.names = FALSE, booktabs = TRUE,
  caption = "Share of rolling windows of the US series in which the unit root is rejected at five per cent.")

set.seed(706)
REPS <- 2000L
PHIS <- c(0.90, 0.95, 0.96, 0.97, 0.975, 0.98, 0.99)
TS   <- c(118, 288, 500, 1000, 2000)
LAGS <- p_sel[["ea"]]

# The augmented Dickey-Fuller regression, written out explicitly.
adf_t <- function(x, p) summary(adf_reg(x, p))$coefficients["lev", "t value"]

sim_ar1 <- function(n, phi, burn = 200L) {
  e <- rnorm(n + burn); x <- numeric(n + burn)
  for (t in 2:(n + burn)) x[t] <- phi * x[t - 1] + e[t]
  x[(burn + 1):(burn + n)]
}

cv_sim <- sapply(TS, function(n)
  quantile(replicate(REPS, adf_t(sim_ar1(n, 1), LAGS)), 0.05))
names(cv_sim) <- TS

grid <- expand.grid(T = TS, phi = PHIS)
grid$power <- mapply(function(n, phi) {
  mean(replicate(REPS, adf_t(sim_ar1(n, phi), LAGS)) < cv_sim[as.character(n)])
}, grid$T, grid$phi)

# DF-GLS power at T = 118, against its own simulated critical value, so that the
# two tests are compared at the same exact size.
gls_t <- function(x, p) as.numeric(ur.ers(ts(x), type = "DF-GLS", model = "constant",
                                          lag.max = max(p, 1L))@teststat)
cv_gls118 <- quantile(replicate(REPS, gls_t(sim_ar1(118, 1), LAGS)), 0.05)
gls_pow118 <- sapply(PHIS, function(phi)
  mean(replicate(REPS, gls_t(sim_ar1(118, phi), LAGS)) < cv_gls118))

op <- par(mar = c(4, 4, 1, 1), mgp = c(2.4, 0.7, 0), cex = 0.85)
cols <- hcl.colors(length(PHIS), "Zissou1")
plot(range(TS), c(0, 1), type = "n", log = "x",
     xlab = "Sample size T (quarters, log scale)", ylab = "Power at 5%")
abline(h = 0.8, lty = 2, col = "grey50")
for (i in seq_along(PHIS)) {
  s <- grid[grid$phi == PHIS[i], ]
  lines(s$T, s$power, lwd = 1.8, col = cols[i])
  points(s$T, s$power, pch = 16, cex = 0.6, col = cols[i])
}
legend("topleft", bty = "n", lwd = 1.8, col = cols, cex = 0.75,
       legend = sprintf("phi = %.3f", PHIS), ncol = 2)
box(); par(op)

at118  <- grid[grid$T == 118, c("phi", "power")]
needed <- sapply(PHIS, function(ph) {
  s <- grid[grid$phi == ph, ]
  if (all(s$power < 0.8)) NA_integer_ else s$T[which(s$power >= 0.8)[1]]
})

pow975 <- at118$power[which(PHIS == 0.975)]
pow95  <- at118$power[which(PHIS == 0.95)]
pow90  <- at118$power[which(PHIS == 0.90)]
gls975 <- gls_pow118[which(PHIS == 0.975)]
gls95  <- gls_pow118[which(PHIS == 0.95)]
need975 <- needed[which(PHIS == 0.975)]

kable(data.frame(
  phi = sprintf("%.3f", PHIS),
  `Half-life (years)` = round(log(0.5) / log(PHIS) / 4, 1),
  `Power at T = 118` = sprintf("%.0f%%", 100 * at118$power),
  `DF-GLS power` = sprintf("%.0f%%", 100 * gls_pow118),
  `T for 80% power` = ifelse(is.na(needed), "> 2000", needed),
  `Years of data implied` = ifelse(is.na(needed), "> 500", round(needed / 4)),
  check.names = FALSE), row.names = FALSE, booktabs = TRUE,
  caption = "Simulated power at five per cent of the augmented Dickey-Fuller test, the DF-GLS test at T = 118, and the sample size the Dickey-Fuller test needs to reach eighty per cent power, by persistence.")

pre <- function(x) window(x, end = c(2019, 4))

brief <- function(x, label, p, freq = 4) {
  a <- ur.df(x, type = "drift", lags = p, selectlags = "Fixed")
  g <- ur.ers(x, type = "DF-GLS", model = "constant", lag.max = max(p, 1L))
  g_cv <- cv_gls(length(x), p)
  f <- ar.ols(x, order.max = p + 1L, aic = FALSE, demean = TRUE, intercept = TRUE)
  rho <- sum(as.numeric(f$ar))
  data.frame(Series = label, T = length(x), phi = round(rho, 3),
             `Half-life, formula` = round(log(0.5) / log(rho) / freq, 1),
             ADF = round(as.numeric(a@teststat[1]), 2),
             `DF-GLS` = round(as.numeric(g@teststat), 2),
             `GLS 5%` = sprintf("%.2f", g_cv),
             `Rejects (ADF, GLS)` = paste(
               ifelse(as.numeric(a@teststat[1]) < a@cval[1, "5pct"], "yes", "no"),
               ifelse(as.numeric(g@teststat) < g_cv, "yes", "no"), sep = ", "),
             check.names = FALSE)
}

rob_tab <- rbind(
  brief(us,        "US, baseline",                   p_sel[["us"]]),
  brief(pre(us),   "US, to 2019Q4",                  p_sel[["us"]]),
  brief(us_trunc,  "US, to 2025Q3",                  p_sel[["us"]]),
  brief(us_point,  "US, point sampling",             p_sel[["us"]]),
  brief(us_mon,    "US, monthly, to 2025M9",         p_us_mon, freq = 12),
  brief(us_m,      "US, matched, baseline",          p_sel[["us_m"]]),
  brief(pre(us_m), "US, matched, to 2019Q4",         p_sel[["us_m"]]),
  brief(ea,        "EA, baseline",            p_sel[["ea"]]),
  brief(pre(ea),   "EA, to 2019Q4",           p_sel[["ea"]]),
  brief(ea_point,  "EA, point sampling",      p_sel[["ea"]]),
  brief(ea_mon,    "EA, monthly",             p_ea_mon, freq = 12),
  brief(ecb,       "EA, ECB EA20", p_sel[["ea"]]))

# Zivot-Andrews test: unit root against stationarity with one break in the
# intercept at an unknown date. Pre-pandemic samples, so that 2020 does not pick
# the break date.
za <- function(x, p) {
  z <- ur.za(x, model = "intercept", lag = p)
  list(stat = as.numeric(z@teststat), cv = as.numeric(z@cval[2]),
       date = lab(c(floor(time(x)[z@bpoint] + 1e-6),
                    round((time(x)[z@bpoint] %% 1) * 4) + 1)))
}
za_us  <- za(pre(us),   p_sel[["us"]])
za_usm <- za(pre(us_m), p_sel[["us_m"]])
za_ea  <- za(pre(ea),   p_sel[["ea"]])

kable(rob_tab, row.names = FALSE, booktabs = TRUE,
      caption = "Robustness. Alternative samples, aggregation rules, frequencies and euro-area series. Half-lives are in years, so that frequencies are comparable. Rejections are at five per cent, against the tabulated ADF value and the simulated finite-sample DF-GLS value (GLS 5%) for each row's sample size. Monthly rows use lag orders selected at monthly frequency. EA denotes the euro area.")

kable(audit_tab, row.names = FALSE, booktabs = TRUE,
      caption = "Raw monthly data: coverage and missing observations.")

kable(lag_tab, row.names = FALSE, booktabs = TRUE,
      caption = "Lag-order diagnostics for the augmented Dickey-Fuller regression, samples ending in 2019Q4. The diff. lags column counts lagged first differences. BG p is the p-value of a Breusch-Godfrey test for residual autocorrelation up to four quarters, and values below 0.05 indicate that the order is insufficient. All orders are estimated on a common sample, so the criteria are comparable across rows.")
