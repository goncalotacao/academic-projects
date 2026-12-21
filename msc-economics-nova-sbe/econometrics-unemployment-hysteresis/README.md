# Unemployment: Hysteresis versus the Natural Rate

**Course:** Econometrics — MSc Economics, Nova SBE · November 2026 · Grade: 20/20

*Evidence from the United States and the euro area, and the power of unit-root tests in short samples.*

## Question
Does unemployment revert to a natural rate, or does it have a unit root (hysteresis)? Does the answer differ between the US and the euro area, and how much can the available samples actually say?

## Approach
- Monthly and quarterly unemployment series for the US (FRED) and the euro area (OECD, ECB), with a documented data audit
- ADF, DF-GLS (finite-sample critical values) and KPSS tests, with explicit lag selection
- **Matched-sample design:** the 79-year US series cut to the 32-year euro-area window, plus rolling US windows of equal length
- **Monte Carlo power simulations** at the estimated persistence and sample size

## Key findings
- Over ~79 years, the US rate rejects the unit root; cut to 32 years, it no longer does under ADF.
- US windows of the same length reject in only about a third of cases; simulated ADF power at this persistence and sample size is ~9%.
- Before the pandemic, US and euro-area persistence estimates are statistically indistinguishable, so the euro-area non-rejection says little about its labour market.

## Files
- `paper.pdf` — the paper
- `code/paper.Rmd` — fully reproducible paper (numbers in the text are generated inline from the estimates)
- `code/script.R` — standalone analysis script
- `data/` — raw series (CSV) and `dados.RData`

Run from the `code/` folder; the scripts read `../data/`.

**Stack:** R — urca, lmtest, knitr

## Role
Group project with Constança Fernandes, Leonor Macedo and Maria Pimentel. I did the analysis and code and wrote the paper.
