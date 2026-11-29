# Forecasting Overnight Stays in Sweden

**Course:** Forecasting Methods — NOVA IMS · May 2025

Box-Jenkins analysis of monthly overnight stays in Sweden (Eurostat), with a training set up to December 2019 and an out-of-sample test set from January 2020 to December 2024.

## Approach
Variance stabilization, decomposition and seasonal diagnostics, unit-root testing and differencing, estimation and comparison of seasonal ARIMA models, residual diagnostics and forecast accuracy evaluation.

## Result
**ARIMA(1,0,1)(1,1,1)[12]** was selected for its low forecast error and well-behaved residuals. It overestimates during COVID-19 (outside the training data) but aligns well with post-pandemic values.

## Files
- `forecasting.pdf` — rendered report
- `forecasting.Rmd` — full analysis (R Markdown)
- `data.RData` — dataset

**Stack:** R — fable, feasts, tsibble, urca, tidyverse

## Role
Sole developer of the analysis and code. Submitted as a group project (team: Francisco Ferreira, Gonçalo Tacão, Pedro Silva).
