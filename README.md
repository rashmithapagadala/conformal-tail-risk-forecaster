# Conformal Tail-Risk Forecaster


## Question
Can distribution-free conformal calibration turn a volatility point forecast
into honest next-day return intervals and VaR thresholds, and does sizing by
interval width behave differently from sizing by the point forecast alone?

## Method
- Universe: equal-weight daily log-return portfolio of SPY, QQQ, IWM, TLT, GLD
  using Yahoo Finance adjusted prices, 2011-12-12 to 2026-12-11.
- Features known at close t: HAR-style realized variance over 1/5/21/63 days,
  EWMA variance (10- and 30-day half-lives), 21-day downside semivariance, and
  5-day mean absolute return.
- A ridge regression on log-variance features predicts next-day log variance.
  It is refit every 21 trading days on the prior 756 feature rows only, with a
  Duan smearing correction (estimated from training residuals) when converting
  predicted log-variance back to variance.
- Rolling split-conformal calibration uses the prior 504 realized standardized
  scores, |return|/sigma-hat for the two-sided 90% interval and
  loss/sigma-hat for 95%/99% VaR, with the finite-sample conformal rank
  correction. Scores enter calibration only after their outcome is realized.
- Regimes are trailing 21-day portfolio volatility percentiles over 756 days:
  low (<50th), mid (50th-80th), high (>=80th), all known at signal time.
- Sizing: point rule holds target 10% annualized vol / sigma-hat; conformal
  rule holds a 90% half-width budget / conformal half-width. Both are clipped
  to [0, 1.5], earn next-day returns, and pay 5bp on turnover.

## Results from the run saved in results/summary.json
Forecast signal dates: 2017-03-07 to
2026-12-10 (2456 forecasts).

- 90% interval coverage: **89.58%**
- Average 90% interval width: **2.55%** of price
  (median 2.44%)
- Average sigma-hat: **11.81%** annualized
- 95% VaR breaches: **130/2456**
  (5.29% vs 5% expected; Kupiec p=0.509)
- 99% VaR breaches: **25/2456**
  (1.02% vs 1% expected; Kupiec p=0.929)
- Breach clustering: P(breach95 tomorrow | breach95 today) =
  5.38% vs
  5.29% after a calm day;
  lag-1 breach autocorrelation 0.001.

| Regime | n | Coverage90 | Avg width | Breach95 | Breach99 |
|---|---:|---:|---:|---:|---:|
| high_vol | 612 | 89.71% | 3.52% | 5.23% | 1.31% |
| low_vol | 1131 | 89.57% | 2.01% | 5.13% | 0.80% |
| mid_vol | 713 | 89.48% | 2.57% | 5.61% | 1.12% |

| Rule (net 5bp turnover) | Ann. return | Ann. vol | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| Point-vol sizing | 8.71% | 10.49% | 0.80 | -20.03% |
| Conformal-width sizing | 8.55% | 10.12% | 0.81 | -19.07% |
| Buy-and-hold portfolio | 10.07% | 13.46% | 0.71 | -26.50% |

Average weights: point 0.95x,
conformal 0.92x. Average daily turnover:
point 0.050x,
conformal 0.051x.

## Run
```bash
pip install -r requirements.txt
python run.py
python -m unittest discover -s tests -v
```
`run.py` downloads Yahoo Finance data on first run and caches it in
`data/prices.csv`; outputs land in `results/`.

## Limitations
- Conformal coverage guarantees rely on exchangeability; financial returns are
  dependent and non-stationary, so rolling calibration is a practical
  adaptation, not a guarantee. Regime coverage can and does deviate.
- Next-day squared return is an extremely noisy variance proxy; the log-variance
  regression is a HAR-style approximation, not a full GARCH likelihood fit.
- Yahoo adjusted prices are public data, not institutional data. The equal-weight
  portfolio ignores rebalancing frictions inside the basket, borrow, taxes,
  slippage beyond the flat 5bp turnover charge, and execution timing.
- Sizing rules are long-only volatility targeting, not alpha signals; comparing
  Sharpe ratios without matching average exposure/volatility can mislead.
- Parameters (756-day training, 504-day calibration, 10% target vol, 1.5x cap)
  were fixed a priori a priori, not optimized; sensitivity analysis is
  required before drawing strong conclusions.
