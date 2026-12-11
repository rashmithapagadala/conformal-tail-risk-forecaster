from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.model import (
    TICKERS, add_conformal, breach_diagnostics, load_prices, make_features,
    performance, position_weights, strategy_returns, walk_forward_sigma,
)

ROOT = Path(__file__).parent


def regime_labels(returns: pd.Series) -> pd.Series:
    vol21 = returns.rolling(21).std() * np.sqrt(252)
    pct = vol21.rolling(756).apply(lambda x: (x <= x[-1]).mean(), raw=True)
    labels = pd.Series("mid_vol", index=returns.index, dtype=object)
    labels[pct < 0.50] = "low_vol"
    labels[pct >= 0.80] = "high_vol"
    labels[pct.isna()] = np.nan
    return labels


def main() -> None:
    prices = load_prices(ROOT / "data" / "prices.csv")
    asset_returns = np.log(prices).diff().dropna()
    portfolio = asset_returns[TICKERS].mean(axis=1).rename("portfolio")
    features = make_features(portfolio)
    sigma = walk_forward_sigma(features, portfolio)

    forecasts = pd.DataFrame({
        "sigma_hat": sigma,
        "next_return": portfolio.shift(-1).reindex(sigma.index),
        "regime": regime_labels(portfolio).reindex(sigma.index),
    }).dropna()
    df = add_conformal(forecasts)
    df["covered90"] = (df["next_return"] >= df["lower90"]) & (df["next_return"] <= df["upper90"])
    df["breach95"] = -df["next_return"] > df["var95"]
    df["breach99"] = -df["next_return"] > df["var99"]

    weights = position_weights(df)
    strat = strategy_returns(df, weights, cost_bps=5.0)
    perf_cols = ["point", "conformal", "buyhold"]
    perf = performance(strat[perf_cols])

    coverage_by_regime = {}
    for regime, group in df.groupby("regime"):
        coverage_by_regime[str(regime)] = {
            "n": int(len(group)),
            "coverage90": float(group["covered90"].mean()),
            "avg_width90_pct": float(group["width90"].mean() * 100),
            "breach95_rate": float(group["breach95"].mean()),
            "breach99_rate": float(group["breach99"].mean()),
        }

    summary = {
        "tickers": TICKERS,
        "price_period": [str(prices.index.min().date()), str(prices.index.max().date())],
        "forecast_period_signal_dates": [str(df.index.min().date()), str(df.index.max().date())],
        "n_forecasts": int(len(df)),
        "coverage90": float(df["covered90"].mean()),
        "avg_width90_pct": float(df["width90"].mean() * 100),
        "median_width90_pct": float(df["width90"].median() * 100),
        "avg_sigma_hat_ann_pct": float(df["sigma_hat"].mean() * np.sqrt(252) * 100),
        "coverage_by_regime": coverage_by_regime,
        "var95": breach_diagnostics(df["breach95"], alpha=0.05),
        "var99": breach_diagnostics(df["breach99"], alpha=0.01),
        "performance_net_5bp_turnover": perf,
        "avg_weights": {c: float(weights[c].mean()) for c in weights.columns},
        "avg_daily_turnover": {
            c.replace("w_", ""): float(strat[c + "_turnover"].mean()) for c in weights.columns
        },
    }

    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "forecasts.csv")
    weights.join(strat).to_csv(ROOT / "results" / "strategy.csv")
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Chart 1: equity curves and conformal-rule drawdown.
    equity = np.exp(strat[perf_cols].cumsum())
    dd = equity["conformal"] / equity["conformal"].cummax() - 1
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    equity.plot(ax=axes[0], title="Growth of $1: point-vol vs conformal-width sizing (net 5bp turnover)")
    axes[0].set_ylabel("Equity")
    dd.plot(ax=axes[1], color="firebrick", title="Conformal-width rule drawdown")
    axes[1].set_ylabel("Drawdown")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "equity_drawdown.png", dpi=160)
    plt.close(fig)

    # Chart 2: rolling coverage and interval width.
    rolling_cov = df["covered90"].rolling(252).mean() * 100
    rolling_width = df["width90"].rolling(252).mean() * 100
    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    rolling_cov.plot(ax=ax1, color="navy", label="252d coverage (%)")
    ax1.axhline(90, color="navy", linestyle="--", linewidth=1)
    ax1.set_ylabel("Coverage (%)")
    ax2 = ax1.twinx()
    rolling_width.plot(ax=ax2, color="darkorange", label="252d avg width (%)")
    ax2.set_ylabel("90% interval width (% of price)")
    ax1.set_title("Rolling conformal coverage and interval width")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "coverage_width.png", dpi=160)
    plt.close(fig)

    write_readme(summary)


def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def write_readme(s: dict) -> None:
    perf = s["performance_net_5bp_turnover"]
    regimes = s["coverage_by_regime"]
    regime_rows = "\n".join(
        f"| {name} | {v['n']} | {pct(v['coverage90'])} | {v['avg_width90_pct']:.2f}% | "
        f"{pct(v['breach95_rate'])} | {pct(v['breach99_rate'])} |"
        for name, v in regimes.items()
    )
    readme = f"""# Conformal Tail-Risk Forecaster

Draft research project for review. It is not published and should only be
presented as Rashmitha's work after she has reviewed, run, and can explain it.

## Question
Can distribution-free conformal calibration turn a volatility point forecast
into honest next-day return intervals and VaR thresholds, and does sizing by
interval width behave differently from sizing by the point forecast alone?

## Method
- Universe: equal-weight daily log-return portfolio of {", ".join(s["tickers"])}
  using Yahoo Finance adjusted prices, {s["price_period"][0]} to {s["price_period"][1]}.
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
Forecast signal dates: {s["forecast_period_signal_dates"][0]} to
{s["forecast_period_signal_dates"][1]} ({s["n_forecasts"]} forecasts).

- 90% interval coverage: **{pct(s["coverage90"])}**
- Average 90% interval width: **{s["avg_width90_pct"]:.2f}%** of price
  (median {s["median_width90_pct"]:.2f}%)
- Average sigma-hat: **{s["avg_sigma_hat_ann_pct"]:.2f}%** annualized
- 95% VaR breaches: **{s["var95"]["breaches"]}/{s["var95"]["n"]}**
  ({pct(s["var95"]["breach_rate"])} vs 5% expected; Kupiec p={s["var95"]["kupiec_pvalue"]:.3f})
- 99% VaR breaches: **{s["var99"]["breaches"]}/{s["var99"]["n"]}**
  ({pct(s["var99"]["breach_rate"])} vs 1% expected; Kupiec p={s["var99"]["kupiec_pvalue"]:.3f})
- Breach clustering: P(breach95 tomorrow | breach95 today) =
  {pct(s["var95"]["p_breach_after_breach"])} vs
  {pct(s["var95"]["p_breach_after_calm"])} after a calm day;
  lag-1 breach autocorrelation {s["var95"]["breach_autocorr_lag1"]:.3f}.

| Regime | n | Coverage90 | Avg width | Breach95 | Breach99 |
|---|---:|---:|---:|---:|---:|
{regime_rows}

| Rule (net 5bp turnover) | Ann. return | Ann. vol | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| Point-vol sizing | {pct(perf["point"]["annual_return"])} | {pct(perf["point"]["annual_vol"])} | {perf["point"]["sharpe"]:.2f} | {pct(perf["point"]["max_drawdown"])} |
| Conformal-width sizing | {pct(perf["conformal"]["annual_return"])} | {pct(perf["conformal"]["annual_vol"])} | {perf["conformal"]["sharpe"]:.2f} | {pct(perf["conformal"]["max_drawdown"])} |
| Buy-and-hold portfolio | {pct(perf["buyhold"]["annual_return"])} | {pct(perf["buyhold"]["annual_vol"])} | {perf["buyhold"]["sharpe"]:.2f} | {pct(perf["buyhold"]["max_drawdown"])} |

Average weights: point {s["avg_weights"]["w_point"]:.2f}x,
conformal {s["avg_weights"]["w_conformal"]:.2f}x. Average daily turnover:
point {s["avg_daily_turnover"]["point"]:.3f}x,
conformal {s["avg_daily_turnover"]["conformal"]:.3f}x.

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
  were fixed a priori for this draft, not optimized; sensitivity analysis is
  required before drawing strong conclusions.
"""
    (ROOT / "README.md").write_text(readme)


if __name__ == "__main__":
    main()
