"""Walk-forward volatility forecasting with rolling split-conformal intervals.

Timing convention
-----------------
Features dated t use prices through close t. They forecast the return on
t+1. A model fitted for forecast date t is trained only on feature rows
strictly before t, whose targets are therefore realized by t. Conformal
calibration scores likewise use only forecasts whose outcomes are realized
by t. Position weights dated t earn the t+1 return.
"""
from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TICKERS = ["SPY", "QQQ", "IWM", "TLT", "GLD"]


def download_yahoo(symbol: str, range_: str = "15y") -> pd.Series:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?range={range_}&interval=1d&events=div,splits"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.load(resp)
    result = payload["chart"]["result"][0]
    stamps = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None)
    )
    adj = result.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose")
    close = result["indicators"]["quote"][0]["close"]
    values = adj if adj is not None else close
    return pd.Series(values, index=stamps, name=symbol, dtype=float).dropna()


def load_prices(cache: Path | None = None) -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_csv(cache, parse_dates=["Date"], index_col="Date")
    prices = pd.concat([download_yahoo(s) for s in TICKERS], axis=1).sort_index()
    prices = prices.dropna(how="any")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache, index_label="Date")
    return prices


def make_features(portfolio_returns: pd.Series) -> pd.DataFrame:
    """HAR/EWMA-style variance features known at each close."""
    r = portfolio_returns
    sq = r**2
    downside = np.minimum(r, 0.0) ** 2
    feats = pd.DataFrame(index=r.index)
    feats["var_1d"] = sq
    feats["var_5d"] = sq.rolling(5).mean()
    feats["var_21d"] = sq.rolling(21).mean()
    feats["var_63d"] = sq.rolling(63).mean()
    feats["ewma_var_hl10"] = sq.ewm(halflife=10, adjust=False).mean()
    feats["ewma_var_hl30"] = sq.ewm(halflife=30, adjust=False).mean()
    feats["downside_var_21d"] = downside.rolling(21).mean()
    feats["abs_ret_5d"] = r.abs().rolling(5).mean()
    return feats


def _ridge_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_new: np.ndarray,
                       ridge: float = 1e-6) -> float:
    """OLS/ridge on log-variance with train-only standardization."""
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd[sd == 0] = 1.0
    z = (x_train - mu) / sd
    z_new = (x_new - mu) / sd
    design = np.column_stack([np.ones(len(z)), z])
    penalty = ridge * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ y_train)
    return float(np.r_[1.0, z_new] @ coef)


def walk_forward_sigma(features: pd.DataFrame, returns: pd.Series,
                       train_window: int = 756, min_history: int = 1000) -> pd.Series:
    """One-step-ahead sigma forecasts; index is the forecast (signal) date."""
    log_var_features = np.log(features.clip(lower=1e-12))
    # Target for feature row t is squared return at t+1.
    target_log_var = np.log((returns.shift(-1) ** 2).clip(lower=1e-12))
    valid = log_var_features.notna().all(axis=1) & target_log_var.notna()
    x_all = log_var_features[valid]
    y_all = target_log_var[valid]
    sigma = pd.Series(index=x_all.index, dtype=float, name="sigma_hat")
    # Refit monthly (every 21 rows) for speed; coefficients never see future.
    coef_cache: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None
    last_fit = -10**9
    for i in range(min_history, len(x_all)):
        if i - last_fit >= 21 or coef_cache is None:
            start = max(0, i - train_window)
            x_train = x_all.iloc[start:i].to_numpy()  # rows < i: targets realized by date i
            y_train = y_all.iloc[start:i].to_numpy()
            mu = x_train.mean(axis=0)
            sd = x_train.std(axis=0)
            sd[sd == 0] = 1.0
            z = (x_train - mu) / sd
            design = np.column_stack([np.ones(len(z)), z])
            penalty = 1e-6 * np.eye(design.shape[1])
            penalty[0, 0] = 0.0
            coef = np.linalg.solve(design.T @ design + penalty, design.T @ y_train)
            # Duan smearing correction: exp(E[log var]) understates E[var]
            # because E[log z^2] < log E[z^2]. Estimate the retransformation
            # factor from training residuals only.
            train_pred = design @ coef
            smearing = float(np.mean(np.exp(y_train - train_pred)))
            coef_cache = (mu, sd, coef, smearing)
            last_fit = i
        mu, sd, coef, smearing = coef_cache
        z_new = (x_all.iloc[i].to_numpy() - mu) / sd
        pred_log_var = float(np.r_[1.0, z_new] @ coef)
        # Floor/cap at roughly 2% and 150% annualized vol for numerical sanity.
        pred_var = float(np.clip(np.exp(pred_log_var) * smearing,
                                 (0.02 / np.sqrt(252)) ** 2,
                                 (1.50 / np.sqrt(252)) ** 2))
        sigma.iloc[i] = np.sqrt(pred_var)
    return sigma.dropna()


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile at level 1-alpha."""
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if len(scores) == 0:
        return float("nan")
    rank = math.ceil((len(scores) + 1) * (1.0 - alpha))
    rank = min(max(rank, 1), len(scores))
    return float(np.sort(scores)[rank - 1])


def add_conformal(forecasts: pd.DataFrame, calibration_window: int = 504) -> pd.DataFrame:
    """Rolling conformal intervals/VaR using only realized past scores.

    forecasts columns: sigma_hat (dated t), next_return (return at t+1).
    A score from signal date s becomes usable for signal dates after s,
    because its outcome is the s+1 return.
    """
    out = forecasts.copy()
    abs_score = (out["next_return"].abs() / out["sigma_hat"]).to_numpy()
    loss_score = (-out["next_return"] / out["sigma_hat"]).to_numpy()
    q90 = np.full(len(out), np.nan)
    q95_loss = np.full(len(out), np.nan)
    q99_loss = np.full(len(out), np.nan)
    for i in range(len(out)):
        # Scores with signal index < i have outcomes realized by date i.
        lo = max(0, i - calibration_window)
        if i - lo < 252:
            continue
        q90[i] = conformal_quantile(abs_score[lo:i], alpha=0.10)
        q95_loss[i] = conformal_quantile(loss_score[lo:i], alpha=0.05)
        q99_loss[i] = conformal_quantile(loss_score[lo:i], alpha=0.01)
    out["q90_abs"] = q90
    out["lower90"] = -out["q90_abs"] * out["sigma_hat"]
    out["upper90"] = out["q90_abs"] * out["sigma_hat"]
    out["width90"] = out["upper90"] - out["lower90"]
    out["var95"] = q95_loss * out["sigma_hat"]   # positive loss threshold
    out["var99"] = q99_loss * out["sigma_hat"]
    return out.dropna(subset=["q90_abs", "var95", "var99"])


def kupiec_pvalue(breaches: int, n: int, alpha: float) -> float:
    """Kupiec unconditional-coverage LR test p-value."""
    if n == 0:
        return float("nan")
    p_hat = breaches / n
    def loglik(p: float) -> float:
        p = min(max(p, 1e-12), 1 - 1e-12)
        return breaches * math.log(p) + (n - breaches) * math.log(1 - p)
    lr = -2.0 * (loglik(alpha) - loglik(p_hat))
    return float(1.0 - stats.chi2.cdf(max(lr, 0.0), df=1))


def breach_diagnostics(breach: pd.Series, alpha: float) -> dict:
    b = breach.astype(float)
    n = int(len(b))
    x = int(b.sum())
    prev = b.shift(1)
    after_breach = b[prev == 1]
    after_calm = b[prev == 0]
    return {
        "n": n,
        "breaches": x,
        "breach_rate": float(x / n) if n else float("nan"),
        "expected_rate": alpha,
        "kupiec_pvalue": kupiec_pvalue(x, n, alpha),
        "breach_autocorr_lag1": float(b.autocorr(lag=1)) if n > 2 else float("nan"),
        "p_breach_after_breach": float(after_breach.mean()) if len(after_breach) else float("nan"),
        "p_breach_after_calm": float(after_calm.mean()) if len(after_calm) else float("nan"),
    }


def position_weights(df: pd.DataFrame, target_ann_vol: float = 0.10,
                     max_weight: float = 1.5) -> pd.DataFrame:
    """Point-forecast sizing vs conformal-width sizing.

    Width sizing divides a target 90% interval half-width budget by the
    conformal half-width, so it shrinks when calibration says standardized
    tails are fat, not only when the point sigma forecast rises.
    """
    target_daily = target_ann_vol / np.sqrt(252)
    out = pd.DataFrame(index=df.index)
    out["w_point"] = (target_daily / df["sigma_hat"]).clip(0, max_weight)
    half_width = df["width90"] / 2.0
    budget = 1.6448536269514722 * target_daily  # normal 90% half-width at target vol
    out["w_conformal"] = (budget / half_width).clip(0, max_weight)
    out["w_buyhold"] = 1.0
    return out


def strategy_returns(df: pd.DataFrame, weights: pd.DataFrame,
                     cost_bps: float = 5.0) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in weights.columns:
        w = weights[col]
        turnover = w.diff().abs().fillna(w.abs())
        out[col.replace("w_", "")] = w * df["next_return"] - turnover * cost_bps / 10_000.0
        out[col + "_turnover"] = turnover
    return out


def performance(daily: pd.DataFrame) -> dict:
    result = {}
    for col in daily.columns:
        r = daily[col].dropna()
        equity = np.exp(r.cumsum())
        drawdown = equity / equity.cummax() - 1
        result[col] = {
            "annual_return": float(np.exp(r.mean() * 252) - 1),
            "annual_vol": float(r.std() * np.sqrt(252)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() else 0.0,
            "max_drawdown": float(drawdown.min()),
        }
    return result
