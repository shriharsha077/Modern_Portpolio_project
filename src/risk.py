"""Portfolio risk analysis and downside-risk metrics.

This module focuses on risk measurements used in practice for asset portfolios:
Value at Risk (VaR), Conditional Value at Risk (CVaR), maximum drawdown, and a
summary of key annualized risk statistics.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from src.data import calculate_daily_returns, download_price_data
from src.optimization import optimize_max_sharpe
from src.portfolio import (
    calculate_annualized_returns,
    calculate_covariance_matrix,
    calculate_portfolio_return,
    calculate_portfolio_volatility,
    calculate_sharpe_ratio,
)


def _prepare_returns(returns):
    """Normalize a return series into a clean 1D pandas Series."""
    if returns is None:
        raise ValueError("returns cannot be None.")

    if isinstance(returns, pd.Series):
        return_series = returns.copy()
    elif isinstance(returns, pd.DataFrame):
        if returns.shape[1] != 1:
            raise ValueError("returns DataFrame must contain exactly one column.")
        return_series = returns.iloc[:, 0].copy()
    elif isinstance(returns, (list, tuple, np.ndarray)):
        return_series = pd.Series(np.asarray(returns, dtype=float))
    else:
        raise ValueError("returns must be a pandas Series, DataFrame, list, tuple, or numpy array.")

    return_series = return_series.dropna().astype(float)

    if return_series.empty:
        raise ValueError("returns cannot be empty after removing missing values.")

    return return_series


def calculate_var(returns, confidence_level=0.95):
    """Calculate historical Value at Risk (VaR).

    VaR measures the worst expected loss over a given confidence threshold.
    Using the historical percentile method, the 5th percentile return is treated as
    the 95% VaR threshold. Since VaR is reported as a positive magnitude of loss,
    the value is returned as the absolute value of that negative percentile.

    Parameters
    ----------
    returns : pandas.Series or array-like
        Daily returns used to estimate the loss distribution.
    confidence_level : float, default 0.95
        Confidence level, such as 0.95 for a 95% VaR estimate.

    Returns
    -------
    float
        VaR expressed as a positive loss amount.
    """
    if not isinstance(confidence_level, (int, float)):
        raise ValueError("confidence_level must be a number between 0 and 1.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    return_series = _prepare_returns(returns)
    percentile = np.quantile(return_series, 1.0 - confidence_level)
    var_value = abs(percentile)
    if np.isnan(var_value):
        raise ValueError("VaR calculation produced a NaN result.")
    return float(var_value)


def calculate_cvar(returns, confidence_level=0.95):
    """Calculate historical Conditional Value at Risk (CVaR).

    CVaR is the average loss among the worst-case returns that fall at or below the
    VaR threshold. It is often interpreted as the expected tail loss beyond VaR.

    Parameters
    ----------
    returns : pandas.Series or array-like
        Daily returns.
    confidence_level : float, default 0.95
        Confidence level used to define the tail threshold.

    Returns
    -------
    float
        CVaR expressed as a positive loss amount.
    """
    if not isinstance(confidence_level, (int, float)):
        raise ValueError("confidence_level must be a number between 0 and 1.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    return_series = _prepare_returns(returns)
    var_threshold = np.quantile(return_series, 1.0 - confidence_level)
    tail_losses = return_series[return_series <= var_threshold]
    if tail_losses.empty:
        raise ValueError("No tail returns were found below the VaR threshold.")

    cvar_value = abs(np.mean(tail_losses))
    if np.isnan(cvar_value):
        raise ValueError("CVaR calculation produced a NaN result.")
    return float(cvar_value)


def calculate_max_drawdown(returns):
    """Calculate the maximum drawdown of a return stream.

    Drawdown measures the decline from the portfolio's running peak value. It is a
    common way to understand how much a portfolio can lose from its highest point to
    its lowest subsequent point.

    Parameters
    ----------
    returns : pandas.Series or array-like
        Daily portfolio returns.

    Returns
    -------
    float
        Maximum drawdown expressed as a positive loss fraction.
    """
    return_series = _prepare_returns(returns)

    wealth = np.cumprod(1.0 + return_series.to_numpy(dtype=float))
    running_max = np.maximum.accumulate(wealth)
    drawdown = wealth / running_max - 1.0
    max_drawdown = abs(np.min(drawdown))

    if np.isnan(max_drawdown):
        raise ValueError("Maximum drawdown calculation produced a NaN result.")
    return float(max_drawdown)


def calculate_risk_metrics(returns, risk_free_rate=0.0):
    """Calculate a summary of key portfolio risk metrics.

    This helper combines annualized return, annualized volatility, Sharpe ratio,
    VaR, CVaR, and maximum drawdown into a single dictionary so we can assess both
    risk and reward from the same return series.

    Parameters
    ----------
    returns : pandas.Series or array-like
        Daily return series for a portfolio.
    risk_free_rate : float, default 0.0
        Annualized risk-free rate used for Sharpe ratio calculations.

    Returns
    -------
    dict
        Dictionary containing the key portfolio risk metrics.
    """
    if not isinstance(risk_free_rate, (int, float)):
        raise ValueError("risk_free_rate must be a number.")

    return_series = _prepare_returns(returns)

    annualized_return = float(return_series.mean() * 252)
    annualized_volatility = float(return_series.std(ddof=1) * np.sqrt(252))
    sharpe_ratio = calculate_sharpe_ratio(
        annualized_return,
        annualized_volatility,
        risk_free_rate,
    )

    metrics = {
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "var_95": calculate_var(return_series, confidence_level=0.95),
        "cvar_95": calculate_cvar(return_series, confidence_level=0.95),
        "max_drawdown": calculate_max_drawdown(return_series),
    }

    if any(np.isnan(value) for value in metrics.values()):
        raise ValueError("One or more risk metrics contain NaN values.")

    return metrics


if __name__ == "__main__":
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    prices = download_price_data(tickers=tickers, period="5y")
    daily_returns = calculate_daily_returns(prices)

    expected_returns = calculate_annualized_returns(daily_returns, trading_days=252)
    covariance_matrix = calculate_covariance_matrix(daily_returns, trading_days=252)

    max_sharpe_weights, _, _, _, _ = optimize_max_sharpe(
        expected_returns,
        covariance_matrix,
        risk_free_rate=0.02,
    )

    optimized_portfolio_returns = daily_returns.dot(max_sharpe_weights)
    risk_metrics = calculate_risk_metrics(optimized_portfolio_returns, risk_free_rate=0.02)

    print("Risk Analysis for Maximum Sharpe Portfolio")
    print("=" * 40)
    print("Annualized Return:", risk_metrics["annualized_return"])
    print("Annualized Volatility:", risk_metrics["annualized_volatility"])
    print("Sharpe Ratio:", risk_metrics["sharpe_ratio"])
    print("95% VaR:", risk_metrics["var_95"])
    print("95% CVaR:", risk_metrics["cvar_95"])
    print("Maximum Drawdown:", risk_metrics["max_drawdown"])
    print()

    print("What each metric means:")
    print("- Annualized Return: expected yearly return of the optimized portfolio.")
    print("- Annualized Volatility: estimated yearly variation in portfolio returns.")
    print("- Sharpe Ratio: excess return per unit of risk.")
    print("- 95% VaR: the worst 5% daily loss threshold, reported as a positive magnitude.")
    print("- 95% CVaR: the average loss in the worst 5% of scenarios.")
    print("- Maximum Drawdown: the largest peak-to-trough loss from a portfolio high point.")

    print("\nValidation checks:")
    print("VaR > 0:", risk_metrics["var_95"] > 0)
    print("CVaR > 0:", risk_metrics["cvar_95"] > 0)
    print("Max drawdown > 0:", risk_metrics["max_drawdown"] > 0)
    print("Any NaN values:", any(np.isnan(value) for value in risk_metrics.values()))
