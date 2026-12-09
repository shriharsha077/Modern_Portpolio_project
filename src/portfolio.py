"""Portfolio-level statistics for Modern Portfolio Theory calculations.

This module contains the core mathematics used to transform a set of asset return
series into annualized return estimates, covariance matrices, and portfolio-level
risk and reward metrics.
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


def calculate_annualized_returns(daily_returns, trading_days=252):
    """Convert daily return series into annualized expected returns.

    For a set of daily asset returns, the annualized expected return is estimated
    as the mean daily return multiplied by the number of trading days per year:

        annualized_return = mean(daily_returns) * trading_days

    Parameters
    ----------
    daily_returns : pandas.Series or pandas.DataFrame
        Daily percentage returns indexed by date. For a DataFrame, each column is a
        different asset.
    trading_days : int, default 252
        Number of trading days in a year used for annualization.

    Returns
    -------
    pandas.Series
        Annualized return estimate for each asset.
    """
    if daily_returns is None:
        raise ValueError("daily_returns cannot be None.")

    if not isinstance(trading_days, (int, float)) or trading_days <= 0:
        raise ValueError("trading_days must be a positive number.")

    if isinstance(daily_returns, pd.Series):
        annualized = daily_returns.mean() * trading_days
        return pd.Series([annualized], index=[daily_returns.name or "Asset"])

    if isinstance(daily_returns, pd.DataFrame):
        if daily_returns.empty:
            raise ValueError("daily_returns DataFrame is empty.")
        return daily_returns.mean() * trading_days

    raise ValueError("daily_returns must be a pandas Series or DataFrame.")


def calculate_covariance_matrix(daily_returns, trading_days=252):
    """Calculate the annualized covariance matrix of asset returns.

    First, the daily covariance matrix is computed from the return series. Then it
    is annualized by multiplying by the number of trading days in a year:

        annualized_covariance = daily_covariance * trading_days

    Parameters
    ----------
    daily_returns : pandas.DataFrame
        A DataFrame where each column is an asset and each row is a daily return.
    trading_days : int, default 252
        Number of trading days used to annualize the covariance.

    Returns
    -------
    pandas.DataFrame
        The annualized covariance matrix.
    """
    if daily_returns is None:
        raise ValueError("daily_returns cannot be None.")

    if not isinstance(trading_days, (int, float)) or trading_days <= 0:
        raise ValueError("trading_days must be a positive number.")

    if not isinstance(daily_returns, pd.DataFrame):
        raise ValueError("daily_returns must be a pandas DataFrame.")

    if daily_returns.empty:
        raise ValueError("daily_returns DataFrame is empty.")

    daily_covariance = daily_returns.cov()
    return daily_covariance * trading_days


def calculate_portfolio_return(weights, expected_returns):
    """Compute the expected portfolio return using vector notation.

    The portfolio return is:

        R_p = w^T mu

    where w is the vector of portfolio weights and mu is the vector of expected
    annualized asset returns.

    Parameters
    ----------
    weights : array-like
        Portfolio weights for each asset.
    expected_returns : array-like
        Expected annualized return for each asset.

    Returns
    -------
    float
        Expected portfolio return.
    """
    weights_array = np.asarray(weights, dtype=float)
    returns_array = np.asarray(expected_returns, dtype=float)

    if weights_array.ndim != 1 or returns_array.ndim != 1:
        raise ValueError("weights and expected_returns must be one-dimensional arrays.")

    if len(weights_array) != len(returns_array):
        raise ValueError(
            "The number of weights must match the number of expected returns. "
            f"Received {len(weights_array)} weights and {len(returns_array)} returns."
        )

    if not np.isclose(np.sum(weights_array), 1.0):
        raise ValueError(
            "Portfolio weights must sum approximately to 1. "
            f"Current sum is {np.sum(weights_array):.6f}."
        )

    return float(np.dot(weights_array, returns_array))


def calculate_portfolio_volatility(weights, covariance_matrix):
    """Compute the portfolio volatility using the covariance matrix.

    The portfolio variance is:

        sigma_p^2 = w^T Sigma w

    and the portfolio volatility is the square root:

        sigma_p = sqrt(w^T Sigma w)

    Parameters
    ----------
    weights : array-like
        Portfolio weights for each asset.
    covariance_matrix : pandas.DataFrame or numpy.ndarray
        Annualized covariance matrix for the assets.

    Returns
    -------
    float
        Portfolio volatility.
    """
    weights_array = np.asarray(weights, dtype=float)

    if weights_array.ndim != 1:
        raise ValueError("weights must be a one-dimensional array-like object.")

    if not np.isclose(np.sum(weights_array), 1.0):
        raise ValueError(
            "Portfolio weights must sum approximately to 1. "
            f"Current sum is {np.sum(weights_array):.6f}."
        )

    if isinstance(covariance_matrix, pd.DataFrame):
        covariance_array = covariance_matrix.to_numpy(dtype=float)
    else:
        covariance_array = np.asarray(covariance_matrix, dtype=float)

    if covariance_array.shape != (len(weights_array), len(weights_array)):
        raise ValueError(
            "The covariance matrix dimensions do not match the number of assets. "
            f"Expected {(len(weights_array), len(weights_array))}, received {covariance_array.shape}."
        )

    variance = float(weights_array @ covariance_array @ weights_array)
    return float(np.sqrt(max(variance, 0.0)))


def calculate_sharpe_ratio(portfolio_return, portfolio_volatility, risk_free_rate):
    """Compute the Sharpe ratio for a portfolio.

    The Sharpe ratio measures excess return per unit of risk:

        Sharpe = (R_p - R_f) / sigma_p

    where R_p is the portfolio return, R_f is the risk-free rate, and sigma_p is
    portfolio volatility.

    Parameters
    ----------
    portfolio_return : float
        Expected portfolio return.
    portfolio_volatility : float
        Portfolio volatility.
    risk_free_rate : float
        Risk-free rate expressed as a decimal return.

    Returns
    -------
    float
        Sharpe ratio.
    """
    if portfolio_volatility <= 0:
        raise ValueError("portfolio_volatility must be greater than zero.")

    return float((portfolio_return - risk_free_rate) / portfolio_volatility)


if __name__ == "__main__":
    # Example usage for a quick validation of the functions.
    tickers = ["AAPL", "MSFT", "GOOGL"]
    prices = download_price_data(tickers=tickers, period="5y")
    daily_returns = calculate_daily_returns(prices)

    annualized_returns = calculate_annualized_returns(daily_returns, trading_days=252)
    covariance_matrix = calculate_covariance_matrix(daily_returns, trading_days=252)

    weights = np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)
    portfolio_return = calculate_portfolio_return(weights, annualized_returns)
    portfolio_volatility = calculate_portfolio_volatility(weights, covariance_matrix)
    sharpe_ratio = calculate_sharpe_ratio(
        portfolio_return=portfolio_return,
        portfolio_volatility=portfolio_volatility,
        risk_free_rate=0.02,
    )

    print("Portfolio Statistics Test")
    print("=" * 30)
    print("Tickers:", tickers)
    print("Annualized Returns:")
    print(annualized_returns)
    print("\nCovariance Matrix:")
    print(covariance_matrix)
    print("\nWeights:", weights)
    print(f"Portfolio Return: {portfolio_return:.6f}")
    print(f"Portfolio Volatility: {portfolio_volatility:.6f}")
    print(f"Sharpe Ratio: {sharpe_ratio:.6f}")
