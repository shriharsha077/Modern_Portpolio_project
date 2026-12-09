"""Backtesting utilities for evaluating portfolio performance over time.

This module creates a simple historical backtest for a portfolio built from daily
asset returns. It deliberately reuses the risk and portfolio helpers already in the
project so the backtest logic matches the existing Modern Portfolio Theory setup.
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
from src.portfolio import calculate_annualized_returns, calculate_sharpe_ratio
from src.risk import calculate_max_drawdown


def _validate_returns_input(returns):
    """Normalize a return input into a pandas object that can be used for backtesting."""
    if returns is None:
        raise ValueError("returns cannot be None.")

    if isinstance(returns, pd.DataFrame):
        if returns.empty:
            raise ValueError("returns DataFrame cannot be empty.")
        if returns.shape[1] == 0:
            raise ValueError("returns DataFrame must contain at least one column.")
        return returns.copy()

    if isinstance(returns, pd.Series):
        if returns.empty:
            raise ValueError("returns Series cannot be empty.")
        return returns.copy()

    if isinstance(returns, (list, tuple, np.ndarray)):
        array = np.asarray(returns, dtype=float)
        if array.ndim == 0:
            raise ValueError("returns array must contain one or more values.")
        if array.ndim == 1:
            return pd.Series(array, name="portfolio_return")
        raise ValueError("returns array must be one-dimensional for a single-asset portfolio.")

    raise ValueError("returns must be a pandas DataFrame, pandas Series, or 1D array-like object.")


def _validate_weights(weights, num_assets):
    """Validate that the weight vector matches the assets and sums to approximately 1."""
    if weights is None:
        raise ValueError("weights cannot be None.")

    weights_array = np.asarray(weights, dtype=float)

    if weights_array.ndim != 1:
        raise ValueError("weights must be a one-dimensional array-like object.")

    if len(weights_array) != num_assets:
        raise ValueError(
            "The number of weights must match the number of assets. "
            f"Received {len(weights_array)} weights for {num_assets} assets."
        )

    if not np.all(np.isfinite(weights_array)):
        raise ValueError("weights must contain only finite numeric values.")

    total_weight = weights_array.sum()
    if not np.isclose(total_weight, 1.0, atol=1e-8):
        raise ValueError(
            "Portfolio weights must sum approximately to 1. "
            f"Current sum is {total_weight:.6f}."
        )

    return weights_array


def backtest_portfolio(returns, weights, initial_investment=10000):
    """Backtest a portfolio using historical asset returns.

    Parameters
    ----------
    returns : pandas.DataFrame or pandas.Series
        Daily asset returns indexed by date. Each column represents one asset.
    weights : array-like
        Portfolio weights for the same assets represented in the return DataFrame.
    initial_investment : float, default 10000
        The starting cash value invested in the portfolio.

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing the daily portfolio return and corresponding wealth
        series, with the initial portfolio value anchored at the initial investment.
    """
    if not isinstance(initial_investment, (int, float)) or initial_investment <= 0:
        raise ValueError("initial_investment must be a positive number.")

    return_data = _validate_returns_input(returns)
    if isinstance(return_data, pd.DataFrame):
        num_assets = return_data.shape[1]
        weights_array = _validate_weights(weights, num_assets)

        # Portfolio return_t = r_t · w, using matrix multiplication across the asset columns.
        portfolio_returns = return_data.dot(weights_array)
    else:
        if len(np.asarray(weights, dtype=float).ravel()) != 1:
            raise ValueError(
                "A single-asset return series requires a single weight. "
                "Use a DataFrame for multi-asset portfolios."
            )
        weights_array = _validate_weights(weights, 1)
        portfolio_returns = return_data * weights_array[0]

    if isinstance(portfolio_returns, pd.DataFrame):
        if portfolio_returns.shape[1] != 1:
            raise ValueError("The computed portfolio return output must be a single series.")
        portfolio_returns = portfolio_returns.iloc[:, 0]

    portfolio_returns = pd.Series(np.asarray(portfolio_returns, dtype=float), index=return_data.index)

    if portfolio_returns.isna().any() or not np.isfinite(portfolio_returns.to_numpy(dtype=float)).all():
        raise ValueError("Portfolio returns contain NaN or non-finite values.")

    # We compute the compounded growth path from the daily return stream. We also
    # set the first value to the initial investment so the backtest starts at the
    # user-specified capital amount, which is a common reporting convention.
    wealth = initial_investment * np.cumprod(1.0 + portfolio_returns.to_numpy(dtype=float))
    wealth = pd.Series(wealth, index=portfolio_returns.index, name="portfolio_value")
    wealth.iloc[0] = initial_investment

    result = pd.DataFrame({
        "portfolio_return": portfolio_returns,
        "portfolio_value": wealth,
    })

    if result.isna().any().any():
        raise ValueError("The backtest result contains NaN values in portfolio_return or portfolio_value.")

    return result


def calculate_backtest_metrics(portfolio_returns, risk_free_rate=0.0):
    """Summarize a portfolio backtest using the project's existing risk conventions.

    Parameters
    ----------
    portfolio_returns : pandas.Series or pandas.DataFrame
        Daily portfolio returns from a backtested portfolio.
    risk_free_rate : float, default 0.0
        Annualized risk-free rate used in the Sharpe ratio calculation.

    Returns
    -------
    dict
        Dictionary with cumulative return, annualized return, annualized volatility,
        Sharpe ratio, and maximum drawdown.
    """
    if not isinstance(risk_free_rate, (int, float)):
        raise ValueError("risk_free_rate must be a number.")

    return_series = _validate_returns_input(portfolio_returns)
    if isinstance(return_series, pd.DataFrame):
        if return_series.shape[1] != 1:
            raise ValueError("portfolio_returns DataFrame must contain exactly one column.")
        return_series = return_series.iloc[:, 0]

    return_series = return_series.astype(float).dropna()
    if return_series.empty:
        raise ValueError("portfolio_returns cannot be empty after removing missing values.")

    if not np.isfinite(return_series.to_numpy(dtype=float)).all():
        raise ValueError("portfolio_returns contains non-finite values.")

    cumulative_return = float(np.prod(1.0 + return_series.to_numpy(dtype=float)) - 1.0)
    annualized_return = float(
        calculate_annualized_returns(return_series, trading_days=252).iloc[0]
    )
    annualized_volatility = float(return_series.std(ddof=1) * np.sqrt(252))
    sharpe_ratio = float(
        calculate_sharpe_ratio(annualized_return, annualized_volatility, risk_free_rate)
    )
    max_drawdown = float(calculate_max_drawdown(return_series))

    metrics = {
        "cumulative_return": cumulative_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "maximum_drawdown": max_drawdown,
    }

    if any(np.isnan(value) for value in metrics.values()):
        raise ValueError("One or more backtest metrics contains a NaN value.")

    return metrics


def create_equal_weight_portfolio(num_assets):
    """Create a fully invested equally weighted portfolio.

    Parameters
    ----------
    num_assets : int
        Number of assets in the portfolio.

    Returns
    -------
    numpy.ndarray
        A vector of equal weights that sums to 1.
    """
    if not isinstance(num_assets, (int, np.integer)) or num_assets <= 0:
        raise ValueError("num_assets must be a positive integer.")

    equal_weights = np.full(num_assets, 1.0 / num_assets, dtype=float)
    if not np.isclose(equal_weights.sum(), 1.0, atol=1e-12):
        raise ValueError("Equal weight portfolio does not sum to 1.")

    return equal_weights


def compare_portfolios(returns, optimized_weights, risk_free_rate=0.0, initial_investment=10000):
    """Backtest the optimized portfolio and an equal-weight benchmark.

    Parameters
    ----------
    returns : pandas.DataFrame
        Daily asset returns indexed by date.
    optimized_weights : array-like
        Weights for the optimized portfolio.
    risk_free_rate : float, default 0.0
        Annualized risk-free rate used when calculating the Sharpe ratio.
    initial_investment : float, default 10000
        Starting capital for each backtest.

    Returns
    -------
    tuple
        (optimized_value_series, equal_weight_value_series, optimized_metrics, equal_weight_metrics)
    """
    if returns is None:
        raise ValueError("returns cannot be None.")

    if not isinstance(initial_investment, (int, float)) or initial_investment <= 0:
        raise ValueError("initial_investment must be a positive number.")

    return_data = _validate_returns_input(returns)
    if not isinstance(return_data, pd.DataFrame):
        raise ValueError("returns must be a DataFrame containing one column per asset.")

    optimized_weights_array = _validate_weights(optimized_weights, return_data.shape[1])
    equal_weights = create_equal_weight_portfolio(return_data.shape[1])

    optimized_backtest = backtest_portfolio(
        return_data,
        optimized_weights_array,
        initial_investment=initial_investment,
    )
    equal_weight_backtest = backtest_portfolio(
        return_data,
        equal_weights,
        initial_investment=initial_investment,
    )

    optimized_metrics = calculate_backtest_metrics(
        optimized_backtest["portfolio_return"],
        risk_free_rate=risk_free_rate,
    )
    equal_weight_metrics = calculate_backtest_metrics(
        equal_weight_backtest["portfolio_return"],
        risk_free_rate=risk_free_rate,
    )

    return (
        optimized_backtest["portfolio_value"],
        equal_weight_backtest["portfolio_value"],
        optimized_metrics,
        equal_weight_metrics,
    )


def run_backtest_demo():
    """Run a full historical portfolio backtest with the project’s optimization module."""
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    initial_investment = 10000

    prices = download_price_data(tickers=tickers, period="5y")
    daily_returns = calculate_daily_returns(prices)

    expected_returns = calculate_annualized_returns(daily_returns, trading_days=252)
    covariance_matrix = pd.DataFrame(
        daily_returns.cov() * 252,
        index=daily_returns.columns,
        columns=daily_returns.columns,
    )

    optimized_weights, _, _, _, _ = optimize_max_sharpe(
        expected_returns,
        covariance_matrix,
        risk_free_rate=0.0,
    )

    optimized_value_series, equal_value_series, optimized_metrics, equal_metrics = compare_portfolios(
        daily_returns,
        optimized_weights,
        risk_free_rate=0.0,
        initial_investment=initial_investment,
    )

    print("===== BACKTEST RESULTS =====")
    print("Maximum Sharpe Portfolio")
    print(f"Initial Investment: ${initial_investment:,.0f}")
    print(f"Final Value: ${optimized_value_series.iloc[-1]:,.2f}")
    print(f"Cumulative Return: {optimized_metrics['cumulative_return']:.2%}")
    print(f"Annualized Return: {optimized_metrics['annualized_return']:.2%}")
    print(f"Annualized Volatility: {optimized_metrics['annualized_volatility']:.2%}")
    print(f"Sharpe Ratio: {optimized_metrics['sharpe_ratio']:.4f}")
    print(f"Maximum Drawdown: {optimized_metrics['maximum_drawdown']:.2%}")
    print()
    print("Equal Weight Portfolio")
    print(f"Initial Investment: ${initial_investment:,.0f}")
    print(f"Final Value: ${equal_value_series.iloc[-1]:,.2f}")
    print(f"Cumulative Return: {equal_metrics['cumulative_return']:.2%}")
    print(f"Annualized Return: {equal_metrics['annualized_return']:.2%}")
    print(f"Annualized Volatility: {equal_metrics['annualized_volatility']:.2%}")
    print(f"Sharpe Ratio: {equal_metrics['sharpe_ratio']:.4f}")
    print(f"Maximum Drawdown: {equal_metrics['maximum_drawdown']:.2%}")

    assert optimized_value_series.iloc[0] == initial_investment
    assert equal_value_series.iloc[0] == initial_investment
    assert not optimized_value_series.isna().any()
    assert not equal_value_series.isna().any()
    assert np.isclose(np.sum(optimized_weights), 1.0)
    assert np.isclose(np.sum(create_equal_weight_portfolio(len(tickers))), 1.0)

    return {
        "optimized_weights": optimized_weights,
        "optimized_value_series": optimized_value_series,
        "equal_value_series": equal_value_series,
        "optimized_metrics": optimized_metrics,
        "equal_metrics": equal_metrics,
    }


if __name__ == "__main__":
    run_backtest_demo()
