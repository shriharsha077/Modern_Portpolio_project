"""Portfolio optimization using Modern Portfolio Theory and SciPy.

This module contains optimization routines that build on the statistical helper
functions in the portfolio module. The objective is to find asset allocations that
maximize reward for a given level of risk or minimize overall volatility while
respecting the long-only and fully-invested constraints of a standard portfolio.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

if __package__ in (None, ""):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from src.data import calculate_daily_returns, download_price_data
from src.portfolio import (
    calculate_annualized_returns,
    calculate_covariance_matrix,
    calculate_portfolio_return,
    calculate_portfolio_volatility,
    calculate_sharpe_ratio,
)


def _validate_expected_returns_and_covariance(expected_returns, covariance_matrix):
    """Validate the inputs used by the portfolio optimization functions."""
    if expected_returns is None:
        raise ValueError("expected_returns cannot be None.")
    if covariance_matrix is None:
        raise ValueError("covariance_matrix cannot be None.")

    if isinstance(expected_returns, pd.Series):
        expected_array = expected_returns.to_numpy(dtype=float)
    elif isinstance(expected_returns, (list, tuple, np.ndarray, pd.Index)):
        expected_array = np.asarray(expected_returns, dtype=float)
    else:
        raise ValueError("expected_returns must be a pandas Series, list, tuple, or numpy array.")

    if expected_array.ndim != 1:
        raise ValueError("expected_returns must be one-dimensional.")

    if isinstance(covariance_matrix, pd.DataFrame):
        covariance_array = covariance_matrix.to_numpy(dtype=float)
    elif isinstance(covariance_matrix, np.ndarray):
        covariance_array = covariance_matrix.astype(float)
    else:
        raise ValueError("covariance_matrix must be a pandas DataFrame or numpy array.")

    if covariance_array.shape != (len(expected_array), len(expected_array)):
        raise ValueError(
            "expected_returns and covariance_matrix are not compatible. "
            f"Expected covariance shape {(len(expected_array), len(expected_array))}, "
            f"but received {covariance_array.shape}."
        )

    return expected_array, covariance_array


def optimize_max_sharpe(expected_returns, covariance_matrix, risk_free_rate):
    """Find the portfolio weights that maximize the Sharpe ratio.

    The Sharpe ratio is defined as:

        Sharpe = (R_p - R_f) / sigma_p

    Since SciPy minimizes functions, we minimize the negative Sharpe ratio subject
    to the standard long-only portfolio constraints:

    - sum(weights) = 1
    - each weight is between 0 and 1

    Parameters
    ----------
    expected_returns : pandas.Series or array-like
        Estimated annualized asset returns.
    covariance_matrix : pandas.DataFrame or numpy.ndarray
        Annualized asset covariance matrix.
    risk_free_rate : float
        Risk-free rate used in the Sharpe ratio formula.

    Returns
    -------
    tuple
        (optimized_weights, portfolio_return, portfolio_volatility, sharpe_ratio, result)
    """
    expected_array, covariance_array = _validate_expected_returns_and_covariance(
        expected_returns, covariance_matrix
    )

    if not isinstance(risk_free_rate, (int, float)):
        raise ValueError("risk_free_rate must be a number.")

    n_assets = len(expected_array)
    initial_guess = np.ones(n_assets) / n_assets
    bounds = [(0.0, 1.0) for _ in range(n_assets)]
    constraints = ({"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0})

    def objective(weights):
        weights = np.asarray(weights, dtype=float)
        portfolio_return = calculate_portfolio_return(weights, expected_array)
        portfolio_volatility = calculate_portfolio_volatility(weights, covariance_array)
        sharpe = calculate_sharpe_ratio(portfolio_return, portfolio_volatility, risk_free_rate)
        return -sharpe

    result = minimize(
        fun=objective,
        x0=initial_guess,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    if not result.success:
        raise ValueError(f"Maximum Sharpe optimization failed: {result.message}")

    optimized_weights = np.asarray(result.x, dtype=float)
    portfolio_return = calculate_portfolio_return(optimized_weights, expected_array)
    portfolio_volatility = calculate_portfolio_volatility(optimized_weights, covariance_array)
    sharpe_ratio = calculate_sharpe_ratio(
        portfolio_return, portfolio_volatility, risk_free_rate
    )

    return optimized_weights, portfolio_return, portfolio_volatility, sharpe_ratio, result


def optimize_minimum_volatility(expected_returns, covariance_matrix):
    """Find the portfolio weights that minimize total portfolio volatility.

    This optimization solves the constrained problem:

        minimize sigma_p = sqrt(w^T Sigma w)

    subject to:

    - sum(weights) = 1
    - each weight is between 0 and 1

    Parameters
    ----------
    expected_returns : pandas.Series or array-like
        Estimated annualized asset returns.
    covariance_matrix : pandas.DataFrame or numpy.ndarray
        Annualized covariance matrix.

    Returns
    -------
    tuple
        (optimized_weights, portfolio_return, portfolio_volatility, sharpe_ratio, result)
    """
    expected_array, covariance_array = _validate_expected_returns_and_covariance(
        expected_returns, covariance_matrix
    )

    n_assets = len(expected_array)
    initial_guess = np.ones(n_assets) / n_assets
    bounds = [(0.0, 1.0) for _ in range(n_assets)]
    constraints = ({"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0})

    def objective(weights):
        weights = np.asarray(weights, dtype=float)
        return calculate_portfolio_volatility(weights, covariance_array)

    result = minimize(
        fun=objective,
        x0=initial_guess,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    if not result.success:
        raise ValueError(f"Minimum volatility optimization failed: {result.message}")

    optimized_weights = np.asarray(result.x, dtype=float)
    portfolio_return = calculate_portfolio_return(optimized_weights, expected_array)
    portfolio_volatility = calculate_portfolio_volatility(optimized_weights, covariance_array)
    sharpe_ratio = calculate_sharpe_ratio(
        portfolio_return,
        portfolio_volatility,
        risk_free_rate=0.02,
    )

    return optimized_weights, portfolio_return, portfolio_volatility, sharpe_ratio, result


def generate_efficient_frontier(
    expected_returns,
    covariance_matrix,
    num_points=100,
):
    """Generate a long-only efficient frontier for a given set of assets.

    The frontier is built by identifying the minimum and maximum attainable portfolio
    returns under the long-only full-investment constraints and then solving a series
    of minimum-volatility optimization problems with an additional return target:

        minimize w^T Sigma w
        subject to:
            sum(w) = 1
            0 <= w_i <= 1
            w^T mu = target_return

    Parameters
    ----------
    expected_returns : pandas.Series or array-like
        Estimated annualized asset returns.
    covariance_matrix : pandas.DataFrame or numpy.ndarray
        Annualized covariance matrix.
    num_points : int, default 100
        Number of target returns to evaluate along the frontier.

    Returns
    -------
    pandas.DataFrame
        A DataFrame with columns:
        - target_return
        - volatility
        - sharpe_ratio
    """
    expected_array, covariance_array = _validate_expected_returns_and_covariance(
        expected_returns, covariance_matrix
    )

    if not isinstance(num_points, (int, np.integer)) or num_points < 2:
        raise ValueError("num_points must be an integer greater than or equal to 2.")

    n_assets = len(expected_array)
    bounds = [(0.0, 1.0) for _ in range(n_assets)]
    full_investment = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    initial_guess = np.ones(n_assets) / n_assets

    min_result = minimize(
        fun=lambda w: np.dot(w, expected_array),
        x0=initial_guess,
        method="SLSQP",
        bounds=bounds,
        constraints=[full_investment],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    max_result = minimize(
        fun=lambda w: -np.dot(w, expected_array),
        x0=initial_guess,
        method="SLSQP",
        bounds=bounds,
        constraints=[full_investment],
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    if not min_result.success or not max_result.success:
        raise ValueError("Unable to determine the minimum and maximum feasible portfolio returns.")

    min_return = float(np.dot(min_result.x, expected_array))
    max_return = float(np.dot(max_result.x, expected_array))

    if max_return < min_return:
        min_return, max_return = max_return, min_return

    target_returns = np.linspace(min_return, max_return, int(num_points))
    frontier_rows = []

    for target_return in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {
                "type": "eq",
                "fun": lambda w, target=target_return: np.dot(w, expected_array) - target,
            },
        ]

        result = minimize(
            fun=lambda w: calculate_portfolio_volatility(w, covariance_array),
            x0=initial_guess,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        if not result.success:
            continue

        weights = np.asarray(result.x, dtype=float)
        if np.any(np.isnan(weights)):
            continue
        if np.any(weights < -1e-8) or np.any(weights > 1 + 1e-8):
            continue
        if not np.isclose(np.sum(weights), 1.0, atol=1e-6):
            continue

        portfolio_return = calculate_portfolio_return(weights, expected_array)
        portfolio_volatility = calculate_portfolio_volatility(weights, covariance_array)
        sharpe_ratio = calculate_sharpe_ratio(
            portfolio_return,
            portfolio_volatility,
            risk_free_rate=0.02,
        )

        frontier_rows.append(
            {
                "target_return": float(portfolio_return),
                "volatility": float(portfolio_volatility),
                "sharpe_ratio": float(sharpe_ratio),
            }
        )

    if not frontier_rows:
        raise ValueError("No valid efficient frontier points were generated.")

    frontier = pd.DataFrame(frontier_rows)
    frontier = frontier.dropna().reset_index(drop=True)

    if frontier.empty:
        raise ValueError("The efficient frontier DataFrame is empty after filtering invalid results.")

    return frontier


if __name__ == "__main__":
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    prices = download_price_data(tickers=tickers, period="5y")
    daily_returns = calculate_daily_returns(prices)

    expected_returns = calculate_annualized_returns(daily_returns, trading_days=252)
    covariance_matrix = calculate_covariance_matrix(daily_returns, trading_days=252)

    max_sharpe_weights, max_sharpe_return, max_sharpe_volatility, max_sharpe_ratio, max_sharpe_result = (
        optimize_max_sharpe(expected_returns, covariance_matrix, risk_free_rate=0.02)
    )
    min_vol_weights, min_vol_return, min_vol_volatility, min_vol_ratio, min_vol_result = (
        optimize_minimum_volatility(expected_returns, covariance_matrix)
    )

    print("Maximum Sharpe Portfolio")
    print("=" * 30)
    print("Asset weights:", max_sharpe_weights)
    print("Expected annual return:", max_sharpe_return)
    print("Annual volatility:", max_sharpe_volatility)
    print("Sharpe ratio:", max_sharpe_ratio)
    print("Weights sum to 1:", np.isclose(np.sum(max_sharpe_weights), 1.0))
    print()

    print("Minimum Volatility Portfolio")
    print("=" * 30)
    print("Asset weights:", min_vol_weights)
    print("Expected annual return:", min_vol_return)
    print("Annual volatility:", min_vol_volatility)
    print("Sharpe ratio:", min_vol_ratio)
    print("Weights sum to 1:", np.isclose(np.sum(min_vol_weights), 1.0))
    print()

    frontier = generate_efficient_frontier(expected_returns, covariance_matrix, num_points=50)
    max_sharpe_frontier_index = frontier["sharpe_ratio"].idxmax()
    max_sharpe_frontier = frontier.loc[max_sharpe_frontier_index]

    print("Efficient Frontier Summary")
    print("=" * 30)
    print("Number of successful frontier points:", len(frontier))
    print("Minimum volatility on the frontier:", frontier["volatility"].min())
    print("Maximum Sharpe ratio on the frontier:", frontier["sharpe_ratio"].max())
    print("Return corresponding to maximum Sharpe ratio:", max_sharpe_frontier["target_return"])
    print("Volatility corresponding to maximum Sharpe ratio:", max_sharpe_frontier["volatility"])
    print("Any NaN values:", frontier.isna().values.any())
