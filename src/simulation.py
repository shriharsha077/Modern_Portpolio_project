"""Monte Carlo portfolio simulation for random long-only allocations.

This module samples many random portfolio weight vectors, evaluates their
risk-return trade-off, and summarizes the resulting distribution of possible
outcomes. It is a practical way to explore how a portfolio may perform across
many plausible allocations without solving a single optimization problem.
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
from src.portfolio import (
    calculate_annualized_returns,
    calculate_covariance_matrix,
    calculate_portfolio_return,
    calculate_portfolio_volatility,
    calculate_sharpe_ratio,
)


def _validate_inputs(expected_returns, covariance_matrix, risk_free_rate, num_portfolios):
    """Validate the input data for Monte Carlo portfolio simulation."""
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

    if not isinstance(risk_free_rate, (int, float)):
        raise ValueError("risk_free_rate must be a number.")

    if not isinstance(num_portfolios, (int, np.integer)) or num_portfolios <= 0:
        raise ValueError("num_portfolios must be a positive integer.")

    return expected_array, covariance_array


def _generate_random_weights(num_assets, num_portfolios, random_seed=None):
    """Generate random long-only portfolio weights that sum to 1."""
    rng = np.random.default_rng(random_seed)
    random_matrix = rng.random((num_portfolios, num_assets))
    weights = random_matrix / random_matrix.sum(axis=1, keepdims=True)
    return weights


def simulate_random_portfolios(
    expected_returns,
    covariance_matrix,
    risk_free_rate,
    num_portfolios=10000,
    random_seed=42,
):
    """Simulate many random long-only portfolios using Monte Carlo sampling.

    Monte Carlo simulation is useful because it allows us to explore a wide range of
    portfolio allocations rather than relying on a single deterministic optimum. By
    generating many random weight vectors that satisfy the long-only fully invested
    constraints, we can observe the distribution of possible return, volatility, and
    Sharpe ratio outcomes.

    Parameters
    ----------
    expected_returns : pandas.Series or array-like
        Estimated annualized asset returns.
    covariance_matrix : pandas.DataFrame or numpy.ndarray
        Annualized covariance matrix.
    risk_free_rate : float
        Risk-free rate used in the Sharpe ratio formula.
    num_portfolios : int, default 10000
        Number of random portfolios to generate.
    random_seed : int, optional
        Seed used to make the random simulation reproducible.

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing the simulated portfolio summary statistics and the
        asset weights used for each simulation.
    """
    expected_array, covariance_array = _validate_inputs(
        expected_returns, covariance_matrix, risk_free_rate, num_portfolios
    )

    num_assets = len(expected_array)
    random_weights = _generate_random_weights(num_assets, num_portfolios, random_seed=random_seed)

    results = []
    for portfolio_index in range(num_portfolios):
        weights = random_weights[portfolio_index]

        if np.any(weights < 0) or not np.isclose(np.sum(weights), 1.0):
            raise ValueError("Generated random weights are invalid for a long-only portfolio.")

        portfolio_return = calculate_portfolio_return(weights, expected_array)
        portfolio_volatility = calculate_portfolio_volatility(weights, covariance_array)
        sharpe_ratio = calculate_sharpe_ratio(
            portfolio_return,
            portfolio_volatility,
            risk_free_rate,
        )

        row = {
            "return": float(portfolio_return),
            "volatility": float(portfolio_volatility),
            "sharpe_ratio": float(sharpe_ratio),
        }
        for asset_index, asset_name in enumerate(expected_returns.index if hasattr(expected_returns, "index") else range(num_assets)):
            row[f"weight_{asset_name}"] = float(weights[asset_index])
        results.append(row)

    simulations = pd.DataFrame(results)

    if simulations.empty:
        raise ValueError("The Monte Carlo simulation did not produce any valid portfolios.")
    if simulations.isna().any().any():
        raise ValueError("Simulation results contain invalid NaN values.")

    return simulations


def get_max_sharpe_portfolio(simulations):
    """Return the portfolio row with the highest Sharpe ratio."""
    if simulations is None or simulations.empty:
        raise ValueError("simulations cannot be empty.")
    if "sharpe_ratio" not in simulations.columns:
        raise ValueError("simulations must include a sharpe_ratio column.")
    return simulations.loc[simulations["sharpe_ratio"].idxmax()]


def get_min_volatility_portfolio(simulations):
    """Return the portfolio row with the lowest volatility."""
    if simulations is None or simulations.empty:
        raise ValueError("simulations cannot be empty.")
    if "volatility" not in simulations.columns:
        raise ValueError("simulations must include a volatility column.")
    return simulations.loc[simulations["volatility"].idxmin()]


def get_max_return_portfolio(simulations):
    """Return the portfolio row with the highest expected return."""
    if simulations is None or simulations.empty:
        raise ValueError("simulations cannot be empty.")
    if "return" not in simulations.columns:
        raise ValueError("simulations must include a return column.")
    return simulations.loc[simulations["return"].idxmax()]


if __name__ == "__main__":
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    prices = download_price_data(tickers=tickers, period="5y")
    daily_returns = calculate_daily_returns(prices)

    expected_returns = calculate_annualized_returns(daily_returns, trading_days=252)
    covariance_matrix = calculate_covariance_matrix(daily_returns, trading_days=252)

    simulations = simulate_random_portfolios(
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        risk_free_rate=0.02,
        num_portfolios=10000,
        random_seed=42,
    )

    max_sharpe = get_max_sharpe_portfolio(simulations)
    min_vol = get_min_volatility_portfolio(simulations)
    max_return = get_max_return_portfolio(simulations)

    print("Number of simulated portfolios:", len(simulations))
    print("\nMaximum Sharpe portfolio")
    print("Asset weights:", max_sharpe[[col for col in simulations.columns if col.startswith("weight_")]].to_dict())
    print("Return:", max_sharpe["return"])
    print("Volatility:", max_sharpe["volatility"])
    print("Sharpe ratio:", max_sharpe["sharpe_ratio"])

    print("\nMinimum volatility portfolio")
    print("Asset weights:", min_vol[[col for col in simulations.columns if col.startswith("weight_")]].to_dict())
    print("Return:", min_vol["return"])
    print("Volatility:", min_vol["volatility"])
    print("Sharpe ratio:", min_vol["sharpe_ratio"])

    print("\nMaximum return portfolio")
    print("Asset weights:", max_return[[col for col in simulations.columns if col.startswith("weight_")]].to_dict())
    print("Return:", max_return["return"])
    print("Volatility:", max_return["volatility"])
    print("Sharpe ratio:", max_return["sharpe_ratio"])

    print("\nWeight sum check:", np.allclose(simulations[[col for col in simulations.columns if col.startswith("weight_")]].sum(axis=1), 1.0))
    print("Any NaN values:", simulations.isna().values.any())
