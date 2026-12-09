"""Utilities for downloading and preparing historical market data."""

from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_price_data(tickers, period="5y"):
    """Download adjusted closing prices for the given stock tickers.

    Parameters
    ----------
    tickers : list[str] or str
        One or more stock ticker symbols, such as ["AAPL", "MSFT"].
    period : str, default "5y"
        The yfinance-supported period to request, such as "1y", "2y", "5y",
        "10y", or "max".

    Returns
    -------
    pandas.DataFrame
        A DataFrame indexed by date with one column per ticker. Each column
        contains adjusted closing prices for that asset.

    Raises
    ------
    ValueError
        If the input tickers are empty or if no usable price data is returned.
    """
    if tickers is None:
        raise ValueError("tickers must be a non-empty list of stock symbols.")

    # Accept either a single ticker string or a list-like collection of tickers.
    if isinstance(tickers, str):
        ticker_list = [tickers.strip().upper()]
    else:
        ticker_list = [str(ticker).strip().upper() for ticker in tickers if str(ticker).strip()]

    if not ticker_list:
        raise ValueError("tickers must be a non-empty list of stock symbols.")

    # Download daily adjusted close prices from Yahoo Finance.
    raw_data = yf.download(
        tickers=ticker_list,
        period=period,
        interval="1d",
        auto_adjust=False,
        actions=False,
        progress=False,
        group_by="ticker",
        threads=True,
        timeout=30,
    )

    if raw_data.empty:
        raise ValueError(
            f"No usable price data returned for tickers {ticker_list} using period '{period}'."
        )

    # yfinance returns a MultiIndex column layout when multiple tickers are
    # requested. We select the adjusted close series for each ticker and then
    # normalize the columns to ticker symbols.
    if isinstance(raw_data.columns, pd.MultiIndex):
        price_data = raw_data.xs("Adj Close", level=-1, axis=1, drop_level=True)
    else:
        price_data = raw_data.copy()

    # Normalize the column names so they are simply stock ticker symbols.
    if isinstance(price_data.columns, pd.MultiIndex):
        price_data.columns = [str(col).upper() for col in price_data.columns]
    elif "Adj Close" in price_data.columns:
        price_data = price_data[["Adj Close"]].copy()
        price_data.columns = [ticker_list[0]]

    # Sort by date and clean missing values in a sensible way for price series.
    price_data = price_data.sort_index()
    price_data = price_data.ffill().bfill()
    price_data = price_data.dropna(axis=0, how="all")
    price_data = price_data.dropna(axis=1, how="all")

    if price_data.empty or price_data.shape[1] == 0:
        raise ValueError(
            f"No usable price data returned for tickers {ticker_list} using period '{period}'."
        )

    return price_data


def calculate_daily_returns(prices):
    """Calculate simple daily percentage returns from a price series or DataFrame.

    The formula used is:
        return_t = (price_t / price_(t-1)) - 1

    Parameters
    ----------
    prices : pandas.DataFrame or pandas.Series
        Historical prices indexed by date.

    Returns
    -------
    pandas.DataFrame or pandas.Series
        Daily percentage returns with the first row removed because it is
        undefined when there is no previous price.
    """
    if prices is None:
        raise ValueError("prices must be a pandas DataFrame or Series with valid values.")

    # pct_change computes (price_t / price_(t-1)) - 1 for each column.
    returns = prices.pct_change().dropna()
    return returns
