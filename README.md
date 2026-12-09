# Mathematical Portfolio Optimization & Risk Analysis

A Python and Streamlit application for exploring portfolio allocation using historical market data and Modern Portfolio Theory. Enter stock tickers, select a history window, and compare optimized portfolios with simulated allocations and an equal-weight benchmark.

This is an educational analysis tool, not investment advice.

## Features

- Downloads adjusted historical prices using Yahoo Finance data through `yfinance`.
- Calculates daily returns, annualized asset returns, and an annualized covariance matrix.
- Finds long-only, fully invested maximum-Sharpe and minimum-volatility portfolios.
- Generates and visualizes an efficient frontier.
- Simulates random long-only allocations with a configurable number of portfolios.
- Reports annualized return and volatility, Sharpe ratio, historical 95% VaR and CVaR, and maximum drawdown.
- Backtests the maximum-Sharpe allocation against an equal-weight portfolio and charts their historical values.
- Presents the analysis in interactive Plotly charts in a Streamlit dashboard.

## Project Structure

```text
app.py                  Streamlit dashboard and analysis workflow
src/
   backtest.py           Historical portfolio backtests and benchmark comparisons
   data.py               Price downloads and daily return calculations
   optimization.py       Maximum-Sharpe, minimum-volatility, and frontier optimization
   portfolio.py          Portfolio return, volatility, Sharpe, and annualization helpers
   risk.py               VaR, CVaR, drawdown, and summary risk metrics
   simulation.py         Random portfolio generation and evaluation
requirements.txt        Python dependencies
```

## Requirements

- Python 3.10 or later
- Internet access when downloading market data

## Setup and Run

Create and activate a virtual environment, then install the dependencies.

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start the dashboard from the project root:

```bash
streamlit run app.py
```

Streamlit prints a local URL in the terminal. Open it in a browser to use the app. The default example tickers are `AAPL, MSFT, GOOGL, AMZN, NVDA`; you can change the symbols and historical period in the sidebar.

## Dashboard Workflow

1. Enter comma-separated ticker symbols and choose a historical period.
2. Set the annual risk-free rate and Monte Carlo simulation count.
3. Select **Analyze Portfolio** to retrieve prices and calculate the analysis.
4. Explore the Market Data, Optimization, Efficient Frontier, Monte Carlo, Risk Analysis, and Backtesting tabs.

The selected risk-free rate is used in the maximum-Sharpe optimization and portfolio Sharpe metrics. The frontier's displayed Sharpe ratios currently use a 2% risk-free rate in the optimization module.

## Methodology

Daily simple returns are calculated as `price[t] / price[t-1] - 1`. The application estimates annualized asset returns as the average daily return multiplied by 252, and annualizes the daily covariance matrix by multiplying it by 252.

For portfolio weights `w`, expected returns `mu`, and annualized covariance matrix `Sigma`:

- Portfolio return: `w.T @ mu`
- Portfolio volatility: `sqrt(w.T @ Sigma @ w)`
- Sharpe ratio: `(portfolio_return - risk_free_rate) / portfolio_volatility`

Optimization uses SciPy's SLSQP solver with long-only weights between zero and one and the fully-invested constraint that weights sum to one. The Monte Carlo simulation generates random nonnegative weights, normalizes each allocation to sum to one, and uses a fixed random seed for repeatability.

Historical VaR uses the return quantile at the selected confidence threshold; CVaR is the average loss in the tail beyond that threshold. Maximum drawdown is the largest decline from a running portfolio peak.

## Limitations

- Results depend on historical estimates and do not predict future returns or risk.
- The current backtest estimates optimized weights using the same full historical period that it then evaluates. This creates in-sample/look-ahead bias, so backtest performance can be overly optimistic.
- The backtest applies fixed weights and does not model periodic rebalancing, transaction costs, taxes, slippage, or market impact.
- The annualization convention assumes 252 trading days and uses arithmetic mean daily returns for expected annual return.
- Market data availability and ticker coverage depend on the external Yahoo Finance service.

For a more realistic strategy evaluation, use a walk-forward or train/test backtest, define a rebalancing schedule, and account for trading costs.
