"""Initial Streamlit dashboard for portfolio optimization and risk analysis.

This file reuses the project analytics functions from the src package rather than
reimplementing the underlying mathematics. The app is intentionally structured as
an interactive dashboard for data loading, optimization, frontier analysis, Monte
Carlo simulation, and portfolio risk assessment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.backtest import compare_portfolios
from src.data import calculate_daily_returns, download_price_data
from src.optimization import (
    generate_efficient_frontier,
    optimize_max_sharpe,
    optimize_minimum_volatility,
)
from src.portfolio import (
    calculate_annualized_returns,
    calculate_covariance_matrix,
    calculate_portfolio_return,
    calculate_portfolio_volatility,
    calculate_sharpe_ratio,
)
from src.risk import calculate_risk_metrics
from src.simulation import (
    get_max_sharpe_portfolio,
    simulate_random_portfolios,
)


st.set_page_config(
    page_title="Portfolio Optimization & Risk Analysis",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_portfolio_data(tickers, period):
    """Download and prepare the price, return, and statistics data for a set of tickers."""
    prices = download_price_data(tickers=tickers, period=period)
    daily_returns = calculate_daily_returns(prices)
    expected_returns = calculate_annualized_returns(daily_returns, trading_days=252)
    covariance_matrix = calculate_covariance_matrix(daily_returns, trading_days=252)
    return prices, daily_returns, expected_returns, covariance_matrix


def parse_tickers(ticker_text):
    """Convert a comma-separated ticker string into a cleaned list of uppercase tickers."""
    if ticker_text is None or not str(ticker_text).strip():
        raise ValueError("Please enter at least one ticker symbol.")

    tickers = [item.strip().upper() for item in str(ticker_text).split(",") if item.strip()]
    if not tickers:
        raise ValueError("No valid ticker symbols were provided.")
    return tickers


def format_weight_frame(weights, asset_names):
    """Convert portfolio weights into a tidy DataFrame for display."""
    weight_series = pd.Series(weights, index=asset_names, name="Weight")
    return weight_series.reset_index().rename(columns={"index": "Asset", "Weight": "Weight"})


def format_pct(value):
    """Format a decimal as a percent for a clean human-readable display."""
    return f"{value * 100:.2f}%"


def display_portfolio_summary(label, weights, expected_returns, covariance_matrix, risk_free_rate):
    """Display a portfolio weight table and its core summary metrics."""
    asset_names = list(expected_returns.index)
    weights_df = format_weight_frame(weights, asset_names)
    portfolio_return = calculate_portfolio_return(weights, expected_returns)
    portfolio_volatility = calculate_portfolio_volatility(weights, covariance_matrix)
    portfolio_sharpe = calculate_sharpe_ratio(
        portfolio_return,
        portfolio_volatility,
        risk_free_rate,
    )

    st.subheader(label)
    col1, col2, col3 = st.columns(3)
    col1.metric("Expected Return", format_pct(portfolio_return))
    col2.metric("Annual Volatility", format_pct(portfolio_volatility))
    col3.metric("Sharpe Ratio", f"{portfolio_sharpe:.4f}")

    st.dataframe(weights_df, use_container_width=True)
    return portfolio_return, portfolio_volatility, portfolio_sharpe


# -----------------------------------------------------------------------------
# Header and introduction
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div style='padding-bottom: 0.5rem;'>
        <h1 style='margin-bottom: 0;'>📈 Portfolio Optimization & Risk Analysis</h1>
        <p style='margin-top: 0.2rem; color: #6b7280;'>Modern Portfolio Theory | Mean-Variance Optimization | Monte Carlo Risk Analysis</p>
        <p style='margin-top: 0.4rem; color: #374151; font-size: 1rem;'>
            This dashboard analyzes historical market data and evaluates alternative portfolio allocations using risk-adjusted optimization, efficient frontier generation, and Monte Carlo simulation.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar configuration
# -----------------------------------------------------------------------------
st.sidebar.header("Portfolio Configuration")
raw_tickers = st.sidebar.text_input(
    "Ticker symbols",
    value="AAPL, MSFT, GOOGL, AMZN, NVDA",
    help="Enter a comma-separated list of stock tickers, for example: AAPL, MSFT, GOOGL.",
)
period = st.sidebar.selectbox(
    "Historical period",
    options=["1y", "2y", "5y", "10y", "max"],
    index=2,
    help="Select the historical window used for market data collection.",
)

st.sidebar.header("Risk Parameters")
risk_free_rate = st.sidebar.number_input(
    "Risk-free rate",
    min_value=0.0,
    max_value=0.20,
    value=0.04,
    step=0.01,
    format="%.2f",
    help="Annual risk-free rate used in Sharpe ratio calculations.",
)
monte_carlo_count = st.sidebar.slider(
    "Monte Carlo simulations",
    min_value=1000,
    max_value=50000,
    value=10000,
    step=1000,
    help="Number of random long-only portfolio allocations to simulate.",
)

analyze_button = st.sidebar.button("Analyze Portfolio", type="primary")

# -----------------------------------------------------------------------------
# Main workflow
# -----------------------------------------------------------------------------
if not analyze_button:
    st.info("Click 'Analyze Portfolio' to download the selected assets and generate the portfolio analysis.")
    st.stop()

try:
    tickers = parse_tickers(raw_tickers)
    with st.spinner("Downloading historical market data..."):
        prices, daily_returns, expected_returns, covariance_matrix = load_portfolio_data(
            tickers=tickers,
            period=period,
        )
except Exception as exc:  # pragma: no cover - UI error handling path
    st.error(f"Unable to load portfolio data: {exc}")
    st.stop()

if prices.empty or prices.shape[1] == 0:
    st.warning("The selected tickers did not produce usable historical data.")
    st.stop()

# -----------------------------------------------------------------------------
# Executive summary
# -----------------------------------------------------------------------------
try:
    max_sharpe_weights, max_sharpe_return, max_sharpe_volatility, max_sharpe_ratio, _ = optimize_max_sharpe(
        expected_returns,
        covariance_matrix,
        risk_free_rate=risk_free_rate,
    )
    portfolio_returns = daily_returns.dot(max_sharpe_weights)
    max_drawdown = calculate_risk_metrics(portfolio_returns, risk_free_rate=risk_free_rate)["max_drawdown"]

    st.subheader("Executive Summary")
    summary_cols = st.columns(4)
    summary_cols[0].metric("Maximum Sharpe Ratio", f"{max_sharpe_ratio:.4f}")
    summary_cols[1].metric("Expected Annual Return", format_pct(max_sharpe_return))
    summary_cols[2].metric("Annual Volatility", format_pct(max_sharpe_volatility))
    summary_cols[3].metric("Maximum Drawdown", format_pct(max_drawdown))
    st.divider()
except Exception as exc:  # pragma: no cover - UI error handling path
    st.warning(f"Unable to compute the executive summary: {exc}")

# -----------------------------------------------------------------------------
# Overview metrics
# -----------------------------------------------------------------------------
overview_cols = st.columns(4)
overview_cols[0].metric("Number of Assets", len(tickers))
overview_cols[1].metric("Historical Data Points", len(prices))
overview_cols[2].metric("Start Date", str(prices.index.min().date()))
overview_cols[3].metric("End Date", str(prices.index.max().date()))
st.divider()

# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
market_tab, optimization_tab, frontier_tab, monte_carlo_tab, risk_tab, backtesting_tab = st.tabs(
    [
        "Market Data",
        "Optimization",
        "Efficient Frontier",
        "Monte Carlo",
        "Risk Analysis",
        "📈 Backtesting",
    ]
)

with market_tab:
    st.subheader("Historical Price Series")
    price_fig = px.line(
        prices,
        x=prices.index,
        y=prices.columns,
        title="Adjusted Closing Prices",
    )
    price_fig.update_layout(template="plotly_white")
    st.plotly_chart(price_fig, use_container_width=True)

    st.subheader("Correlation Matrix")
    corr_matrix = prices.pct_change().dropna().corr()
    corr_fig = px.imshow(
        corr_matrix,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Asset Return Correlation Matrix",
    )
    corr_fig.update_layout(template="plotly_white")
    st.plotly_chart(corr_fig, use_container_width=True)

with optimization_tab:
    try:
        max_sharpe_weights, max_sharpe_return, max_sharpe_volatility, max_sharpe_ratio, _ = optimize_max_sharpe(
            expected_returns,
            covariance_matrix,
            risk_free_rate=risk_free_rate,
        )
        min_vol_weights, min_vol_return, min_vol_volatility, min_vol_sharpe, _ = optimize_minimum_volatility(
            expected_returns,
            covariance_matrix,
        )
        min_vol_sharpe = calculate_sharpe_ratio(
            min_vol_return,
            min_vol_volatility,
            risk_free_rate,
        )

        st.markdown("### ⭐ Maximum Sharpe Portfolio")
        st.write("This portfolio maximizes the risk-adjusted return given the selected assets and constraints.")
        display_portfolio_summary(
            "Maximum Sharpe Portfolio",
            max_sharpe_weights,
            expected_returns,
            covariance_matrix,
            risk_free_rate,
        )

        max_weight_df = format_weight_frame(max_sharpe_weights, list(expected_returns.index))
        pie_fig = px.pie(
            max_weight_df,
            names="Asset",
            values="Weight",
            title="Maximum Sharpe Allocation",
            hole=0.45,
        )
        pie_fig.update_traces(textinfo="label+percent")
        st.plotly_chart(pie_fig, use_container_width=True)

        st.divider()
        st.markdown("### 🛡️ Minimum Volatility Portfolio")
        st.write("This portfolio minimizes total volatility while remaining fully invested and long-only.")
        display_portfolio_summary(
            "Minimum Volatility Portfolio",
            min_vol_weights,
            expected_returns,
            covariance_matrix,
            risk_free_rate,
        )

        min_weight_df = format_weight_frame(min_vol_weights, list(expected_returns.index))
        min_pie_fig = px.pie(
            min_weight_df,
            names="Asset",
            values="Weight",
            title="Minimum Volatility Allocation",
            hole=0.45,
        )
        min_pie_fig.update_traces(textinfo="label+percent")
        st.plotly_chart(min_pie_fig, use_container_width=True)

    except Exception as exc:  # pragma: no cover - UI error handling path
        st.error(f"Optimization failed: {exc}")

with frontier_tab:
    try:
        efficient_frontier = generate_efficient_frontier(
            expected_returns,
            covariance_matrix,
            num_points=50,
        )
        efficient_frontier["volatility_pct"] = efficient_frontier["volatility"] * 100
        efficient_frontier["return_pct"] = efficient_frontier["target_return"] * 100

        max_idx = efficient_frontier["sharpe_ratio"].idxmax()
        min_idx = efficient_frontier["volatility"].idxmin()

        frontier_fig = px.scatter(
            efficient_frontier,
            x="volatility_pct",
            y="return_pct",
            color="sharpe_ratio",
            custom_data=["target_return", "volatility", "sharpe_ratio"],
            title="Efficient Frontier",
            labels={
                "volatility_pct": "Annualized Volatility (%)",
                "return_pct": "Annualized Expected Return (%)",
            },
            template="plotly_white",
        )
        frontier_fig.update_traces(
            hovertemplate=(
                "Return: %{customdata[0]:.4f}<br>"
                "Volatility: %{customdata[1]:.4f}<br>"
                "Sharpe Ratio: %{customdata[2]:.4f}<extra></extra>"
            )
        )
        frontier_fig.add_trace(
            go.Scatter(
                x=[efficient_frontier.loc[max_idx, "volatility_pct"]],
                y=[efficient_frontier.loc[max_idx, "return_pct"]],
                mode="markers",
                marker={"color": "red", "size": 14, "symbol": "star"},
                name="Maximum Sharpe",
            )
        )
        frontier_fig.add_trace(
            go.Scatter(
                x=[efficient_frontier.loc[min_idx, "volatility_pct"]],
                y=[efficient_frontier.loc[min_idx, "return_pct"]],
                mode="markers",
                marker={"color": "green", "size": 12, "symbol": "diamond"},
                name="Minimum Volatility",
            )
        )
        frontier_fig.update_layout(legend_title_text="Portfolio")
        st.plotly_chart(frontier_fig, use_container_width=True)

        with st.expander("Efficient Frontier explanation"):
            st.write(
                "Each point represents a portfolio allocation. The efficient frontier represents portfolios offering the best expected return for a given level of risk."
            )
    except Exception as exc:  # pragma: no cover - UI error handling path
        st.error(f"Efficient frontier generation failed: {exc}")

with monte_carlo_tab:
    try:
        simulations = simulate_random_portfolios(
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            risk_free_rate=risk_free_rate,
            num_portfolios=monte_carlo_count,
            random_seed=42,
        )

        best_sim = get_max_sharpe_portfolio(simulations)
        simulations["return_pct"] = simulations["return"] * 100
        simulations["volatility_pct"] = simulations["volatility"] * 100

        monte_fig = px.scatter(
            simulations,
            x="volatility_pct",
            y="return_pct",
            color="sharpe_ratio",
            title="Monte Carlo Portfolio Simulation",
            labels={
                "volatility_pct": "Annualized Volatility (%)",
                "return_pct": "Annualized Return (%)",
            },
            template="plotly_white",
        )
        monte_fig.add_trace(
            go.Scatter(
                x=[best_sim["volatility"] * 100],
                y=[best_sim["return"] * 100],
                mode="markers",
                marker={"color": "red", "size": 12, "symbol": "star"},
                name="Maximum Sharpe",
            )
        )
        st.plotly_chart(monte_fig, use_container_width=True)

        with st.expander("Monte Carlo explanation"):
            st.write(
                "Random portfolio weights are generated to explore the range of possible risk-return combinations."
            )

        weight_columns = [col for col in simulations.columns if col.startswith("weight_")]
        st.subheader("Best Simulated Portfolio")
        best_weights = best_sim[weight_columns].to_dict()
        st.write("Asset weights:", best_weights)
        st.write("Return:", f"{best_sim['return']:.4f}")
        st.write("Volatility:", f"{best_sim['volatility']:.4f}")
        st.write("Sharpe ratio:", f"{best_sim['sharpe_ratio']:.4f}")
        st.write("All weights sum to 1:", np.allclose(simulations[weight_columns].sum(axis=1), 1.0))
        st.write("Any NaN values:", simulations.isna().values.any())
    except Exception as exc:  # pragma: no cover - UI error handling path
        st.error(f"Monte Carlo simulation failed: {exc}")

with risk_tab:
    try:
        max_sharpe_weights, _, _, _, _ = optimize_max_sharpe(
            expected_returns,
            covariance_matrix,
            risk_free_rate=risk_free_rate,
        )
        portfolio_returns = daily_returns.dot(max_sharpe_weights)
        risk_metrics = calculate_risk_metrics(
            portfolio_returns,
            risk_free_rate=risk_free_rate,
        )

        risk_df = pd.DataFrame(
            {
                "Metric": [
                    "Annualized Return",
                    "Annualized Volatility",
                    "Sharpe Ratio",
                    "95% VaR",
                    "95% CVaR",
                    "Maximum Drawdown",
                ],
                "Value": [
                    risk_metrics["annualized_return"],
                    risk_metrics["annualized_volatility"],
                    risk_metrics["sharpe_ratio"],
                    risk_metrics["var_95"],
                    risk_metrics["cvar_95"],
                    risk_metrics["max_drawdown"],
                ],
            }
        )

        st.subheader("Risk Metrics")
        st.dataframe(risk_df, use_container_width=True, hide_index=True)

        wealth = (1 + portfolio_returns).cumprod()
        drawdown = wealth / wealth.cummax() - 1

        growth_fig = px.line(
            wealth,
            title="Portfolio Growth",
            labels={"value": "Cumulative Growth", "index": "Date"},
            template="plotly_white",
        )
        st.plotly_chart(growth_fig, use_container_width=True)

        drawdown_fig = px.line(
            drawdown,
            title="Portfolio Drawdown",
            labels={"value": "Drawdown", "index": "Date"},
            template="plotly_white",
        )
        st.plotly_chart(drawdown_fig, use_container_width=True)

        with st.expander("VaR and CVaR explanation"):
            st.write(
                "95% historical VaR estimates the loss threshold exceeded on approximately 5% of historical trading days."
            )
            st.write(
                "95% CVaR measures the average loss among observations worse than the 95% VaR threshold."
            )
        with st.expander("Maximum Drawdown explanation"):
            st.write(
                "Maximum drawdown measures the largest historical decline from a previous portfolio peak."
            )

    except Exception as exc:  # pragma: no cover - UI error handling path
        st.error(f"Risk analysis failed: {exc}")

with backtesting_tab:
    try:
        if daily_returns.empty or prices.empty:
            raise ValueError("Insufficient historical data is available for a backtest.")

        initial_investment = st.number_input(
            "Initial Investment ($)",
            min_value=1000.0,
            value=10000.0,
            step=1000.0,
            format="%.0f",
        )

        max_sharpe_weights, _, _, _, _ = optimize_max_sharpe(
            expected_returns,
            covariance_matrix,
            risk_free_rate=risk_free_rate,
        )

        optimized_value_series, equal_value_series, optimized_metrics, equal_metrics = compare_portfolios(
            returns=daily_returns,
            optimized_weights=max_sharpe_weights,
            risk_free_rate=risk_free_rate,
            initial_investment=float(initial_investment),
        )

        st.subheader("Investment Comparison")
        metric_col_1, metric_col_2 = st.columns(2)
        metric_col_1.metric(
            "Maximum Sharpe Final Value",
            f"${optimized_value_series.iloc[-1]:,.2f}",
        )
        metric_col_2.metric(
            "Equal-Weight Final Value",
            f"${equal_value_series.iloc[-1]:,.2f}",
        )

        metric_col_3, metric_col_4 = st.columns(2)
        metric_col_3.metric(
            "Maximum Sharpe Cumulative Return",
            f"{optimized_metrics['cumulative_return']:.2%}",
        )
        metric_col_4.metric(
            "Equal-Weight Cumulative Return",
            f"{equal_metrics['cumulative_return']:.2%}",
        )

        growth_df = pd.DataFrame(
            {
                "Date": optimized_value_series.index,
                "Maximum Sharpe Portfolio": optimized_value_series.to_numpy(dtype=float),
                "Equal-Weight Portfolio": equal_value_series.to_numpy(dtype=float),
            }
        )

        growth_fig = go.Figure()
        growth_fig.add_trace(
            go.Scatter(
                x=growth_df["Date"],
                y=growth_df["Maximum Sharpe Portfolio"],
                mode="lines",
                name="Maximum Sharpe Portfolio",
            )
        )
        growth_fig.add_trace(
            go.Scatter(
                x=growth_df["Date"],
                y=growth_df["Equal-Weight Portfolio"],
                mode="lines",
                name="Equal-Weight Portfolio",
            )
        )
        growth_fig.update_layout(
            title="Portfolio Growth: Optimized vs Equal Weight",
            xaxis_title="Date",
            yaxis_title="Portfolio Value ($)",
            template="plotly_white",
            legend_title="Portfolio",
        )
        st.plotly_chart(growth_fig, use_container_width=True)

        comparison_df = pd.DataFrame(
            {
                "Metric": [
                    "Cumulative Return",
                    "Annualized Return",
                    "Annualized Volatility",
                    "Sharpe Ratio",
                    "Maximum Drawdown",
                ],
                "Maximum Sharpe Portfolio": [
                    optimized_metrics["cumulative_return"],
                    optimized_metrics["annualized_return"],
                    optimized_metrics["annualized_volatility"],
                    optimized_metrics["sharpe_ratio"],
                    optimized_metrics["maximum_drawdown"],
                ],
                "Equal-Weight Portfolio": [
                    equal_metrics["cumulative_return"],
                    equal_metrics["annualized_return"],
                    equal_metrics["annualized_volatility"],
                    equal_metrics["sharpe_ratio"],
                    equal_metrics["maximum_drawdown"],
                ],
            }
        )

        st.subheader("Performance Comparison")
        formatted_df = pd.DataFrame(
            {
                "Maximum Sharpe Portfolio": [
                    f"{optimized_metrics['cumulative_return']:.2%}",
                    f"{optimized_metrics['annualized_return']:.2%}",
                    f"{optimized_metrics['annualized_volatility']:.2%}",
                    f"{optimized_metrics['sharpe_ratio']:.4f}",
                    f"{optimized_metrics['maximum_drawdown']:.2%}",
                ],
                "Equal-Weight Portfolio": [
                    f"{equal_metrics['cumulative_return']:.2%}",
                    f"{equal_metrics['annualized_return']:.2%}",
                    f"{equal_metrics['annualized_volatility']:.2%}",
                    f"{equal_metrics['sharpe_ratio']:.4f}",
                    f"{equal_metrics['maximum_drawdown']:.2%}",
                ],
            },
            index=[
                "Cumulative Return",
                "Annualized Return",
                "Annualized Volatility",
                "Sharpe Ratio",
                "Maximum Drawdown",
            ],
        )
        st.dataframe(formatted_df, use_container_width=True)

        st.write(
            "Backtesting applies the portfolio allocation to historical asset returns to evaluate how the strategy would have performed over the selected historical period. The equal-weight portfolio is used as a simple benchmark."
        )
        st.warning("This is a historical backtest and does not guarantee future performance.")

    except Exception as exc:  # pragma: no cover - UI error handling path
        st.error(f"Backtesting failed: {exc}")

st.divider()
st.caption("Educational project based on Modern Portfolio Theory. Historical performance does not guarantee future results.")
