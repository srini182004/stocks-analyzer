"""
main.py
Runs both momentum and mean-reversion strategies on the same symbol,
backtests each, and compares results side by side.

Usage:
    python3 main.py RELIANCE.NS
"""

import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_feed import fetch_historical
from strategy import momentum_ma_crossover, mean_reversion_rsi
from backtest import run_backtest, print_summary


def main():
    symbol = sys.argv[1] if len(sys.argv) > 1 else "RELIANCE.NS"
    print(f"Fetching data for {symbol}...")
    df = fetch_historical(symbol, period="6mo")

    # Strategy 1: Momentum
    mom_df = momentum_ma_crossover(df)
    mom_result = run_backtest(mom_df)
    print_summary("Momentum (MA Crossover)", mom_result)

    # Strategy 2: Mean reversion
    mr_df = mean_reversion_rsi(df)
    mr_result = run_backtest(mr_df)
    print_summary("Mean Reversion (RSI)", mr_result)

    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(mom_result["equity_curve"].index, mom_result["equity_curve"], label="Momentum")
    ax.plot(mr_result["equity_curve"].index, mr_result["equity_curve"], label="Mean Reversion")
    ax.axhline(100_000, color="gray", linestyle="--", linewidth=1, label="Starting capital")
    ax.set_title(f"Strategy Comparison — {symbol}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (₹)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("strategy_comparison.png", dpi=150)
    print("\nChart saved to strategy_comparison.png")


if __name__ == "__main__":
    main()
