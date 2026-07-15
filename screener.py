"""
screener.py
Runs both strategies across a list of stocks and ranks them by backtested
performance. This is NOT investment advice — it's a way to compare how a
given strategy would have performed historically across different stocks.
Past performance does not guarantee future results.

Usage:
    python3 screener.py
    python3 screener.py RELIANCE.NS TCS.NS INFY.NS HDFCBANK.NS
"""

import sys
import pandas as pd

from data_feed import fetch_historical
from strategy import momentum_ma_crossover, mean_reversion_rsi
from backtest import run_backtest

DEFAULT_WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "ITC.NS", "LT.NS", "TATAMOTORS.NS", "WIPRO.NS",
]


def score_stock(symbol: str, period: str = "6mo") -> dict:
    df = fetch_historical(symbol, period=period)
    if df.empty or len(df) < 60:
        return None

    mom_df = momentum_ma_crossover(df)
    mom_result = run_backtest(mom_df)

    mr_df = mean_reversion_rsi(df)
    mr_result = run_backtest(mr_df)

    return {
        "symbol": symbol,
        "buy_hold_return_pct": round(mom_result["buy_hold_return_pct"], 2),
        "momentum_return_pct": round(mom_result["total_return_pct"], 2),
        "momentum_max_dd_pct": round(mom_result["max_drawdown_pct"], 2),
        "mean_rev_return_pct": round(mr_result["total_return_pct"], 2),
        "mean_rev_max_dd_pct": round(mr_result["max_drawdown_pct"], 2),
        "best_strategy": "Momentum" if mom_result["total_return_pct"] > mr_result["total_return_pct"] else "Mean Reversion",
        "best_return_pct": round(max(mom_result["total_return_pct"], mr_result["total_return_pct"]), 2),
    }


def main():
    symbols = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_WATCHLIST
    print(f"Scanning {len(symbols)} stocks... this may take a moment.\n")

    rows = []
    for sym in symbols:
        result = score_stock(sym)
        if result:
            rows.append(result)
        else:
            print(f"Skipped {sym} — insufficient data")

    if not rows:
        print("No results.")
        return

    df = pd.DataFrame(rows).sort_values("best_return_pct", ascending=False)
    df.index = range(1, len(df) + 1)

    pd.set_option("display.width", 140)
    print("\n=== Backtest Ranking (last 6 months, historical only) ===\n")
    print(df.to_string())

    print(
        "\nNOTE: This ranks stocks by how each strategy WOULD HAVE performed "
        "historically. It is not a prediction or a recommendation to buy. "
        "Markets change — a strategy that worked well in the past can fail "
        "going forward. Always do your own research and consider your risk "
        "tolerance before investing real money."
    )

    df.to_csv("screener_results.csv")
    print("\nSaved full results to screener_results.csv")


if __name__ == "__main__":
    main()
