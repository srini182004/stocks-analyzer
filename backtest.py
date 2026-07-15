"""
backtest.py
Simulates a strategy's 'signal' column against historical prices.
Includes basic risk controls (stop-loss) and transaction cost assumptions
so results aren't unrealistically optimistic.
"""

import pandas as pd


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 100_000,
    txn_cost_pct: float = 0.001,   # 0.1% per trade, rough brokerage+slippage estimate
    stop_loss_pct: float = 0.03,   # exit if position drops 3% from entry
) -> dict:
    """
    df must have a 'signal' column (1 = long, 0 = flat) and a 'Close' column.
    Returns a dict with equity curve, trade log, and summary stats.
    """
    df = df.dropna(subset=["signal"]).copy()
    cash = initial_capital
    shares = 0
    entry_price = None
    equity_curve = []
    trades = []

    for date, row in df.iterrows():
        price = row["Close"]
        signal = row["signal"]

        # stop-loss check while holding a position
        if shares > 0 and entry_price is not None:
            if price <= entry_price * (1 - stop_loss_pct):
                proceeds = shares * price * (1 - txn_cost_pct)
                cash += proceeds
                trades.append({"date": date, "action": "STOP_LOSS_SELL", "price": price, "shares": shares})
                shares = 0
                entry_price = None

        # strategy-driven entries/exits
        if signal == 1 and shares == 0:
            shares = int(cash // (price * (1 + txn_cost_pct)))
            if shares > 0:
                cost = shares * price * (1 + txn_cost_pct)
                cash -= cost
                entry_price = price
                trades.append({"date": date, "action": "BUY", "price": price, "shares": shares})
        elif signal == 0 and shares > 0:
            proceeds = shares * price * (1 - txn_cost_pct)
            cash += proceeds
            trades.append({"date": date, "action": "SELL", "price": price, "shares": shares})
            shares = 0
            entry_price = None

        equity_curve.append(cash + shares * price)

    df["equity"] = equity_curve
    final_equity = equity_curve[-1] if equity_curve else initial_capital

    total_return_pct = (final_equity / initial_capital - 1) * 100
    buy_hold_return_pct = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100

    # max drawdown
    running_max = df["equity"].cummax()
    drawdown = (df["equity"] - running_max) / running_max
    max_drawdown_pct = drawdown.min() * 100

    return {
        "equity_curve": df["equity"],
        "trades": pd.DataFrame(trades),
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "buy_hold_return_pct": buy_hold_return_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "num_trades": len(trades),
    }


def print_summary(name: str, result: dict):
    print(f"\n--- {name} ---")
    print(f"Final equity:        Rs.{result['final_equity']:,.2f}")
    print(f"Strategy return:     {result['total_return_pct']:.2f}%")
    print(f"Buy & hold return:   {result['buy_hold_return_pct']:.2f}%")
    print(f"Max drawdown:        {result['max_drawdown_pct']:.2f}%")
    print(f"Number of trades:    {result['num_trades']}")
