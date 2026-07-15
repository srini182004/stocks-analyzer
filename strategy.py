"""
strategy.py
Signal generators. Each function takes an OHLC DataFrame and returns a
'signal' column: 1 = go long, -1 = go short/exit, 0 = hold/no position.

Kept deliberately simple and decoupled from execution — swap or add
strategies here without touching backtest.py or executor.py.
"""

import pandas as pd


def momentum_ma_crossover(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.DataFrame:
    """
    Classic trend-following: go long when the fast moving average crosses
    above the slow one, exit when it crosses back below.
    """
    df = df.copy()
    df["fast_ma"] = df["Close"].rolling(fast).mean()
    df["slow_ma"] = df["Close"].rolling(slow).mean()

    df["signal"] = 0
    df.loc[df["fast_ma"] > df["slow_ma"], "signal"] = 1
    df.loc[df["fast_ma"] <= df["slow_ma"], "signal"] = 0
    return df


def mean_reversion_rsi(df: pd.DataFrame, period: int = 14, oversold: int = 30, overbought: int = 70) -> pd.DataFrame:
    """
    Buy when RSI signals oversold (expecting a bounce back up),
    exit/avoid when RSI signals overbought.
    """
    df = df.copy()
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))

    # hold position between oversold entry and overbought exit
    in_position = False
    positions = []
    for rsi_val in df["rsi"]:
        if pd.isna(rsi_val):
            positions.append(0)
            continue
        if rsi_val < oversold:
            in_position = True
        elif rsi_val > overbought:
            in_position = False
        positions.append(1 if in_position else 0)
    df["signal"] = positions
    return df
