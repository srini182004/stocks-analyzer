"""
data_feed.py
Fetches historical OHLC data for backtesting.

Primary source: yfinance (free, works for NSE stocks with .NS suffix, e.g. "RELIANCE.NS")
Fallback: generates a synthetic-but-realistic price series so you can test the
          strategy logic even without internet access (e.g. in a sandboxed environment).

Once you're ready to go live, swap this module for calls to the Groww API
(growwapi.GrowwAPI().get_historical_candles(...)) — same DataFrame shape, so
nothing else in the project needs to change.
"""

import numpy as np
import pandas as pd


def fetch_historical(symbol: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    """
    Returns a DataFrame with columns: Open, High, Low, Close, Volume
    indexed by date.
    """
    try:
        import yfinance as yf
        df = yf.download(symbol, period=period, interval=interval, progress=False)
        if df.empty:
            raise ValueError("Empty data from yfinance")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["Open", "High", "Low", "Close", "Volume"]]
    except Exception as e:
        print(f"[data_feed] Live fetch failed ({e}). Falling back to synthetic data for demo purposes.")
        return _synthetic_data(symbol, days=180)


def _synthetic_data(symbol: str, days: int = 180) -> pd.DataFrame:
    """
    Generates a plausible daily price series using a random walk with drift
    and volatility clustering, purely so the strategy/backtest code has
    something realistic to chew on when live data isn't reachable.
    NOT real market data — for structure/logic testing only.
    """
    rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=days)

    # Random walk with mild drift + occasional volatility regime shifts
    returns = rng.normal(loc=0.0003, scale=0.015, size=days)
    regime_shift = rng.integers(0, days, size=days // 20)
    returns[regime_shift] *= 3  # occasional shocks

    price = 1000 * np.exp(np.cumsum(returns))  # start around 1000
    close = price
    open_ = close * (1 + rng.normal(0, 0.003, days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, days)))
    volume = rng.integers(100_000, 2_000_000, size=days)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df


if __name__ == "__main__":
    df = fetch_historical("RELIANCE.NS")
    print(df.tail())
