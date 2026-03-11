import pandas as pd
import numpy as np


def load_btc_data(filepath: str) -> pd.DataFrame:
    """Load hourly BTC/USDT candles and compute log returns."""
    df = pd.read_csv(filepath, parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df = df.dropna(subset=["log_return"]).reset_index(drop=True)
    return df
