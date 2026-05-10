import yfinance as yf
import pandas as pd
from config import CONFIG


def fetch_data():
    ticker = CONFIG["TICKER"]
    df = yf.download(ticker, period=CONFIG["PERIOD"], auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def split_data(df):
    split = int(len(df) * CONFIG["TRAIN_SPLIT"])
    return df.iloc[:split].copy(), df.iloc[split:].copy()
