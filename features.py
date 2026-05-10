import numpy as np
from config import CONFIG


def log_return(close):
    return np.log(close / close.shift(1)).fillna(0).values


def rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return (100 - 100 / (1 + rs)).fillna(50).values


def macd(close, fast=12, slow=26):
    return (close.ewm(span=fast).mean() - close.ewm(span=slow).mean()).fillna(0).values


def norm_volume(volume):
    v = volume.values.astype(float)
    return (v - v.mean()) / (v.std() + 1e-9)


def build_features(df):
    return np.column_stack([
        log_return(df["Close"]),
        rsi(df["Close"]),
        macd(df["Close"]),
        norm_volume(df["Volume"]),
    ])


def normalize(train_feat, val_feat):
    mn = train_feat.min(axis=0)
    mx = train_feat.max(axis=0)
    rng = mx - mn + 1e-9
    return (train_feat - mn) / rng, (val_feat - mn) / rng


def build_windows(features):
    W = CONFIG["WINDOW_SIZE"]
    return np.array([features[i - W:i] for i in range(W, len(features))])
