"""Loading, standardising and windowing the data."""
import numpy as np
import pandas as pd
import torch


def load_dataset(name, data_dir="data"):
    """Read a CSV, standardise it with TRAIN statistics, and return the split points."""
    df = pd.read_csv(f"{data_dir}/{name}.csv")
    values = df.iloc[:, 1:].to_numpy(np.float64)    # drop the date column

    if name.startswith("ETTh"):
        # 12 months train, 4 months validation, 4 months test (hourly data)
        borders = (12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24)
    else:
        # 70% / 10% / 20% split (used for Weather)
        n = len(values)
        borders = (int(n * 0.7), n - int(n * 0.2), n)

    train = values[:borders[0]]
    mean, std = train.mean(axis=0), train.std(axis=0)
    data = (values - mean) / std
    return dict(name=name, data=data, borders=borders, columns=list(df.columns[1:]))


def split(ds, L):
    """Cut the series into train / val / test parts.
    Val and test start L steps early, so their first window has a full lookback."""
    d = ds["data"]
    b1, b2, b3 = ds["borders"]
    to_tensor = lambda a: torch.tensor(a, dtype=torch.float32)
    return dict(train=to_tensor(d[:b1]),
                val=to_tensor(d[b1 - L:b2]),
                test=to_tensor(d[b2 - L:b3]))


def n_windows(series, L, H):
    """How many (input, target) pairs fit in a series."""
    return series.shape[0] - L - H + 1


def get_windows(series, starts, L, H):
    """Windows starting at the given positions.
    Returns x with shape (batch, channels, L) and y with shape (batch, channels, H)."""
    idx = starts[:, None] + torch.arange(L + H)       # (batch, L+H) row numbers
    w = series[idx].transpose(1, 2)                   # (batch, channels, L+H)
    return w[..., :L], w[..., L:]