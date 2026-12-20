"""Closed-form linear forecasters."""
import numpy as np
import torch
from data import n_windows, get_windows


def make_xy(series, L, H):
    """All windows of a series as a regression problem.
    Returns centred X (rows = windows x channels, L columns),
    centred Y (same rows, H columns)."""
    starts = torch.arange(n_windows(series, L, H))
    x, y = get_windows(series, starts, L, H)          # (N, C, L), (N, C, H)
    # AI-assisted (Claude): helped diagnose the OLS precision bug; see report appendix.
    x, y = x.double(), y.double()                     # float64 BEFORE centring (see fit_ols)
    m = x.mean(dim=-1, keepdim=True)                  # each window's own average
    x, y = x - m, y - m                               # instance normalisation
    X = x.reshape(-1, L).numpy()                      # every channel = its own row
    Y = y.reshape(-1, H).numpy()
    return X, Y

# AI-assisted (Claude): float64 centring + rcond fix for the OLS precision bug; see report appendix.
def fit_ols(series, L, H):
    """W = pseudo-inverse(X) @ Y, the least-squares solution."""
    X, Y = make_xy(series, L, H)
    # Every centred row sums to 0, so one direction of X carries no information.
    # In float32 rounding that direction looked like a tiny (1e-7) but non-zero value, and
    # lstsq gave it huge weights (up to ~3000). rcond=1e-6 makes sure it is dropped.
    W, *_ = np.linalg.lstsq(X, Y, rcond=1e-6)
    return W                                          # shape (L, H)


def evaluate(W, series, L, H):
    """Test MSE and MAE. Adding the mean back cancels in (prediction - truth),
    so we can compare the centred versions directly."""
    X, Y = make_xy(series, L, H)
    err = X @ W - Y
    return (err ** 2).mean(), np.abs(err).mean()

def rrr_shapes(W, X_train):
    """The forecast shapes, strongest first: right singular vectors of X W."""
    _, _, Vt = np.linalg.svd(X_train @ W, full_matrices=False)
    return Vt.T                                       # (H, H), column k = k-th shape


def rrr(W, V, r):
    """Reduced-Rank Regression: keep only the r strongest forecast shapes."""
    Vr = V[:, :r]
    return W @ Vr @ Vr.T


def dwrr(W, r):
    """Direct Weight Rank Reduction: keep the r strongest patterns of W."""
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    return U[:, :r] @ np.diag(S[:r]) @ Vt[:r, :]
