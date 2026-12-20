"""Root Purge: a linear forecaster trained with gradient descent."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import n_windows, get_windows


class Linear(nn.Module):
    """y = x @ W, no bias, the same W for every channel."""
    def __init__(self, L, H):
        super().__init__()
        self.W = nn.Parameter((torch.rand(L, H) * 2 - 1) / L ** 0.5)   # small random start

    def forward(self, x):                    # x: (batch, channels, L)
        return x @ self.W                    # -> (batch, channels, H)


def centred_windows(series, starts, L, H):
    x, y = get_windows(series, starts, L, H)
    m = x.mean(dim=-1, keepdim=True)         # instance normalisation
    return x - m, y - m


def root_purge_loss(model, x, y, lam):
    pred = model(x)
    mse = F.mse_loss(pred, y)
    if lam == 0:
        return mse
    res = (y - pred).detach()                # leftover error, treated as fixed data
    L, H = x.shape[-1], y.shape[-1]
    # put the H residual values at a random position inside L zeros
    offset = torch.randint(0, L - H + 1, res.shape[:2])[..., None]
    idx = torch.arange(L) - offset
    inside = (idx >= 0) & (idx < H)
    res_L = res.gather(-1, idx.clamp(0, H - 1)) * inside
    purge = (model(res_L) ** 2).mean()       # the model should output ~0 for noise
    return mse + lam * (L / H) * purge


@torch.no_grad()
def evaluate(model, series, L, H):
    x, y = centred_windows(series, torch.arange(n_windows(series, L, H)), L, H)
    err = model(x) - y
    return (err ** 2).mean().item(), err.abs().mean().item()


def fit(series_train, series_val, L, H, lam, seed, steps=5000, lr=5e-4, batch=128, every=50):
    torch.manual_seed(seed)
    model = Linear(L, H)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = n_windows(series_train, L, H)
    best_val, best_state = np.inf, None
    for step in range(1, steps + 1):
        x, y = centred_windows(series_train, torch.randint(0, n, (batch,)), L, H)
        loss = root_purge_loss(model, x, y, lam)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % every == 0:
            val = evaluate(model, series_val, L, H)[0]
            if val < best_val:
                best_val, best_state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_val