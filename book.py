"""Book techniques for the B task: ridge (ch. 4), early stopping (ch. 4), a small 1D CNN (ch. 13),
and an average of two forecasters (used for the A task)."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import models, train
from data import n_windows

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


# ------------------------------------------------------------------ ridge (closed form)
def fit_ridge(s, L, H):
    """Ridge regression: W = (XᵀX/N + αI)⁻¹ XᵀY/N.
    The extra αI punishes large weights (book ch. 4) and also fixes the
    'no inverse' problem of plain OLS. α is chosen on the VALIDATION set."""
    X, Y = models.make_xy(s["train"], L, H)
    N = len(X)
    XtX, XtY = X.T @ X / N, X.T @ Y / N
    best = None
    for a in ALPHAS:
        W = np.linalg.solve(XtX + a * np.eye(L), XtY)
        val = models.evaluate(W, s["val"], L, H)[0]
        if best is None or val < best[0]:
            best = (val, a, W)
    return best[2], best[1]                     # weights, chosen alpha


# ------------------------------------------------------------------ 1D CNN (ch. 13)
class CNN1D(nn.Module):
    """Two 1D convolution layers that slide over the 720-hour input and learn
    local patterns (like a daily bump), then one linear layer that turns them
    into the H-step forecast. Each channel is processed separately."""
    def __init__(self, L, H, dropout=0.1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=24, stride=8), nn.ReLU(),     # 24 h filters
            nn.Conv1d(16, 32, kernel_size=6, stride=2), nn.ReLU(),
            nn.Flatten(), nn.Dropout(dropout))
        with torch.no_grad():
            n = self.features(torch.zeros(1, 1, L)).shape[1]
        self.head = nn.Linear(n, H)

    def forward(self, x):                        # x: (batch, channels, L)
        B, C, L = x.shape
        return self.head(self.features(x.reshape(B * C, 1, L))).reshape(B, C, -1)


class Average(nn.Module):
    """Forecast = mean of the member models' forecasts (A task)."""
    def __init__(self, *members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        return torch.stack([m(x) for m in self.members]).mean(0)


# ------------------------------------------------------------------ training with early stopping
def fit_es(make_model, s, L, H, seed, lam=0.0, lr=5e-4, max_steps=5000, batch=128, every=50, patience=10):
    """Like train.fit, but STOPS when the validation error has not improved for
    `patience` checks (book ch. 4: early stopping), then returns the best weights.
    lam > 0 adds the Root Purge penalty (only meaningful for linear models)."""
    torch.manual_seed(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = n_windows(s["train"], L, H)
    best_val, best_state, bad = np.inf, None, 0
    for step in range(1, max_steps + 1):
        model.train()
        x, y = train.centred_windows(s["train"], torch.randint(0, n, (batch,)), L, H)
        loss = train.root_purge_loss(model, x, y, lam) if lam > 0 else F.mse_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % every == 0:
            model.eval()
            val = train.evaluate(model, s["val"], L, H)[0]
            if val < best_val:
                best_val, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    model.eval()
    return model, step
