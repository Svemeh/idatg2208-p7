"""E task: plain linear vs RRR vs Root Purge on one dataset, 5 seeds, two horizons.

Run:  python run_e.py ETTh1
Writes results/<dataset>_E.csv, results/<dataset>_E_table.csv and figs/<dataset>_roots_H*.png
"""
import os, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import models, train
from data import load_dataset, split
from roots import characteristic_roots, spectrum

NAME = sys.argv[1] if len(sys.argv) > 1 else "ETTh1"
L = 720
HORIZONS = (96, 336)
SEEDS = (2021, 2022, 2023, 2024, 2025)
PAPER_GRID = (0.125, 0.25, 0.5)       # the paper's grid for Root Purge
LAMBDAS = PAPER_GRID + (1.0, 2.0, 4.0) # wider grid: still chosen on VALIDATION only
os.makedirs("results", exist_ok=True)
os.makedirs("figs", exist_ok=True)

ds = load_dataset(NAME)
s = split(ds, L)
rows, weights = [], {}


def add(H, method, seed, hp, W_or_model):
    if isinstance(W_or_model, np.ndarray):
        val = models.evaluate(W_or_model, s["val"], L, H)[0]
        mse, mae = models.evaluate(W_or_model, s["test"], L, H)
    else:
        val = train.evaluate(W_or_model, s["val"], L, H)[0]
        mse, mae = train.evaluate(W_or_model, s["test"], L, H)
    rows.append(dict(H=H, method=method, seed=seed, hp=hp, val_mse=val, test_mse=mse, test_mae=mae))
    print(f"{time.strftime('%H:%M:%S')}  H={H} {method:10s} seed={seed} hp={hp}: test MSE {mse:.4f}", flush=True)


for H in HORIZONS:
    # ---- closed-form models: no randomness, so one run each
    Xtr, _ = models.make_xy(s["train"], L, H)
    W = models.fit_ols(s["train"], L, H)
    add(H, "OLS", None, None, W)
    V = models.rrr_shapes(W, Xtr)
    ranks = [2, 4, 6, 8, 10] + list(range(12, H + 1, 6))
    vals = [models.evaluate(models.rrr(W, V, r), s["val"], L, H)[0] for r in ranks]
    r_best = ranks[int(np.argmin(vals))]                 # rank chosen on VALIDATION
    W_rrr = models.rrr(W, V, r_best)
    add(H, "RRR", None, r_best, W_rrr)
    weights[H] = {"OLS": W, "RRR": W_rrr}

    # ---- gradient-descent models: 5 seeds each
    for seed in SEEDS:
        for lam in (0.0,) + LAMBDAS:
            model, _ = train.fit(s["train"], s["val"], L, H, lam=lam, seed=seed)
            add(H, "GD-linear" if lam == 0 else "RootPurge", seed, lam, model)
            if seed == SEEDS[0] and lam == 0.25:
                weights[H]["Root Purge (λ=0.25)"] = model.W.detach().numpy()
        pd.DataFrame(rows).to_csv(f"results/{NAME}_E.csv", index=False)   # save as we go

df = pd.DataFrame(rows)
df.to_csv(f"results/{NAME}_E.csv", index=False)


# ---------------------------------------------------------------- summary table
def ci95(x):
    """Half-width of the 95% confidence interval of the mean over seeds."""
    x = np.asarray(x)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


table = []
for H, g in df.groupby("H"):
    for m in ("OLS", "RRR"):
        r = g[g.method == m].iloc[0]
        table.append(dict(H=H, method=m, choice=r.hp, MSE=f"{r.test_mse:.3f}", MAE=f"{r.test_mae:.3f}"))
    gd = g[g.method == "GD-linear"]
    table.append(dict(H=H, method="GD-linear (λ=0)", choice="",
                      MSE=f"{gd.test_mse.mean():.3f} ± {ci95(gd.test_mse):.3f}",
                      MAE=f"{gd.test_mae.mean():.3f} ± {ci95(gd.test_mae):.3f}"))
    rp = g[g.method == "RootPurge"]
    for label, grid in (("Root Purge (paper grid)", PAPER_GRID), ("Root Purge (wide grid)", LAMBDAS)):
        r = rp[rp.hp.isin(grid)]
        sel = r.loc[r.groupby("seed").val_mse.idxmin()]   # λ chosen on VALIDATION, per seed
        table.append(dict(H=H, method=label, choice="λ=" + ",".join(f"{v:g}" for v in sel.hp),
                          MSE=f"{sel.test_mse.mean():.3f} ± {ci95(sel.test_mse):.3f}",
                          MAE=f"{sel.test_mae.mean():.3f} ± {ci95(sel.test_mae):.3f}"))
table = pd.DataFrame(table)
table.to_csv(f"results/{NAME}_E_table.csv", index=False)
print("\n" + table.to_string(index=False))

# ---------------------------------------------------------------- root plots
theta = np.linspace(0, 2 * np.pi, 400)
for H, Ws in weights.items():
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (name, Wm) in zip(axes[:3], Ws.items()):
        r = characteristic_roots(Wm)
        ax.plot(np.cos(theta), np.sin(theta), "k-", lw=0.6)          # unit circle
        ax.scatter(r.real, r.imag, s=6, alpha=0.6)
        ax.set_aspect("equal"); ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
        ax.set_title(name); ax.set_xlabel("real part"); ax.set_ylabel("imaginary part")
        axes[3].plot(np.sort(np.abs(r))[::-1], label=name)
    axes[3].axhline(1, color="k", ls=":")
    axes[3].set_xlabel("root number (sorted)"); axes[3].set_ylabel("|r| (distance from 0)")
    axes[3].set_title("Root sizes"); axes[3].legend(fontsize=8)
    fig.suptitle(f"{NAME}: characteristic roots of the learned one-step rule, H={H}")
    fig.tight_layout(); fig.savefig(f"figs/{NAME}_roots_H{H}.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- spectra (roots as frequencies)
periods = np.exp(np.linspace(np.log(3), np.log(400), 3000))
fig, axes = plt.subplots(1, len(weights), figsize=(7 * len(weights), 3.8), squeeze=False)
for ax, (H, Ws) in zip(axes[0], weights.items()):
    for name, Wm in Ws.items():
        ax.plot(periods, spectrum(Wm, periods), lw=1, label=name)
    for p in (12, 24, 168):                       # half-day, day, week
        ax.axvline(p, color="k", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("period (hours), log scale; dotted = 12 h, 24 h, 168 h"); ax.set_ylabel("model spectrum")
    ax.set_title(f"H={H}"); ax.legend(fontsize=8)
fig.suptitle(f"{NAME}: cycles each model has learned (peaks = roots near the unit circle)")
fig.tight_layout(); fig.savefig(f"figs/{NAME}_spectrum.png", dpi=150); plt.close(fig)
print("figures saved in figs/")
