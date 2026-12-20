"""D task, robustness sweep. Changes ONE thing at a time from the default
(lookback 720, all training data, no added noise), at horizon H=96, over 5 seeds.

Includes a learning curve (10, 25, 50, 75, 100% of the training data) and ridge (book ch. 4).
Run:  python run_sweep.py ETTh1      (then ETTh2)
Writes results/<dataset>_sweep.csv and figs/<dataset>_sweep.png
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import models, train, book
from data import load_dataset

NAME = sys.argv[1] if len(sys.argv) > 1 else "ETTh1"
H = 96
SEEDS = (2021, 2022, 2023, 2024, 2025)
LAM = 0.5                      # chosen on validation in every E run
os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
ds = load_dataset(NAME)


def make_split(L, frac=1.0, noise=0.0, seed=0):
    """Like data.split, but can keep only the LAST `frac` of the training data
    and add Gaussian noise (std in standardised units) to the TRAINING part only.
    Validation and test stay clean, so the score measures real forecasting skill."""
    d, (b1, b2, b3) = ds["data"], ds["borders"]
    tr = d[:b1]
    if frac < 1.0:
        tr = tr[-int(len(tr) * frac):]
    if noise > 0:
        tr = tr + noise * np.random.default_rng(seed).normal(size=tr.shape)
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)
    return dict(train=t(tr), val=t(d[b1 - L:b2]), test=t(d[b2 - L:b3]))


settings = [("noise", v, dict(noise=v)) for v in (0.0, 0.25, 0.5, 1.0)]
settings += [("train_frac", v, dict(frac=v)) for v in (0.1, 0.25, 0.5, 0.75)]  # learning curve; 1.0 = the noise=0 run
settings += [("lookback", v, dict(L=v)) for v in (96, 336)]               # 720 = the noise=0 run

rows = []
def add(kind, value, method, seed, hp, mse, mae):
    rows.append(dict(kind=kind, value=value, method=method, seed=seed, hp=hp, test_mse=mse, test_mae=mae))
    print(f"{time.strftime('%H:%M:%S')}  {kind}={value} {method:10s} seed={seed}: test MSE {mse:.4f}", flush=True)

for kind, value, kw in settings:
    L = kw.get("L", 720)
    for seed in SEEDS:
        s = make_split(L, kw.get("frac", 1.0), kw.get("noise", 0.0), seed)
        # closed-form models: only the added noise is random, so run them once otherwise
        if seed == SEEDS[0] or kind == "noise":
            Xtr, _ = models.make_xy(s["train"], L, H)
            W = models.fit_ols(s["train"], L, H)
            V = models.rrr_shapes(W, Xtr)
            ranks = [2, 4, 6, 8, 10] + list(range(12, H + 1, 6))
            r = ranks[int(np.argmin([models.evaluate(models.rrr(W, V, k), s["val"], L, H)[0] for k in ranks]))]
            add(kind, value, "OLS", seed, None, *models.evaluate(W, s["test"], L, H))
            add(kind, value, "RRR", seed, r, *models.evaluate(models.rrr(W, V, r), s["test"], L, H))
            Wg, alpha = book.fit_ridge(s, L, H)            # ridge (book ch. 4), alpha chosen on validation
            add(kind, value, "Ridge", seed, alpha, *models.evaluate(Wg, s["test"], L, H))
        for name, lam in (("GD-linear", 0.0), ("RootPurge", LAM)):
            m, _ = train.fit(s["train"], s["val"], L, H, lam=lam, seed=seed)
            add(kind, value, name, seed, lam, *train.evaluate(m, s["test"], L, H))
        pd.DataFrame(rows).to_csv(f"results/{NAME}_sweep.csv", index=False)

# regularisation strength: Root Purge with many lambdas, default setting
s = make_split(720)
for lam in (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0):
    for seed in SEEDS:
        m, _ = train.fit(s["train"], s["val"], 720, H, lam=lam, seed=seed)
        add("lambda", lam, "RootPurge", seed, lam, *train.evaluate(m, s["test"], 720, H))
    pd.DataFrame(rows).to_csv(f"results/{NAME}_sweep.csv", index=False)

# ---------------------------------------------------------------- figure + table
df = pd.DataFrame(rows)
df.to_csv(f"results/{NAME}_sweep.csv", index=False)
ci = lambda x: 0.0 if len(x) < 2 else stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
agg = df.groupby(["kind", "value", "method"]).test_mse.agg(mean="mean", ci=ci, n="count").reset_index()
# the default setting (noise 0) is also train_frac 1.0 and lookback 720
base = agg[(agg.kind == "noise") & (agg.value == 0.0)]
agg = pd.concat([agg, base.assign(kind="train_frac", value=1.0), base.assign(kind="lookback", value=720)])
agg.to_csv(f"results/{NAME}_sweep_table.csv", index=False)

fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
labels = {"noise": "std of noise added to training data", "train_frac": "fraction of training data used",
          "lookback": "lookback window L (hours)", "lambda": "Root Purge λ"}
for ax, kind in zip(axes, labels):
    for method, g in agg[agg.kind == kind].groupby("method"):
        g = g.sort_values("value")
        x = np.arange(len(g)) if kind == "lambda" else g.value
        ax.errorbar(x, g["mean"], yerr=g.ci, marker="o", ms=4, capsize=3, label=method)
        if kind == "lambda":
            ax.set_xticks(x); ax.set_xticklabels(g.value)
    if kind == "lambda":
        gd = base[base.method == "GD-linear"]["mean"].iloc[0]
        ax.axhline(gd, color="gray", ls=":", label="GD-linear (λ=0)")
    ax.set_xlabel(labels[kind]); ax.set_ylabel("test MSE"); ax.legend(fontsize=8)
fig.suptitle(f"{NAME}: robustness, H={H} (mean ± 95% CI over 5 seeds)")
fig.tight_layout(); fig.savefig(f"figs/{NAME}_sweep.png", dpi=150)
print("\n" + agg.pivot_table(index=["kind", "value"], columns="method", values="mean").round(3).to_string())
