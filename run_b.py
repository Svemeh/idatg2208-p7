"""B task (+ the forecast averages needed for A): book techniques vs plain linear and Root Purge,
on the 'failure-atlas' settings: default, added noise, little data, long horizon. 5 seeds.

Run:  python run_b.py ETTh1      (and ETTh2)
Writes results/<ds>_B.csv (every seed), results/<ds>_B_table.csv, figs/<ds>_B.png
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
L, LAM = 720, 0.5
SEEDS = (2021, 2022, 2023, 2024, 2025)
SETTINGS = [  # (label, H, noise, fraction of training data)
    ("default H=96", 96, 0.0, 1.0),
    ("default H=336", 336, 0.0, 1.0),
    ("noise 0.5", 96, 0.5, 1.0),
    ("noise 1.0", 96, 1.0, 1.0),
    ("25% data", 96, 0.0, 0.25),
]
os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
ds = load_dataset(NAME)


def make_split(frac, noise, seed):
    """Same as in run_sweep.py: keep the last `frac` of train, add noise to TRAIN only."""
    d, (b1, b2, b3) = ds["data"], ds["borders"]
    tr = d[:b1]
    if frac < 1.0:
        tr = tr[-int(len(tr) * frac):]
    if noise > 0:
        tr = tr + noise * np.random.default_rng(seed).normal(size=tr.shape)
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)
    return dict(train=t(tr), val=t(d[b1 - L:b2]), test=t(d[b2 - L:b3]))


def as_module(W):
    """Wrap closed-form weights in the torch Linear model, so they can join an average."""
    m = train.Linear(*W.shape)
    m.W.data = torch.tensor(W, dtype=torch.float32)
    return m


rows = []
for label, H, noise, frac in SETTINGS:
    for seed in SEEDS:
        t0 = time.time()
        s = make_split(frac, noise, seed)
        if seed == SEEDS[0] or noise > 0:          # closed form: only the noise is random
            W_ols = models.fit_ols(s["train"], L, H)
            W_ridge, alpha = book.fit_ridge(s, L, H)
        ols, ridge = as_module(W_ols), as_module(W_ridge)
        lin_es, steps_lin = book.fit_es(lambda: train.Linear(L, H), s, L, H, seed)
        rp, _ = train.fit(s["train"], s["val"], L, H, lam=LAM, seed=seed)
        cnn, steps_cnn = book.fit_es(lambda: book.CNN1D(L, H), s, L, H, seed, lr=1e-3, max_steps=3000)
        fitted = {
            "OLS": ols, f"Ridge": ridge, "Linear + early stop": lin_es, "Root Purge": rp, "1D CNN": cnn,
            "Avg(Linear+ES, CNN)": book.Average(lin_es, cnn),
            "Avg(Ridge, CNN)": book.Average(ridge, cnn),
            "Avg(Root Purge, CNN)": book.Average(rp, cnn),
        }
        for mname, m in fitted.items():
            mse, mae = train.evaluate(m, s["test"], L, H)
            rows.append(dict(setting=label, H=H, model=mname, seed=seed, test_mse=mse, test_mae=mae,
                             alpha=alpha if mname == "Ridge" else None))
        print(time.strftime("%H:%M:%S"), f"{label:14s} seed={seed} ({time.time()-t0:.0f}s, alpha={alpha}, "
              f"ES stopped at {steps_lin}/{steps_cnn})",
              {k: round(r["test_mse"], 4) for k, r in zip(fitted, rows[-len(fitted):])}, flush=True)
        pd.DataFrame(rows).to_csv(f"results/{NAME}_B.csv", index=False)

# ---------------------------------------------------------------- table + figure
df = pd.DataFrame(rows)
ci = lambda x: 0.0 if np.std(x) == 0 else stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
agg = df.groupby(["setting", "model"], sort=False).test_mse.agg(mean="mean", ci=ci).reset_index()
agg.to_csv(f"results/{NAME}_B_table.csv", index=False)
table = agg.assign(v=[f"{m:.3f} ± {c:.3f}" for m, c in zip(agg["mean"], agg.ci)]).pivot(
    index="model", columns="setting", values="v")[[s[0] for s in SETTINGS]]
print("\n" + table.to_string())

order = list(dict.fromkeys(df.model))
fig, axes = plt.subplots(1, len(SETTINGS), figsize=(4 * len(SETTINGS), 4.2), sharey=False)
for ax, (label, *_ ) in zip(axes, SETTINGS):
    g = agg[agg.setting == label].set_index("model").loc[order]
    colors = ["#999999", "#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD", "#DD8452"]
    ax.bar(range(len(g)), g["mean"], yerr=g.ci, capsize=3, color=colors)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, rotation=70, ha="right", fontsize=8)
    lo = g["mean"].min(); ax.set_ylim(lo * 0.95, g["mean"].max() * 1.02)
    ax.set_title(label); ax.set_ylabel("test MSE")
fig.suptitle(f"{NAME}: book techniques vs Root Purge (mean ± 95% CI over 5 seeds)")
fig.tight_layout(); fig.savefig(f"figs/{NAME}_B.png", dpi=150)
print("figure saved: figs/" + NAME + "_B.png")
