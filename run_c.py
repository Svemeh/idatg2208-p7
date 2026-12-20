"""C task: uncertainty (prediction intervals) and diagnosis of the likely failure.

  python run_c.py ETTh1        intervals + diagnosis on a real dataset (also ETTh2)
  python run_c.py synthetic    the controlled experiment

Writes results/<name>_C_*.csv and figs/<name>_C*.png
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import models, train
from roots import spectrum
from data import load_dataset, split, n_windows

NAME = sys.argv[1] if len(sys.argv) > 1 else "ETTh1"
L, LAM = 720, 0.5
SEEDS = (2021, 2022, 2023, 2024, 2025)
NOMINAL = 0.90                     # we build 90% prediction intervals
K_RECENT = 720                     # adaptive intervals look at the last 720 windows (30 days)
os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
ci = lambda x: 0.0 if len(x) < 2 else stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def predict(m, series, H):
    """Centred predictions and targets, both shaped (windows, channels, H)."""
    if isinstance(m, np.ndarray):                             # closed-form W
        X, Y = models.make_xy(series, L, H)
        N, C = n_windows(series, L, H), series.shape[1]
        return (X @ m).reshape(N, C, H), Y.reshape(N, C, H)
    with torch.no_grad():                                     # trained torch model
        x, y = train.centred_windows(series, torch.arange(n_windows(series, L, H)), L, H)
        return m(x).numpy(), y.numpy()


def fit_all(s, H, seed=SEEDS[0]):
    """OLS, RRR (rank chosen on validation) and Root Purge."""
    Xtr, _ = models.make_xy(s["train"], L, H)
    W = models.fit_ols(s["train"], L, H)
    V = models.rrr_shapes(W, Xtr)
    ranks = [2, 4, 6, 8, 10] + list(range(12, H + 1, 6))
    r = ranks[int(np.argmin([models.evaluate(models.rrr(W, V, k), s["val"], L, H)[0] for k in ranks]))]
    rp, _ = train.fit(s["train"], s["val"], L, H, lam=LAM, seed=seed)
    return {"OLS": W, "RRR": models.rrr(W, V, r), "Root Purge": rp}


# =====================================================================  real data
def real(name):
    ds = load_dataset(name)
    s = split(ds, L)
    cov_rows, step_rows, shift_rows = [], [], []
    lo_q, hi_q = (1 - NOMINAL) / 2, 1 - (1 - NOMINAL) / 2
    for H in (96, 336):
        fitted = fit_all(s, H)
        for mname, m in fitted.items():
            pv, yv = predict(m, s["val"], H)
            pt, yt = predict(m, s["test"], H)
            # --- interval: the 5% and 95% quantiles of VALIDATION errors,
            #     separately for every channel and every forecast step
            lo, hi = np.quantile(yv - pv, [lo_q, hi_q], axis=0)      # each (C, H)
            err = yt - pt
            inside = (err >= lo) & (err <= hi)                       # (N, C, H) True/False
            # --- adaptive interval: the same shape, scaled by how large the errors have been
            #     RECENTLY: the last K windows whose true values are already known when the
            #     forecast is made (a window's errors are only known H steps after it starts),
            #     divided by the error size on validation. Done per channel.
            base = np.abs(yv - pv).mean((0, 2))                                  # (C,)
            hist = np.concatenate([np.abs(yv - pv).mean(2), np.abs(err).mean(2)])  # time order
            cs = np.vstack([np.zeros((1, hist.shape[1])), np.cumsum(hist, 0)])
            scale = np.empty((len(err), hist.shape[1]))
            for t in range(len(err)):
                end = len(yv) + t - H + 1
                start = max(0, end - K_RECENT)
                scale[t] = (cs[end] - cs[start]) / (end - start) / base
            lo_a, hi_a = lo[None] * scale[:, :, None], hi[None] * scale[:, :, None]
            inside_a = (err >= lo_a) & (err <= hi_a)
            shift = np.abs(yt.mean(-1)); q4 = shift > np.quantile(shift, 0.75)
            for kind, ins, wid in (("static", inside, (hi - lo).mean()), ("adaptive", inside_a, (hi_a - lo_a).mean())):
                cov_rows.append(dict(H=H, model=mname, interval=kind, coverage=ins.mean(),
                                     coverage_most_shifted_quarter=ins.mean(-1)[q4].mean(), width=wid,
                                     val_mse=((yv - pv) ** 2).mean(), test_mse=(err ** 2).mean()))
            log(name, H, mname, f"coverage static {inside.mean():.3f}, adaptive {inside_a.mean():.3f} (nominal {NOMINAL})")
            # --- diagnosis 1: error and coverage per forecast step
            for h in range(H):
                step_rows.append(dict(H=H, model=mname, step=h + 1, mse=(err[:, :, h] ** 2).mean(),
                                      coverage=inside[:, :, h].mean()))
            # --- diagnosis 2: error by how non-stationary the window is.
            #     shift = |mean of the future - mean of the lookback| (y is centred, so just |mean(y)|)
            shift = np.abs(yt.mean(-1))                              # (N, C)
            q = np.quantile(shift, [0.25, 0.5, 0.75])
            bucket = np.digitize(shift, q)                           # 0..3
            for b in range(4):
                sel = bucket == b
                shift_rows.append(dict(H=H, model=mname, quartile=b + 1, mean_shift=shift[sel].mean(),
                                       mse=(err ** 2).mean(-1)[sel].mean(), coverage=inside.mean(-1)[sel].mean()))
    cov, step, sh = pd.DataFrame(cov_rows), pd.DataFrame(step_rows), pd.DataFrame(shift_rows)
    cov.to_csv(f"results/{name}_C_intervals.csv", index=False)
    step.to_csv(f"results/{name}_C_per_step.csv", index=False)
    sh.to_csv(f"results/{name}_C_by_shift.csv", index=False)

    for H in (96, 336):
        fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
        st = step[step.H == H]
        for mname, g in st.groupby("model"):
            ax[0].plot(g.step, g.coverage, label=mname)
        ax[0].axhline(NOMINAL, color="k", ls=":", label="nominal 90%")
        ax[0].set_xlabel("forecast step (hours ahead)"); ax[0].set_ylabel("test coverage of 90% interval")
        ax[0].legend(fontsize=8)
        ols = st[st.model == "OLS"].set_index("step").mse
        for mname in ("RRR", "Root Purge"):
            g = st[st.model == mname].set_index("step").mse
            ax[1].plot(g.index, 100 * (ols - g) / ols, label=mname)
        ax[1].axhline(0, color="k", lw=0.6)
        ax[1].set_xlabel("forecast step (hours ahead)"); ax[1].set_ylabel("MSE improvement over OLS (%)")
        ax[1].legend(fontsize=8)
        p = sh[sh.H == H].pivot(index="quartile", columns="model", values="mse")
        p.plot.bar(ax=ax[2], rot=0)
        ax[2].set_xlabel("non-stationarity quartile (1 = stable, 4 = big level shift)")
        ax[2].set_ylabel("test MSE")
        fig.suptitle(f"{name}: 90% prediction intervals and where the models fail, H={H}")
        fig.tight_layout(); fig.savefig(f"figs/{name}_C_H{H}.png", dpi=150); plt.close(fig)

    print("\n", cov.round(3).to_string(index=False))
    print("\n", sh.pivot_table(index=["H", "quartile"], columns="model", values=["mse", "coverage"]).round(3).to_string())


# =====================================================================  controlled experiment
def synthetic():
    """A series where we KNOW the true pattern, so we can switch non-stationarity on and off.

    7 channels = daily cycle (24 h) + weekly cycle (168 h) + noise.
    Train and validation always come from this process.
    Test condition 'same':    the test period follows the same process (stationary).
    Test condition 'shifted': in the test period the daily cycle becomes 20 h and the level
                              drifts slowly, so the roots learned in training no longer fit.
    We repeat this for three noise levels, and with all training data and with only the last
    25% of it (Root Purge's gain over OLS mainly appears when data is scarce, so the 25% case
    shows whether an existing gain survives the change)."""
    H, borders, T, C = 96, (8640, 11520, 14400), 14400, 7
    t = np.arange(T)[:, None]
    rows, spectrum_models = [], {}
    for sigma in (0.5, 1.0, 2.0):
        rng = np.random.default_rng(0)
        ph = rng.uniform(0, 2 * np.pi, size=(2, C))
        e = np.zeros((T, C)); z = rng.normal(size=(T, C))
        for i in range(1, T):                                   # AR(1) noise: realistic, a bit "sticky"
            e[i] = 0.5 * e[i - 1] + sigma * z[i]
        same = np.sin(2 * np.pi * t / 24 + ph[0]) + 0.5 * np.sin(2 * np.pi * t / 168 + ph[1]) + e
        shifted = same.copy()
        tt = t[borders[1]:] - borders[1]
        shifted[borders[1]:] = (np.sin(2 * np.pi * tt / 20 + ph[0]) + 0.5 * np.sin(2 * np.pi * tt / 168 + ph[1])
                                + 0.002 * tt + e[borders[1]:])
        mu, sd = same[:borders[0]].mean(0), same[:borders[0]].std(0)
        test_sets = {}
        for cond, series in (("same", same), ("shifted", shifted)):
            s = split(dict(data=(series - mu) / sd, borders=borders), L)
            test_sets[cond] = s["test"]
        for frac in (1.0, 0.25):
            # train/val are identical in both conditions; optionally keep only the last part of train
            s_train = dict(s, train=s["train"][-int(len(s["train"]) * frac):])
            for seed in SEEDS:
                fitted = fit_all(s_train, H, seed)
                for cond, test in test_sets.items():
                    for mname, m in fitted.items():
                        p, y = predict(m, test, H)
                        rows.append(dict(sigma=sigma, frac=frac, condition=cond, model=mname, seed=seed,
                                         mse=((p - y) ** 2).mean()))
                log(f"sigma={sigma} frac={frac} seed={seed}",
                    {r["condition"] + " " + r["model"]: round(r["mse"], 3) for r in rows[-6:]})
                pd.DataFrame(rows).to_csv("results/synthetic_C.csv", index=False)
                if sigma == 1.0 and seed == SEEDS[0]:
                    spectrum_models[frac] = fitted        # kept for the spectrum figure below
    df = pd.DataFrame(rows)
    agg = df.groupby(["frac", "sigma", "condition", "model"]).mse.agg(mean="mean", ci=ci).reset_index()
    # gain of each method relative to OLS, in % (positive = better than OLS)
    ols = agg[agg.model == "OLS"].set_index(["frac", "sigma", "condition"])["mean"]
    agg["gain_vs_OLS_%"] = [100 * (ols[(r.frac, r.sigma, r.condition)] - r["mean"]) / ols[(r.frac, r.sigma, r.condition)]
                            for _, r in agg.iterrows()]
    agg.to_csv("results/synthetic_C_table.csv", index=False)
    print("\n", agg.round(4).to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharey="row")
    for i, frac in enumerate((1.0, 0.25)):
        for ax, cond in zip(axes[i], ("same", "shifted")):
            g = agg[(agg.frac == frac) & (agg.condition == cond) & (agg.model != "OLS")]
            for mname, gm in g.groupby("model"):
                ax.errorbar(gm.sigma, gm["gain_vs_OLS_%"], yerr=100 * gm.ci / ols.loc[frac].loc[(slice(None), cond)].values,
                            marker="o", capsize=3, label=mname)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel("noise level σ"); ax.set_title(f"{int(frac*100)}% of training data, test period: {cond}")
        axes[i, 0].set_ylabel("MSE improvement over OLS (%)")
    axes[0, 0].legend()
    fig.suptitle("Controlled experiment: does the gain survive when the pattern changes?")
    fig.tight_layout(); fig.savefig("figs/synthetic_C.png", dpi=150)

    # spectrum of the learned models (sigma = 1, seed 2021): here the TRUE cycles are known
    periods = np.exp(np.linspace(np.log(3), np.log(400), 3000))
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for ax, (frac, fitted) in zip(axes, spectrum_models.items()):
        for mname, m in fitted.items():
            Wm = m if isinstance(m, np.ndarray) else m.W.detach().numpy()
            ax.plot(periods, spectrum(Wm, periods), lw=1, label=mname)
        for p in (24, 168):
            ax.axvline(p, color="k", ls=":", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.legend(fontsize=8)
        ax.set_xlabel("period (hours), log scale; dotted = the true cycles 24 h and 168 h")
        ax.set_title(f"{int(frac*100)}% of training data")
    axes[0].set_ylabel("model spectrum")
    fig.suptitle("Synthetic data (σ = 1): cycles each model has learned; other peaks are spurious roots")
    fig.tight_layout(); fig.savefig("figs/synthetic_spectrum.png", dpi=150)


if NAME == "synthetic":
    synthetic()
else:
    real(NAME)
