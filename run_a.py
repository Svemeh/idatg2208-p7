"""A task: ablations of Root Purge and paired significance tests.

Run:  python run_a.py ETTh1      (and ETTh2)
Needs the results from run_e.py and run_b.py (results/<ds>_E.csv, results/<ds>_B.csv).
Writes results/<ds>_A_ablation.csv, results/<ds>_A_tests.csv, results/<ds>_A_bootstrap.csv
and figs/<ds>_A_ablation.png
"""
import copy, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import models, train, book
from data import load_dataset, split, n_windows, get_windows

NAME = sys.argv[1] if len(sys.argv) > 1 else "ETTh1"
L, H, LAM = 720, 96, 0.5
SEEDS = (2021, 2022, 2023, 2024, 2025)
os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
ds = load_dataset(NAME)
s = split(ds, L)


# =====================================================================  1. ablations
# Each variant removes ONE ingredient of Root Purge, everything else as in the E task.
VARIANTS = {
    "full Root Purge":           dict(),
    "no L/H scaling of lambda":  dict(scale=False),
    "residual not detached":     dict(detach=False),
    "random noise, not residual": dict(noise_instead=True),
    "no instance normalisation": dict(centre=False),
}


def windows(series, starts, centre):
    x, y = get_windows(series, starts, L, H)
    if centre:                                   # instance normalisation
        m = x.mean(dim=-1, keepdim=True)
        x, y = x - m, y - m
    return x, y


def loss_fn(model, x, y, scale=True, detach=True, noise_instead=False, **_):
    pred = model(x)
    mse = F.mse_loss(pred, y)
    res = y - pred
    if detach:
        res = res.detach()
    if noise_instead:                            # same size as the residual, but pure noise
        res = torch.randn_like(res) * res.detach().std()
    offset = torch.randint(0, L - H + 1, res.shape[:2])[..., None]
    idx = torch.arange(L) - offset
    inside = (idx >= 0) & (idx < H)
    res_L = res.gather(-1, idx.clamp(0, H - 1)) * inside
    lam = LAM * (L / H if scale else 1.0)
    return mse + lam * (model(res_L) ** 2).mean()


@torch.no_grad()
def evaluate(model, series, centre):
    x, y = windows(series, torch.arange(n_windows(series, L, H)), centre)
    err = model(x) - y
    return (err ** 2).mean().item(), err.abs().mean().item()


def fit(seed, steps=5000, lr=5e-4, batch=128, every=50, centre=True, **kw):
    """Same training loop as train.fit, with the ablation switches."""
    torch.manual_seed(seed)
    model = train.Linear(L, H)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = n_windows(s["train"], L, H)
    best, state = np.inf, None
    for step in range(1, steps + 1):
        x, y = windows(s["train"], torch.randint(0, n, (batch,)), centre)
        loss = loss_fn(model, x, y, **kw)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % every == 0:
            v = evaluate(model, s["val"], centre)[0]
            if v < best:
                best, state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model


abl = []
for name, kw in VARIANTS.items():
    for seed in SEEDS:
        m = fit(seed, **kw)
        mse, mae = evaluate(m, s["test"], kw.get("centre", True))
        abl.append(dict(variant=name, seed=seed, test_mse=mse, test_mae=mae))
        log(NAME, f"{name:28s} seed={seed}  test MSE {mse:.4f}")
    pd.DataFrame(abl).to_csv(f"results/{NAME}_A_ablation.csv", index=False)
abl = pd.DataFrame(abl)


# =====================================================================  2. paired tests over seeds
def paired(a, b, label, group):
    """a, b: test MSE of two methods on the SAME seeds (and horizons/settings).
    Paired t-test: is the mean difference different from 0?
    Wilcoxon signed-rank: same question without assuming normal differences.
    Note: with only 5 pairs the smallest possible two-sided Wilcoxon p-value is 0.0625,
    so pooling over horizons/settings (10+ pairs) is needed for it to reach p < 0.05."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    t = stats.ttest_rel(a, b) if np.std(d) > 0 else None
    w = stats.wilcoxon(a, b) if len(d) >= 5 and np.any(d != 0) else None
    return dict(group=group, comparison=label, n_pairs=len(d), mean_diff=d.mean(),
                a_better_in=int((d < 0).sum()),
                t_p=t.pvalue if t else np.nan, wilcoxon_p=w.pvalue if w else np.nan)


tests = []
# E results: Root Purge (lambda chosen on validation, per seed) vs GD-linear, per horizon and pooled
E = pd.read_csv(f"results/{NAME}_E.csv")
rp = E[E.method == "RootPurge"]
rp = rp.loc[rp.groupby(["H", "seed"]).val_mse.idxmin()].set_index(["H", "seed"]).test_mse
gd = E[E.method == "GD-linear"].set_index(["H", "seed"]).test_mse
for Hh in sorted(E.H.unique()):
    tests.append(paired(rp.loc[Hh], gd.loc[Hh], "Root Purge vs GD-linear", f"E, H={Hh}"))
tests.append(paired(rp.sort_index(), gd.sort_index(), "Root Purge vs GD-linear", "E, both horizons"))

# B results: per setting and pooled over all settings
B = pd.read_csv(f"results/{NAME}_B.csv")
piv = B.pivot_table(index=["setting", "seed"], columns="model", values="test_mse")
pairs = [("Root Purge", "Ridge"), ("Root Purge", "OLS"), ("Ridge", "OLS"),
         ("Linear + early stop", "OLS"), ("1D CNN", "Root Purge"),
         ("Avg(Root Purge, CNN)", "Root Purge"), ("Avg(Ridge, CNN)", "Ridge"),
         ("Avg(Linear+ES, CNN)", "Linear + early stop")]
for a, b in pairs:
    for setting in piv.index.get_level_values(0).unique():
        g = piv.loc[setting]
        tests.append(paired(g[a], g[b], f"{a} vs {b}", f"B, {setting}"))
    tests.append(paired(piv[a], piv[b], f"{a} vs {b}", "B, all settings"))

# ablations vs full Root Purge
full = abl[abl.variant == "full Root Purge"].set_index("seed").test_mse
for name in VARIANTS:
    if name != "full Root Purge":
        tests.append(paired(abl[abl.variant == name].set_index("seed").test_mse, full,
                            f"{name} vs full", "A, ablation H=96"))

tests = pd.DataFrame(tests)
# Holm correction: many tests at once make some small p-values appear by chance
for col in ("t_p", "wilcoxon_p"):
    p = tests[col].values
    ok = ~np.isnan(p)
    order = np.argsort(p[ok]); m = ok.sum()
    adj = np.empty(m); running = 0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[ok][i]); adj[i] = min(running, 1.0)
    out = np.full(len(p), np.nan); out[ok] = adj
    tests[col + "_holm"] = out
tests.to_csv(f"results/{NAME}_A_tests.csv", index=False)


# =====================================================================  3. bootstrap over test windows
def window_errors(m, centre=True):
    """Test MSE of every single test window (averaged over channels and steps)."""
    if isinstance(m, np.ndarray):
        X, Y = models.make_xy(s["test"], L, H)
        N = n_windows(s["test"], L, H)
        return (((X @ m) - Y) ** 2).reshape(N, -1).mean(1)
    with torch.no_grad():
        x, y = windows(s["test"], torch.arange(n_windows(s["test"], L, H)), centre)
        return ((m(x) - y) ** 2).mean((1, 2)).numpy()


def block_bootstrap(e_a, e_b, block=168, n_boot=2000, seed=0):
    """Mean difference in MSE (a - b) with a 95% interval. Neighbouring windows overlap,
    so whole blocks of 168 windows (one week) are resampled instead of single windows."""
    rng = np.random.default_rng(seed)
    d = e_a - e_b
    nb = int(np.ceil(len(d) / block))
    starts = rng.integers(0, len(d) - block + 1, size=(n_boot, nb))
    boots = np.array([d[(st[:, None] + np.arange(block)).ravel()[:len(d)]].mean() for st in starts])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d.mean(), lo, hi, (boots >= 0).mean() if d.mean() < 0 else (boots <= 0).mean()


W_ols = models.fit_ols(s["train"], L, H)
W_ridge, _ = book.fit_ridge(s, L, H)
Xtr, _ = models.make_xy(s["train"], L, H)
V = models.rrr_shapes(W_ols, Xtr)
ranks = [2, 4, 6, 8, 10] + list(range(12, H + 1, 6))
r = ranks[int(np.argmin([models.evaluate(models.rrr(W_ols, V, k), s["val"], L, H)[0] for k in ranks]))]
rp_model = fit(SEEDS[0])
errs = {"OLS": window_errors(W_ols), "Ridge": window_errors(W_ridge),
        "RRR": window_errors(models.rrr(W_ols, V, r)), "Root Purge": window_errors(rp_model)}
boot = []
for a, b in [("Ridge", "OLS"), ("RRR", "OLS"), ("Root Purge", "OLS"), ("Root Purge", "Ridge")]:
    md, lo, hi, p = block_bootstrap(errs[a], errs[b])
    boot.append(dict(comparison=f"{a} vs {b}", H=H, mean_diff=md, ci_low=lo, ci_high=hi, p_one_sided=p))
boot = pd.DataFrame(boot)
boot.to_csv(f"results/{NAME}_A_bootstrap.csv", index=False)


# =====================================================================  output
ci = lambda x: stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
agg = abl.groupby("variant", sort=False).test_mse.agg(mean="mean", ci=ci)
print("\nABLATIONS (H=96, test MSE, mean ± 95% CI over 5 seeds)")
print(agg.round(4).to_string())
pd.set_option("display.width", 200)
print("\nPAIRED TESTS (negative mean_diff = first method better)")
print(tests.round(4).to_string(index=False))
print("\nBLOCK BOOTSTRAP OVER TEST WINDOWS (H=96, negative = first method better)")
print(boot.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8.5, 3.2))
ax.barh(range(len(agg)), agg["mean"], xerr=agg.ci, capsize=3, color="#4C72B0")
ax.set_yticks(range(len(agg))); ax.set_yticklabels(agg.index); ax.invert_yaxis()
lo = agg["mean"].min(); ax.set_xlim(lo * 0.97, agg["mean"].max() * 1.02)
ax.axvline(agg.loc["full Root Purge", "mean"], color="k", ls=":", lw=1)
ax.set_xlabel("test MSE"); ax.set_title(f"{NAME}: Root Purge ablations, H={H} (mean ± 95% CI, 5 seeds)")
fig.tight_layout(); fig.savefig(f"figs/{NAME}_A_ablation.png", dpi=150)
log("done")
