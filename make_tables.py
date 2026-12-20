"""Builds every results table in the report straight from results/*.csv, so no number is
copied by hand. Run after the experiments:   python make_tables.py
Writes LaTeX files to tables/ ; the report includes them with \\input{Tables/<name>}.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

R = "results"
OUT = "tables"
os.makedirs(OUT, exist_ok=True)
SEEDS = 5
# the paper's reported test MSE on ETTh1 (Wang et al., 2026, Table 1)
PAPER = {"ETTh1": {"RRR": {96: 0.367, 336: 0.430}, "Root Purge": {96: 0.359, 336: 0.423}}}


def ci(x):
    x = np.asarray(x, float)
    return 0.0 if len(x) < 2 or np.std(x) == 0 else stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def num(m, c=0.0, lead=True, d=3):
    """0.375 or 0.375$\\pm$0.001 (or .375 without the leading zero, for wide tables)."""
    f = lambda v: (f"{v:.{d}f}" if lead else f"{v:.{d}f}".replace("0.", ".", 1))
    return f(m) if c < 0.5 * 10 ** -d else f"{f(m)}$\\pm${f(c)}"


def pval(p):
    return "--" if pd.isna(p) else ("$<$.001" if p < 0.001 else f"{p:.3f}".replace("0.", ".", 1) if p < 1 else "1.0")


def write(name, text):
    with open(f"{OUT}/{name}.tex", "w") as f:
        f.write(text)
    print("wrote", f"{OUT}/{name}.tex")


def exists(*files):
    return all(os.path.exists(f"{R}/{f}") for f in files)


# =====================================================================  E (and D: dataset 2)
def e_rows(ds):
    """Rows: OLS, RRR, GD-linear, Root Purge (paper grid), Root Purge (wide grid)."""
    E = pd.read_csv(f"{R}/{ds}_E.csv")
    rows, cells = [], {}
    for H in (96, 336):
        g = E[E.H == H]
        o = g[g.method == "OLS"].iloc[0]; r = g[g.method == "RRR"].iloc[0]
        cells[("OLS", H)] = (o.test_mse, 0, o.test_mae, 0)
        cells[("RRR", H)] = (r.test_mse, 0, r.test_mae, 0)
        cells[("rank", H)] = int(r.hp)
        gd = g[g.method == "GD-linear"]
        cells[("GD-linear ($\\lambda=0$)", H)] = (gd.test_mse.mean(), ci(gd.test_mse), gd.test_mae.mean(), ci(gd.test_mae))
        rp = g[g.method == "RootPurge"]
        for label, grid in (("Root Purge, paper grid", (0.125, 0.25, 0.5)),
                            ("Root Purge, wide grid", (0.125, 0.25, 0.5, 1.0, 2.0, 4.0))):
            gg = rp[rp.hp.isin(grid)]
            if gg.hp.max() <= 0.5 and "wide" in label:
                continue                                    # wide grid not run yet
            sel = gg.loc[gg.groupby("seed").val_mse.idxmin()]   # lambda chosen on validation
            cells[(label, H)] = (sel.test_mse.mean(), ci(sel.test_mse), sel.test_mae.mean(), ci(sel.test_mae))
            cells[("lam " + label, H)] = sorted(set(sel.hp))
    names = ["OLS", "RRR", "GD-linear ($\\lambda=0$)", "Root Purge, paper grid", "Root Purge, wide grid"]
    names = [n for n in names if (n, 96) in cells]
    return names, cells


def e_table(ds, label, caption):
    names, cells = e_rows(ds)
    paper = PAPER.get(ds)
    best = {H: min(cells[(n, H)][0] for n in names) for H in (96, 336)}
    head = "Model & MSE & MAE & MSE & MAE" + (" & 96 & 336" if paper else "")
    lines = []
    for n in names:
        row = [n + (f" (rank {cells[('rank', 96)]}/{cells[('rank', 336)]})" if n == "RRR" else "")]
        for H in (96, 336):
            m, c, a, ca = cells[(n, H)]
            s = num(m, c)
            row += [f"\\textbf{{{s}}}" if abs(m - best[H]) < 5e-4 else s, num(a, ca)]
        if paper:
            key = "Root Purge" if n.startswith("Root Purge, paper") else n
            row += [f"{paper[key][H]:.3f}" if key in paper else "--" for H in (96, 336)]
        lines.append(" & ".join(row) + " \\\\")
    lam = "; ".join(f"{n.split(', ')[1]}: $\\lambda$={','.join(f'{v:g}' for v in cells[('lam ' + n, 96)])} ($H$=96), "
                    f"{','.join(f'{v:g}' for v in cells[('lam ' + n, 336)])} ($H$=336)"
                    for n in names if n.startswith("Root Purge"))
    cols = "lcccc" + ("cc" if paper else "")
    top = ("& \\multicolumn{2}{c}{$H=96$} & \\multicolumn{2}{c}{$H=336$}" +
           (" & \\multicolumn{2}{c}{Paper (MSE)}" if paper else "") + " \\\\\n" +
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}" + ("\\cmidrule(lr){6-7}" if paper else ""))
    write(label, f"""\\begin{{table}}[t]
\\centering
\\small
\\caption{{{caption} Values chosen on validation: {lam}.}}
\\label{{tab:{label}}}
\\begin{{tabular}}{{{cols}}}
\\toprule
{top}
{head} \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


if exists("ETTh1_E.csv"):
    e_table("ETTh1", "etth1", "Test MSE and MAE on ETTh1 ($L=720$). Gradient-trained models: mean $\\pm$ 95\\% CI over 5 seeds; closed-form models are deterministic. Rank and $\\lambda$ chosen on validation, $\\lambda$ from the paper's grid $\\{0.125, 0.25, 0.5\\}$ or a wider grid that adds $\\{1, 2, 4\\}$. Paper numbers from \\citet{wang2026rootpurge}, Table~1.")
if exists("ETTh2_E.csv"):
    e_table("ETTh2", "etth2", "Test MSE and MAE on ETTh2 ($L=720$), as Table~\\ref{tab:etth1}.")


# =====================================================================  D: robustness sweep (H=96)
def sweep_table():
    blocks = []
    for ds in ("ETTh1", "ETTh2"):
        if not exists(f"{ds}_sweep.csv"):
            return
        S = pd.read_csv(f"{R}/{ds}_sweep.csv")
        base = S[(S.kind == "noise") & (S.value == 0)]
        S = pd.concat([S, base.assign(kind="train_frac", value=1.0)])
        agg = S[S.kind == "train_frac"].groupby(["value", "method"]).test_mse.agg(["mean", ci]).reset_index()
        methods = [m for m in ("OLS", "Ridge", "RRR", "GD-linear", "RootPurge") if m in set(agg.method)]
        fr = sorted(agg.value.unique())
        lines = []
        for m in methods:
            row = [m.replace("RootPurge", "Root Purge")]
            for f in fr:
                g = agg[(agg.value == f)]
                v = g[g.method == m].iloc[0]
                s = num(v["mean"], v["ci"], lead=False)
                row.append(f"\\textbf{{{s}}}" if abs(v["mean"] - g["mean"].min()) < 5e-4 else s)
            lines.append(" & ".join(row) + " \\\\")
        blocks.append((ds, fr, lines))
    ds1, fr, _ = blocks[0]
    head = " & ".join(f"{int(f*100)}\\%" for f in fr)
    body = ""
    for ds, fr, lines in blocks:
        body += f"\\midrule\n\\multicolumn{{{len(fr)+1}}}{{l}}{{\\textit{{{ds}}}}} \\\\\n" + "\n".join(lines) + "\n"
    write("learning_curve", f"""\\begin{{table}}[t]
\\centering
\\small
\\caption{{Learning curve: test MSE at $H=96$ when only the last part of the training period is used (mean $\\pm$ 95\\% CI over 5 seeds; Root Purge $\\lambda=0.5$; ridge $\\alpha$ chosen on validation). Best per column in bold.}}
\\label{{tab:learning_curve}}
\\begin{{tabular}}{{l{'c' * len(fr)}}}
\\toprule
Fraction of training data & {head} \\\\
{body}\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


sweep_table()


# =====================================================================  C: prediction intervals
def coverage_table():
    rows = []
    for ds in ("ETTh1", "ETTh2"):
        if not exists(f"{ds}_C_intervals.csv"):
            return
        C = pd.read_csv(f"{R}/{ds}_C_intervals.csv")
        if "interval" not in C:
            C["interval"] = "static"
        kinds = [k for k in ("static", "adaptive") if k in set(C.interval)]
        for i, m in enumerate(("OLS", "RRR", "Root Purge")):
            row = [f"\\multirow{{3}}{{*}}{{{ds}}}" if i == 0 else "", m]
            for H in (96, 336):
                g = C[(C.H == H) & (C.model == m)].set_index("interval")
                row += [f"{g.loc[k, 'coverage']:.3f}" for k in kinds] + [f"{g.loc[k, 'width']:.2f}" for k in kinds]
            rows.append(" & ".join(row) + " \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    k = len(kinds)
    sub = " & ".join(([f"Cov. {x}" for x in kinds] + [f"Width {x}" for x in kinds]) * 2)
    write("coverage", f"""\\begin{{table}}[t]
\\centering
\\scriptsize
\\setlength{{\\tabcolsep}}{{4pt}}
\\caption{{Empirical test coverage of nominal 90\\% prediction intervals and mean width (standardised units). Static: validation error quantiles. Adaptive: the same interval rescaled by the size of the most recent 720 known errors. Root Purge: seed 2021, $\\lambda=0.5$.}}
\\label{{tab:coverage}}
\\begin{{tabular}}{{ll{'c' * (4 * k)}}}
\\toprule
& & \\multicolumn{{{2*k}}}{{c}}{{$H=96$}} & \\multicolumn{{{2*k}}}{{c}}{{$H=336$}} \\\\
\\cmidrule(lr){{3-{2+2*k}}}\\cmidrule(lr){{{3+2*k}-{2+4*k}}}
Data & Model & {sub} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


coverage_table()


# =====================================================================  B: book techniques (+ averages for A)
B_MODELS = ["OLS", "Ridge", "Linear + early stop", "Root Purge", "1D CNN",
            "Avg(Linear+ES, CNN)", "Avg(Ridge, CNN)", "Avg(Root Purge, CNN)"]
B_SETTINGS = [("default H=96", "$H$=96"), ("default H=336", "$H$=336"), ("noise 0.5", "noise 0.5"),
              ("noise 1.0", "noise 1.0"), ("25% data", "25\\% data")]


def book_table():
    if not exists("ETTh1_B.csv", "ETTh2_B.csv"):
        return
    aggs = {}
    for ds in ("ETTh1", "ETTh2"):
        B = pd.read_csv(f"{R}/{ds}_B.csv")
        aggs[ds] = B.groupby(["setting", "model"]).test_mse.agg(["mean", ci])
    lines = []
    for m in B_MODELS:
        row = [m]
        for ds in ("ETTh1", "ETTh2"):
            for st, _ in B_SETTINGS:
                v = aggs[ds].loc[(st, m)]
                best = aggs[ds].loc[st]["mean"].min()
                s = num(v["mean"], v["ci"], lead=False)
                row.append(f"\\textbf{{{s}}}" if abs(v["mean"] - best) < 5e-4 else s)
        lines.append(" & ".join(row) + " \\\\")
        if m == "1D CNN":
            lines.append("\\midrule")
    head = " & ".join(h for _, h in B_SETTINGS)
    write("book_results", f"""\\begin{{table}}[t]
\\centering
\\scriptsize
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\caption{{Test MSE of book techniques, Root Purge ($\\lambda=0.5$) and forecast averages (Section~\\ref{{sec:ablation}}), mean $\\pm$ 95\\% CI over 5 seeds. Closed-form models without added noise are deterministic. Best per column in bold.}}
\\label{{tab:book_results}}
\\begin{{tabular}}{{lccccc|ccccc}}
\\toprule
& \\multicolumn{{5}}{{c|}}{{ETTh1}} & \\multicolumn{{5}}{{c}}{{ETTh2}} \\\\
Model & {head} & {head} \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


book_table()


# =====================================================================  A: ablations, tests, bootstrap
VARIANTS = [("full Root Purge", "Full Root Purge"), ("no L/H scaling of lambda", "No $L/H$ scaling of $\\lambda$"),
            ("residual not detached", "Residual not detached"),
            ("random noise, not residual", "Random noise instead of residual"),
            ("no instance normalisation", "No instance normalisation")]


def ablation_table():
    if not exists("ETTh1_A_ablation.csv", "ETTh2_A_ablation.csv", "ETTh1_A_tests.csv", "ETTh2_A_tests.csv"):
        return
    cells = {}
    for ds in ("ETTh1", "ETTh2"):
        A = pd.read_csv(f"{R}/{ds}_A_ablation.csv")
        T = pd.read_csv(f"{R}/{ds}_A_tests.csv").set_index("comparison")
        full = A[A.variant == "full Root Purge"].test_mse.mean()
        for v, _ in VARIANTS:
            x = A[A.variant == v].test_mse
            p = T.loc[f"{v} vs full", "t_p_holm"] if f"{v} vs full" in T.index else np.nan
            cells[(ds, v)] = (num(x.mean(), ci(x), lead=False, d=4),
                              "--" if v == "full Root Purge" else f"{x.mean() - full:+.4f}".replace("0.", "."),
                              "--" if v == "full Root Purge" else pval(p))
    lines = [" & ".join([lab] + [c for ds in ("ETTh1", "ETTh2") for c in cells[(ds, v)]]) + " \\\\" for v, lab in VARIANTS]
    write("ablation", f"""\\begin{{table}}[h]
\\centering
\\small
\\caption{{Root Purge ablations at $H=96$: test MSE (mean $\\pm$ 95\\% CI over 5 seeds), change from the full method, and Holm-corrected paired $t$-test $p$-value against the full method.}}
\\label{{tab:ablation}}
\\begin{{tabular}}{{lcccccc}}
\\toprule
& \\multicolumn{{3}}{{c}}{{ETTh1}} & \\multicolumn{{3}}{{c}}{{ETTh2}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}
Variant & MSE & $\\Delta$ & $p$ & MSE & $\\Delta$ & $p$ \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


TESTS = [("E, both horizons", "Root Purge vs GD-linear", "Root Purge vs GD-linear (E)"),
         ("B, all settings", "Root Purge vs OLS", "Root Purge vs OLS (B)"),
         ("B, all settings", "Root Purge vs Ridge", "Root Purge vs Ridge (B)"),
         ("B, all settings", "Linear + early stop vs OLS", "Linear + early stop vs OLS (B)"),
         ("B, all settings", "1D CNN vs Root Purge", "1D CNN vs Root Purge (B)"),
         ("B, all settings", "Avg(Root Purge, CNN) vs Root Purge", "Avg(Root Purge, CNN) vs Root Purge (B)"),
         ("B, all settings", "Avg(Linear+ES, CNN) vs Linear + early stop", "Avg(Linear+ES, CNN) vs Linear+ES (B)")]
BOOT = ["Root Purge vs OLS", "Root Purge vs Ridge", "Ridge vs OLS", "RRR vs OLS"]


def tests_table():
    if not exists("ETTh1_A_tests.csv", "ETTh2_A_tests.csv", "ETTh1_A_bootstrap.csv", "ETTh2_A_bootstrap.csv"):
        return
    T = {ds: pd.read_csv(f"{R}/{ds}_A_tests.csv") for ds in ("ETTh1", "ETTh2")}
    Bt = {ds: pd.read_csv(f"{R}/{ds}_A_bootstrap.csv").set_index("comparison") for ds in ("ETTh1", "ETTh2")}
    lines = []
    for grp, comp, lab in TESTS:
        row = [lab]
        for ds in ("ETTh1", "ETTh2"):
            r = T[ds][(T[ds].group == grp) & (T[ds].comparison == comp)].iloc[0]
            row += [f"{int(r.a_better_in)}/{int(r.n_pairs)}", pval(r.t_p_holm)]
        lines.append(" & ".join(row) + " \\\\")
    blines = []
    f = lambda v: f"{v:+.3f}".replace("0.", ".").replace("-", "$-$")
    for comp in BOOT:
        row = [comp]
        for ds in ("ETTh1", "ETTh2"):
            b = Bt[ds].loc[comp]
            row.append(f"\\multicolumn{{2}}{{c}}{{{f(b.mean_diff)} [{f(b.ci_low)}, {f(b.ci_high)}]}}")
        blines.append(" & ".join(row) + " \\\\")
    write("tests", f"""\\begin{{table}}[h]
\\centering
\\small
\\caption{{Paired comparisons. ``Wins'': pairs in which the first method has the lower test MSE; few wins with a small $p$ means the \\emph{{second}} method is significantly better. $p$: Holm-corrected paired $t$-test over seeds (E: 5 seeds $\\times$ 2 horizons; B: 5 seeds $\\times$ 5 settings). Bootstrap: mean MSE difference at $H=96$ with 95\\% block-bootstrap interval over test windows (negative = first method better).}}
\\label{{tab:tests}}
\\begin{{tabular}}{{lcccc}}
\\toprule
& \\multicolumn{{2}}{{c}}{{ETTh1}} & \\multicolumn{{2}}{{c}}{{ETTh2}} \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}
Comparison & wins & $p$ & wins & $p$ \\\\
\\midrule
{chr(10).join(lines)}
\\midrule
& \\multicolumn{{2}}{{c}}{{bootstrap $\\Delta$ [95\\% CI]}} & \\multicolumn{{2}}{{c}}{{bootstrap $\\Delta$ [95\\% CI]}} \\\\
{chr(10).join(blines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


ablation_table()
tests_table()
