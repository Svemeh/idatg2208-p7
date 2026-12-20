# IDATG2208 portfolio project – Paper 7

Reproduction of *Characteristic Root Analysis and Regularization for Linear Time Series
Forecasting* (Wang et al., ICLR 2026, [arXiv:2509.23597](https://arxiv.org/abs/2509.23597);
official code: <https://github.com/Wangzzzzzzzz/RootPurge>), extended with the course book's
regularisation techniques (Géron, 2025, chapters 4 and 13).

Author: Sverre Mæhlum, NTNU, December 2026.

## Quick start

```sh
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p data
curl -L -o data/ETTh1.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
curl -L -o data/ETTh2.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv
sh run_all.sh            # every experiment, table and figure in the report
```

`run_all.sh` writes each step's terminal output to `logs/<step>.log` and start and end times to
`logs/run_all.log`. CPU only; about 5–6 hours in sequence on a MacBook Air M3 (8 cores,
16 GB). Single steps can be run on their own, e.g. `.venv/bin/python run_e.py ETTh1`.

## What each file does

| File | Grade task | Content |
|---|---|---|
| `data.py` | – | load a CSV, standardise with training statistics, split 12/4/4 months, cut windows |
| `models.py` | E | closed form: OLS (pseudo-inverse), Reduced-Rank Regression, DWRR |
| `train.py` | E | gradient-trained linear model and the Root Purge loss |
| `roots.py` | E | characteristic roots and the model spectrum of a learned weight matrix |
| `book.py` | B | ridge regression, early stopping, 1D CNN, forecast averaging |
| `run_e.py <ds>` | E, D | OLS vs RRR vs Root Purge, horizons 96 and 336, 5 seeds; root and spectrum plots |
| `run_sweep.py <ds>` | D | robustness: added noise, learning curve (10–100% data), lookback, λ |
| `run_c.py <ds>` / `run_c.py synthetic` | C | static and adaptive 90% prediction intervals, error by forecast step and by level shift; controlled experiment on synthetic data |
| `run_b.py <ds>` | B, A | ridge, linear + early stopping, 1D CNN and linear+CNN averages on noise / little data / long horizon |
| `run_a.py <ds>` | A | Root Purge ablations, paired significance tests (Holm-corrected), block bootstrap |
| `make_tables.py` | – | builds every LaTeX table in the report from `results/*.csv` |
| `01_explore.ipynb` | – | first look at the data and step-by-step development |

Outputs: `results/*.csv` (every seed), `figs/*.png`, `tables/*.tex`, `logs/*.log`.

## Setup choices

Same as the official code: lookback L = 720, data standardised with training statistics,
instance normalisation (each window's mean is subtracted), no bias, one weight matrix shared
by all channels. Rank, ridge α and Root Purge λ are chosen on the **validation** set; the test
set is used once. Seeds 2021–2025; reruns give identical numbers on the same machine.

Dataset 2 is ETTh2 rather than Weather (the brief lists Weather as an example): it is reported
in the paper and has the same format.

## Data

ETTh1 and ETTh2 from <https://github.com/zhouhaoyi/ETDataset> (Zhou et al., AAAI 2021).

## Software

Python 3.13.17, versions pinned in `requirements.txt`.
