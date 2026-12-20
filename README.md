# IDATG2208 portfolio project – Paper 7

## Run

```sh
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p data
curl -L -o data/ETTh1.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
curl -L -o data/ETTh2.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv
sh run_all.sh
```

Run a single step with, for example, `.venv/bin/python run_e.py ETTh1`.

Takes about 5–6 hours on CPU. Output goes to `results/`, `figs/`, `tables/` and `logs/`.
