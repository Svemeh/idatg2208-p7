#!/bin/sh
# One command reproduces every number and figure in the report:
#     sh run_all.sh
# Every step writes its full terminal output to logs/<step>.log, so there is a trail.
# Needs: data/ETTh1.csv and data/ETTh2.csv, and the .venv set up as in README.md.
# Run time on a MacBook Air M3 (CPU only): about 5-6 hours in sequence.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p logs results figs

run() {                         # run <log name> <script> <args...>
    name=$1; shift
    echo "$(date '+%Y-%m-%d %H:%M:%S')  start  $name" | tee -a logs/run_all.log
    $PY "$@" 2>&1 | tee "logs/$name.log"
    echo "$(date '+%Y-%m-%d %H:%M:%S')  done   $name" | tee -a logs/run_all.log
}

for D in ETTh1 ETTh2; do
    run "E_$D"      run_e.py     $D     # E (ETTh1) and the same comparison on dataset 2 (D)
    run "sweep_$D"  run_sweep.py $D     # D: robustness sweep
    run "C_$D"      run_c.py     $D     # C: intervals + diagnosis
    run "B_$D"      run_b.py     $D     # B: ridge, early stopping, 1D CNN, averages
    run "A_$D"      run_a.py     $D     # A: ablations + paired significance tests
done
run "C_synthetic" run_c.py synthetic   # C: controlled experiment
run "tables"    make_tables.py          # LaTeX tables for the report, from results/*.csv
echo "all done: results/, figs/ and tables/ are up to date" | tee -a logs/run_all.log
