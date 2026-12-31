#!/bin/bash
# Repeats all results of the paper from the tables in data/. No audio or GPU is needed.
#   conda activate dowhy-env
#   bash run_all.sh
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
unset SEP_FACTOR SEP_COLUMN
mkdir -p results/logs
PY="python -W ignore"

run() {   # run NAME COMMAND...: write the output to a log, show its end if it fails
  echo "$1 ..."
  "${@:2}" > "results/logs/$1.txt" 2>&1 || { tail -n 20 "results/logs/$1.txt"; exit 1; }
}

# DISPLACE-M
for s in pyannote diarizen; do
  run displace_m_$s $PY causal/displace_m_${s}_causal.py
  grep -A 7 "^SUMMARY" results/logs/displace_m_$s.txt
  cp results/logs/displace_m_$s.txt results/
done

# DIHARD-III Dev
$PY analysis/der_table.py | tee results/der_table_dihard3_dev.txt
for s in pyannotevad diarizen; do
  run dihard3_$s $PY causal/dihard3_${s}_dev_causal.py dev
  run graph_tests_$s $PY causal/list_lmc_violations.py dev $s
  grep "^Violated" results/logs/graph_tests_$s.txt
  cp results/logs/graph_tests_$s.txt results/dihard3_${s}_dev_graph_tests.txt
  SEP_FACTOR=A_sim run dihard3_${s}_similarity $PY causal/dihard3_${s}_dev_causal.py dev
done
run forest_figure $PY causal/forest_combined.py dev
$PY analysis/show_results.py
