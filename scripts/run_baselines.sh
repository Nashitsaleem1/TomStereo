#!/usr/bin/env bash
# Rerun stages B-E and the baseline figures in order (after a calibration change). Log: results/baselines/run.log
set -e
cd "$(dirname "$0")"
for s in "stage_b_detect.py" "stage_c_size.py" "stage_c_tracks.py" "stage_d_board.py" "stage_e_mono.py" "stage_e_mono.py summary" "make_baseline_figs.py"; do
  echo "=== $s $(date)"
  python $s
done
echo "=== all done $(date)"
