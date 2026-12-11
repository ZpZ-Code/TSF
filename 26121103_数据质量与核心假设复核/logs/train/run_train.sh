#!/bin/bash
# Round-03 backbone training: WeatherClean (3 seeds) + 10 SynVAR series x 3 seeds, DLinear, 3 GPUs
cd "$(dirname "$0")/../../code"
PY=/data/datasets/zpz/warehouse/TSF/workspace/venv/bin/python
tasks=()
for s in 0 1 2; do tasks+=("WeatherClean $s"); done
for g in 301 302 303 304 305 306 307 308 309 310; do for s in 0 1 2; do tasks+=("SynVAR-drift-g$g $s"); done; done
i=0
for t in "${tasks[@]}"; do
  set -- $t
  gpu=$((i % 3))
  OMP_NUM_THREADS=4 $PY train_backbone.py DLinear $1 $2 $gpu > ../logs/train/$1_DLinear_seed$2.log 2>&1 &
  i=$((i+1))
  if (( i % 9 == 0 )); then wait; fi
done
wait
echo TRAIN_DONE
