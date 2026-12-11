#!/bin/bash
# Task E (round 3): COSA official-code reproduction audit, ETTh1 / DLinear / H=96 only.
# All runs below were declared BEFORE any r3 result was seen (no test-set tuning).
#
# Code trees
#   HEAD  = workspace/external/COSA_ICLR2026 @ 527c0fe (2026-08-13, "Add POGT adaptation and MLP adapter"),
#           unchanged checkout; upstream origin/master has no newer commit (git fetch on 2026-12-11).
#   FIRST = workspace/external/COSA_ICLR2026_first_43a8c8d = `git archive 43a8c8d` (2026-03-04, "first commit"),
#           the first public release, closest in time to the camera-ready PDF (2026-02-22).
# Checkpoint: TAFAS @139bf98 DLinear ETTh1_96 checkpoint_best.pth (sha256 a02af11b...), whose Frozen
#   MSE equals the paper's Table 2 Baseline (0.4695) exactly.
# Wrapper: configs/cosa_r3_wrapper.py only adds one JSON line (MAE, #batches, seed, lr); no algorithm change.
#
# Run groups
#   R0   HEAD, exact round-2 command (PARTIAL_ADAPT/ADJUST_PRED True, BASE_LR 0.001), seed 0   -> determinism check
#   R0z  HEAD, Frozen (TTA off, TEST on)                                                       -> baseline MSE/MAE
#   R1   HEAD, paper-literal feedback: full ground truth only (POGT True, PARTIAL_ADAPT False, ADJUST_PRED False)
#        [paper p.10 Sec.5: "The current adaptation relies on full ground truth"; partial targets = future work],
#        BASE_LR 0.001 (official scripts/cosa.sh:50)
#   R2   as R1 but BASE_LR 0.005 = eta_max (paper p.6 "reinitialized to eta_max"; config.py:124 MAX_LR 0.005;
#        paper Table 17 text "base learning rate of 0.005")
#   R3   FIRST, its own scripts/cosa.sh settings (TTA.SIMPLE.* keys renamed to TTA.COSA.*, see R3x), BASE_LR 0.001
#   R4   as R3 but BASE_LR 0.005
#   R3x  FIRST, scripts/cosa.sh keys taken literally (TTA.SIMPLE.*) -> expected to crash (documents the script bug)
#   Each of R1-R4: COSA-F (PAAS False, B=48) and COSA-P (PAAS True), seeds 0-9 (paper footnote 2, p.7:
#   "averaged over 10 runs with different random seeds"; the seed values are not given, 0-9 used).
set -u
W=/data/datasets/zpz/warehouse/TSF/workspace
HEAD=$W/external/COSA_ICLR2026
FIRST=$W/external/COSA_ICLR2026_first_43a8c8d
OUT=/data/datasets/zpz/warehouse/TSF/审阅/26121103_数据质量与核心假设复核
WRAP=$OUT/configs/cosa_r3_wrapper.py
LOG=$OUT/logs/cosa_official_r3; mkdir -p $LOG
PY=$W/venv/bin/python
export PYTHONPATH=$W/shims
export CUDA_VISIBLE_DEVICES=${GPU:-1}
P=96
COMMON="DATA.BASE_DIR $W/data_tafas/ DATA.NAME ETTh1 DATA.PRED_LEN $P MODEL.NAME DLinear MODEL.pred_len $P \
 TRAIN.ENABLE False TRAIN.CHECKPOINT_DIR ./checkpoints/DLinear_tafasckpt/ETTh1_$P/ TEST.ENABLE False TTA.ENABLE True \
 TTA.SOLVER.WEIGHT_DECAY 0.0001 TTA.COSA.BATCH_SIZE 48 TTA.COSA.STEPS 3 TTA.COSA.BUFFER_CONTEXT_SIZE 10 \
 TTA.COSA.FAST_ADAPTATION True TTA.COSA.PER_BATCH_LR_RESET True TTA.COSA.ADAPTIVE_LR True TTA.COSA.PERIOD_N 1"

run () {  # $1 tag, $2 repo, rest = opts
  local tag=$1 repo=$2; shift 2
  echo "### $(date '+%F %T') tag=$tag repo=$repo GPU=$CUDA_VISIBLE_DEVICES" > $LOG/$tag.log
  echo "### opts: $*" >> $LOG/$tag.log
  $PY $WRAP $repo "$@" >> $LOG/$tag.log 2>&1
  echo "### exit=$? $(date '+%F %T')" >> $LOG/$tag.log
}
pa () { if [ $1 = P ]; then echo True; else echo False; fi; }

# R0z Frozen
run R0z_frozen_H96 $HEAD DATA.BASE_DIR $W/data_tafas/ DATA.NAME ETTh1 DATA.PRED_LEN $P MODEL.NAME DLinear MODEL.pred_len $P \
  TRAIN.ENABLE False TRAIN.CHECKPOINT_DIR ./checkpoints/DLinear_tafasckpt/ETTh1_$P/ TEST.ENABLE True TTA.ENABLE False \
  RESULT_DIR ./results/COSA_r3_R0z_frozen/
# R0 round-2 command, seed 0
for V in F P; do
  run R0_${V}_lr0.001_s0 $HEAD $COMMON TTA.SOLVER.BASE_LR 0.001 TTA.COSA.ADAPTER_TYPE Linear TTA.COSA.PAAS $(pa $V) \
    TTA.COSA.POGT True TTA.COSA.PARTIAL_ADAPT True TTA.COSA.ADJUST_PRED True SEED 0 RESULT_DIR ./results/COSA_r3_R0_${V}_s0/
done
# R3x literal first-commit script keys (expected failure)
run R3x_literal_SIMPLE_keys_F $FIRST DATA.BASE_DIR $W/data_tafas/ DATA.NAME ETTh1 DATA.PRED_LEN $P MODEL.NAME DLinear \
  MODEL.pred_len $P TRAIN.ENABLE False TRAIN.CHECKPOINT_DIR ./checkpoints/DLinear_tafasckpt/ETTh1_$P/ TEST.ENABLE False \
  TTA.ENABLE True TTA.SOLVER.BASE_LR 0.001 TTA.SOLVER.WEIGHT_DECAY 0.0001 TTA.SIMPLE.BATCH_SIZE 48 TTA.SIMPLE.STEPS 3 \
  TTA.SIMPLE.BUFFER_CONTEXT_SIZE 10 TTA.SIMPLE.FAST_ADAPTATION True TTA.SIMPLE.PER_BATCH_LR_RESET True \
  TTA.SIMPLE.ADAPTIVE_LR True TTA.SIMPLE.PAAS False TTA.SIMPLE.PERIOD_N 1 RESULT_DIR ./results/SIMPLE_r3_R3x/
# R1-R4, seeds 0-9
for S in 0 1 2 3 4 5 6 7 8 9; do
 for V in F P; do
  for LR in 0.001 0.005; do
   G=R1; [ $LR = 0.005 ] && G=R2
   run ${G}_${V}_lr${LR}_s$S $HEAD $COMMON TTA.SOLVER.BASE_LR $LR TTA.COSA.ADAPTER_TYPE Linear TTA.COSA.PAAS $(pa $V) \
     TTA.COSA.POGT True TTA.COSA.PARTIAL_ADAPT False TTA.COSA.ADJUST_PRED False SEED $S \
     RESULT_DIR ./results/COSA_r3_${G}_${V}_lr${LR}_s$S/
   G=R3; [ $LR = 0.005 ] && G=R4
   run ${G}_${V}_lr${LR}_s$S $FIRST $COMMON TTA.SOLVER.BASE_LR $LR TTA.COSA.PAAS $(pa $V) SEED $S \
     RESULT_DIR ./results/SIMPLE_r3_${G}_${V}_lr${LR}_s$S/
  done
 done
done
