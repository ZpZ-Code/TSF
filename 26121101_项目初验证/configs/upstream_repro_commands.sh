#!/bin/bash
# Original-protocol reproductions of the upstream code (run from each upstream repo root).
# W = local workspace; data_tafas/ETTh1/ETTh1.csv -> the downloaded ETTh1.csv; shims/ holds an
# import-only stub for reformer_pytorch (DLinear never uses it; any use raises).
W=/data/datasets/zpz/warehouse/TSF/workspace
export PYTHONPATH=$W/shims CUDA_VISIBLE_DEVICES=0
# TAFAS @139bf98 (scripts/DLinear/ETTh1_*/run.sh with TRAIN.ENABLE True, TEST.ENABLE True)
for P in 96 720; do
  mkdir -p results/DLinear_ETTh1_$P checkpoints/DLinear/ETTh1_$P
  $W/venv/bin/python main.py DATA.BASE_DIR $W/data_tafas/ DATA.NAME ETTh1 DATA.PRED_LEN $P MODEL.NAME DLinear MODEL.pred_len $P \
    TRAIN.ENABLE True TRAIN.CHECKPOINT_DIR ./checkpoints/DLinear/ETTh1_$P/ RESULT_DIR ./results/DLinear_ETTh1_$P/ \
    TEST.ENABLE True TTA.ENABLE True TTA.SOLVER.BASE_LR 0.001 TTA.SOLVER.WEIGHT_DECAY 0.0 TTA.TAFAS.GATING_INIT 0.01
done
# COSA @527c0fe (scripts/train.sh + scripts/cosa.sh settings); Frozen via TEST.ENABLE with TTA.ENABLE False
for P in 96 720; do
  mkdir -p results/COSA/DLinear_ETTh1_$P checkpoints/DLinear/ETTh1_$P results/FROZEN/DLinear_ETTh1_$P
  $W/venv/bin/python main.py DATA.BASE_DIR $W/data_tafas/ DATA.NAME ETTh1 DATA.PRED_LEN $P MODEL.NAME DLinear MODEL.pred_len $P \
    TRAIN.ENABLE True TRAIN.CHECKPOINT_DIR ./checkpoints/DLinear/ETTh1_$P/ TEST.ENABLE True TTA.ENABLE True \
    TTA.SOLVER.BASE_LR 0.001 TTA.SOLVER.WEIGHT_DECAY 0.0001 TTA.COSA.BATCH_SIZE 48 TTA.COSA.STEPS 3 \
    TTA.COSA.BUFFER_CONTEXT_SIZE 10 TTA.COSA.ADAPTER_TYPE Linear TTA.COSA.FAST_ADAPTATION True \
    TTA.COSA.PER_BATCH_LR_RESET True TTA.COSA.ADAPTIVE_LR True TTA.COSA.PAAS True TTA.COSA.PERIOD_N 1 \
    TTA.COSA.POGT True TTA.COSA.PARTIAL_ADAPT True TTA.COSA.ADJUST_PRED True RESULT_DIR ./results/COSA/DLinear_ETTh1_$P/
  $W/venv/bin/python main.py DATA.BASE_DIR $W/data_tafas/ DATA.NAME ETTh1 DATA.PRED_LEN $P MODEL.NAME DLinear MODEL.pred_len $P \
    TRAIN.ENABLE False TRAIN.CHECKPOINT_DIR ./checkpoints/DLinear/ETTh1_$P/ TEST.ENABLE True TTA.ENABLE False \
    RESULT_DIR ./results/FROZEN/DLinear_ETTh1_$P/
done
