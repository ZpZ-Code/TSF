# Task A3: official COSA code (COSA_ICLR2026 @ 527c0feb9e997dd85af485ee027616b446e4ae77), DLinear / ETTh1.
# Checkpoint: the TAFAS-trained DLinear checkpoints (TAFAS @ 139bf98), whose Frozen test MSE equals the
# paper's Baseline row (H96 0.4695, H720 0.7117; Round-01 T0). COSA-F = fixed batch 48 (PAAS False),
# COSA-P = PAAS batch (PAAS True), following the paper's naming.
# The Round-01 official command used TTA.COSA.PAAS True  ->  it was COSA-P.
W=/data/datasets/zpz/warehouse/TSF/workspace; cd $W/external/COSA_ICLR2026
for P in 96 720; do mkdir -p checkpoints/DLinear_tafasckpt/ETTh1_$P && cp $W/external/TAFAS/checkpoints/DLinear/ETTh1_$P/checkpoint_best.pth checkpoints/DLinear_tafasckpt/ETTh1_$P/; done
for LR in 0.001 0.005; do            # 0.001 = official scripts/cosa.sh; 0.005 = paper text (eta_max)
 for P in 96 720; do for V in P F; do if [ $V = P ]; then PA=True; else PA=False; fi
  R=./results/COSA_r2_COSA-${V}_lr$LR/; mkdir -p $R
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$W/shims $W/venv/bin/python main.py DATA.BASE_DIR $W/data_tafas/ DATA.NAME ETTh1 \
   DATA.PRED_LEN $P MODEL.NAME DLinear MODEL.pred_len $P TRAIN.ENABLE False \
   TRAIN.CHECKPOINT_DIR ./checkpoints/DLinear_tafasckpt/ETTh1_$P/ TEST.ENABLE False TTA.ENABLE True \
   TTA.SOLVER.BASE_LR $LR TTA.SOLVER.WEIGHT_DECAY 0.0001 TTA.COSA.BATCH_SIZE 48 TTA.COSA.STEPS 3 \
   TTA.COSA.BUFFER_CONTEXT_SIZE 10 TTA.COSA.ADAPTER_TYPE Linear TTA.COSA.FAST_ADAPTATION True \
   TTA.COSA.PER_BATCH_LR_RESET True TTA.COSA.ADAPTIVE_LR True TTA.COSA.PAAS $PA TTA.COSA.PERIOD_N 1 \
   TTA.COSA.POGT True TTA.COSA.PARTIAL_ADAPT True TTA.COSA.ADJUST_PRED True RESULT_DIR $R
 done; done; done
# logs: logs/cosa_official_acceptance/cosa{F,P}_tafasckpt[_lr0.005]_etth1_{96,720}.log
