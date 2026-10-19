#!/bin/bash
# 新 BTCV 專家（*ps）訓練完成後的全部推論，依重要性排序：
#   1. 測試集 12 例（5 折 ensemble）→ btcv_test_pred/<trainer>/summary.json
#   2. 訓練集：被加權病例（psi6w3ps、psi8w3ps）
#   3. 訓練集：全部病例（三個新專家 + allctrl + 舊專家，已推過的會略過）
# 用法（在 repo 資料夾）：
#   source env.sh
#   nohup bash analysis/run_ps_inference.sh > $PSI_ROOT/ps_inference.log 2>&1 &
# 中斷後重跑同一行即可，已完成的檔案會略過（--continue_prediction）
[ -n "$PSI_ROOT" ] || { echo "請先 source env.sh"; exit 1; }
cd "$(dirname "$0")/.."
B=$nnUNet_results/Dataset115_BTCV/nnUNetTrainer__nnUNetPlans__2d

echo "===== 1. 測試集 $(date '+%m/%d %H:%M') ====="
for t in psi1w3ps psi6w3ps psi8w3ps; do
  T=nnUNetTrainer_btcv_$t
  O=$PSI_ROOT/btcv_test_pred/$T
  echo "--- $T $(date '+%H:%M')"
  nnUNetv2_predict -i $nnUNet_raw/Dataset115_BTCV/imagesTs -o $O \
    -d 115 -c 2d -tr $T -f 0 1 2 3 4 --continue_prediction -npp 1 -nps 1
  nnUNetv2_evaluate_folder $nnUNet_raw/Dataset115_BTCV/labelsTs $O -djfile $B/dataset.json -pfile $B/plans.json --chill
done

echo "===== 2. 訓練集：被加權病例 $(date '+%m/%d %H:%M') ====="
bash analysis/predict_btcv_trainfit.sh weighted psi6w3ps psi8w3ps

echo "===== 3. 訓練集：全部病例 $(date '+%m/%d %H:%M') ====="
bash analysis/predict_btcv_trainfit.sh all psi1w3ps psi6w3ps psi8w3ps allctrl psi1w3 psi6w3 psi8w3

echo "===== 全部完成 $(date '+%m/%d %H:%M') ====="