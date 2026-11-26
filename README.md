# Ψ-Weighted Expert Models on nnU-Net

**以解剖結構約束（Ψ）找出分割模型容易出錯的病例，並在 nnU-Net 訓練時提高這些病例的 loss 權重，訓練「專家模型」。**

---

## 這個倉庫在做什麼

醫學影像分割模型的錯誤，常常表現為**不合解剖常理的形狀**：器官碎成好幾塊、心肌環出現缺口、輪廓凹凸不平。這些錯誤不需要標準答案就能從預測結果本身偵測出來。

本研究定義了十個結構約束 Ψ1–Ψ10（例如 Ψ6 = 連通元件數、Ψ7 = 環狀結構的洞數），用它們找出 baseline 模型最可能出錯的訓練病例，再讓模型在訓練時**多注意這些病例**：

```
① 訓練 baseline（官方 nnU-Net）
        │  5 折交叉驗證，取得每個訓練病例「沒被看過時」的預測（OOF）
        ▼
② 從預測遮罩計算 Ψ（不使用標準答案）
        │
        ▼
③ 篩選 proxy：哪個 Ψ 最能區分低分病例？（只用訓練集）
        │
        ▼
④ 取該 Ψ 最高的 30% 訓練病例，作為加權清單
        │
        ▼
⑤ 訓練專家模型：清單病例的 loss × 3，其餘不變
        │
        ▼
⑥ 在獨立測試集上比較 baseline 與專家
```

---

## 對 nnU-Net 做了什麼修改

**官方 nnU-Net 的訓練、loss、推論程式一行都沒改。** 本研究只新增一個繼承官方 `nnUNetTrainer` 的類別，並覆寫其中計算 loss 的那一步：

| | 官方 nnU-Net | 本研究 |
|---|---|---|
| loss 定義 | CE + Dice + deep supervision | **相同** |
| optimizer、學習率、資料增強、網路 | 自動配置 | **相同** |
| loss 如何套用到 batch | 整個 batch 算一次 | **逐張計算、清單病例 × 3、除以 batch 張數 n** |

$$L = \frac{1}{n}\sum_{i=1}^{n} w_i \cdot L_{\text{CE+Dice}}(x_i), \qquad w_i \in \{1,\ 3\}$$

專家模型命名為 `*w3n`（×3、÷n）。**對照組**（ACDC `ps1ctrl`、BTCV `allctrl`）權重全為 1、同樣逐張計算，與專家只差在 ×3 加權；
與 baseline 只差在 Dice 逐張計算而非整批計算。

完整說明見 [docs/CODE.md](docs/CODE.md)；與官方的逐檔比對見 `verification/`。

---

## 資料集

| 資料集 | 模態 | 結構 | 切分 | 狀態 |
|---|---|---|---|---|
| **BTCV** | 腹部 CT | 8 個器官 | 18 訓練 / 12 測試（TransUNet 公開切分） | 完成 |
| **ACDC** | 心臟 MRI | RV / Myo / LV | 80 / 20 位病人（160 / 40 影像） | 完成 |
| REFUGE | 眼底彩照 | 視盤 / 視杯 | 400 / 400 / 400（官方 training / validation / testing） | 專家訓練完成，另見 [psi-weighted-refuge](https://github.com/OwenWu930302/psi-weighted-refuge)（FunduSegmenter） |
| BUSI | 乳房超音波 | 腫瘤 | 517 / 130（U-KAN 原作者 80 / 20 切分） | 完成，另見 [psi-weighted-ukan](https://github.com/OwenWu930302/psi-weighted-ukan)（U-KAN）、[psi-weighted-hsam](https://github.com/OwenWu930302/psi-weighted-hsam)（H-SAM） |
| CAMUS | 超音波 | — | — | 程式已就緒，預測待補 |

資料本身不包含在倉庫中，請向各資料集官方取得（見 [docs/REPRODUCE.md](docs/REPRODUCE.md)）。

**REFUGE** 使用 FunduSegmenter（RETFound）而非 nnU-Net，流程、程式與結果放在獨立的倉庫：**[psi-weighted-refuge](https://github.com/OwenWu930302/psi-weighted-refuge)**。Ψ 定義、proxy 篩選、加權清單規則與加權 loss 與本倉庫相同。

**BUSI** 使用 U-KAN（AAAI 2025）與 H-SAM（CVPR 2024，SAM 類）而非 nnU-Net，流程、程式與結果各自放在獨立的倉庫：**[psi-weighted-ukan](https://github.com/OwenWu930302/psi-weighted-ukan)**、**[psi-weighted-hsam](https://github.com/OwenWu930302/psi-weighted-hsam)**。

---

## 主要結果

所有專家皆為 w3n（loss ÷ n）。比較以對照組為準（同一種逐張 loss，只差 ×3 加權）；括號為升 / 降例數與 Wilcoxon 配對檢定 p 值。

### 測試集 Dice（`results/analysis/test_overall.csv`）

| 資料集 | 模型 | Dice | Δ vs 對照組 | 升 / 降 | p | Δ vs baseline | p |
|---|---|---|---|---|---|---|---|
| ACDC（n = 40） | baseline | 0.9171 | −0.0031 | 15 / 25 | **0.025** | — | — |
| | **ps1ctrl（對照組）** | **0.9203** | — | — | — | +0.0031 | **0.025** |
| | Ψ1 ×3 † | 0.9214 | +0.0012 | 17 / 23 | 0.428 | +0.0043 | 0.162 |
| | Ψ6 ×3 † | 0.9238 | +0.0036 | 25 / 15 | 0.079 | +0.0067 | **< 0.001** |
| | Ψ7 ×3 † | 0.9202 | −0.0001 | 17 / 23 | 0.277 | +0.0030 | **0.028** |
| | Ψ10 ×3 | 0.9211 | +0.0008 | 16 / 24 | 0.493 | +0.0040 | **0.0498** |
| BTCV（n = 12） | baseline | 0.8533 | −0.0016 | 5 / 7 | 0.266 | — | — |
| | **allctrl（對照組）** | **0.8549** | — | — | — | +0.0016 | 0.266 |
| | Ψ1 ×3 | 0.8370 | −0.0179 | 1 / 11 | **0.001** | −0.0163 | **< 0.001** |
| | Ψ6 ×3 | 0.8352 | −0.0196 | 2 / 10 | **0.005** | −0.0181 | **0.005** |
| | Ψ8 ×3 | 0.8305 | −0.0243 | 1 / 11 | **0.001** | −0.0228 | **< 0.001** |

† ACDC 的 Ψ1 / Ψ6 / Ψ7 是以**測試集**預測判定顯著後選出的，存在測試集資訊洩漏，這三列不能作為無偏估計。Ψ10 是唯一完全依訓練集（5 折 OOF）篩選的 ACDC 專家。

### 訓練集：被加權的病例（`results/analysis/weighted_cases_*.csv`）

對照組 → 專家，模型訓練時看過這些病例（ACDC `fold_all` 模型；BTCV 由拿該病例訓練的各折模型預測後平均）。

| 資料集 | 專家 | 被加權病例 | 對照組 → 專家 | Δ | 升 / 降 | 比未加權病例多升 |
|---|---|---|---|---|---|---|
| ACDC | Ψ1 | 48 | 0.9578 → 0.9688 | +0.0110 | 48 / 0 | +0.0113 |
| ACDC | Ψ6 | 46 | 0.9577 → 0.9640 | +0.0063 | 46 / 0 | +0.0110 |
| ACDC | Ψ7 | 20 | 0.9592 → 0.9724 | +0.0132 | 20 / 0 | +0.0115 |
| ACDC | Ψ10 | 48 | 0.9589 → 0.9670 | +0.0081 | 48 / 0 | +0.0115 |
| BTCV | Ψ1 | 5 | 0.9609 → 0.9620 | +0.0012 | 5 / 0 | +0.0076 |
| BTCV | Ψ6 | 6 | 0.9639 → 0.9615 | −0.0024 | 0 / 6 | +0.0089 |
| BTCV | Ψ8 | 5 | 0.9646 → 0.9626 | −0.0020 | 0 / 5 | +0.0087 |

「比未加權病例多升」= 被加權病例的 Δ − 未加權病例的 Δ（Mann-Whitney 皆 p < 0.001）。

### 測試集：Ψ 挑到的病例（`results/analysis/test_selection.csv`、`test_summary.csv`）

- **prominent（特徵明顯）**：Ψ 超過訓練清單的門檻（測試集 Ψ 由 baseline 的預測計算，不看標註）
- **low_dice（真正低分）**：baseline 測試集 Dice 最低 30%（ACDC 12 例、BTCV 4 例），與訓練集篩選的低分組定義相同
- **false_pick**：prominent 但不是 low_dice；coverage = 挑到的低分 / low_dice；precision = 挑到的低分 / prominent

| 資料集 | 專家 | 門檻 | prominent | coverage | precision | all Δ | prominent Δ | low_dice Δ | false_pick Δ |
|---|---|---|---|---|---|---|---|---|---|
| ACDC | Ψ1 | ≥ 1.35495 | 11 | 7/12 | 7/11 | +0.0012 | +0.0056 | +0.0087 | −0.0090 |
| ACDC | Ψ6 | > 0 | 20 | 9/12 | 9/20 | +0.0036 | +0.0055 | +0.0092 | +0.0002 |
| ACDC | Ψ7 | > 0 | 9 | 6/12 | 6/9 | −0.0001 | +0.0012 | +0.0014 | −0.0011 |
| ACDC | Ψ10 | ≤ 0.0772798 | 10 | 5/12 | 5/10 | +0.0008 | +0.0060 | +0.0048 | −0.0014 |
| BTCV | Ψ1 | ≥ 1.36336 | 3 | 1/4 | 1/3 | −0.0179 | −0.0190 | −0.0159 | −0.0226 |
| BTCV | Ψ6 | ≥ 14 | 2 | 2/4 | 2/2 | −0.0196 | −0.0145 | −0.0105 | — |
| BTCV | Ψ8 | ≥ 0.262815 | 0 | 0/4 | — | −0.0243 | — | −0.0148 | — |

prominent、low_dice、false_pick 各組的 Wilcoxon p 皆 > 0.1。

### 重點

1. **baseline 重現了文獻數值**：BTCV baseline 0.8533，SAMA-UNet 論文報告的 nnUNet 為 0.8493。
2. **×3 加權讓被加權病例擬合得更好**：七個專家的被加權病例都比未加權病例多升 +0.008 至 +0.012（皆 p < 0.001）。
3. **ACDC：專家與對照組幾乎無差異**（−0.0001 至 +0.0036，皆不顯著）。相對 baseline 的進步主要來自逐張計算 loss（對照組本身 +0.0031，p = 0.025），而非 Ψ 選到的病例；Ψ 挑到的病例進步略多（+0.001 至 +0.006），但不顯著。
4. **BTCV：三個專家都顯著低於對照組**（−0.018 至 −0.024，12 例中 10–11 例下降）。可能原因：BTCV 的 batch 只有 4 張，÷n 時 loss 隨 batch 中清單病例的數量在 1 到 3 倍之間跳動（ACDC 的 batch 有 56 張，比例穩定）。
5. **proxy 篩選必須使用 OOF 預測**：同一批 ACDC 訓練影像，用看過它們的模型預測時 Dice 為 0.9890（飽和），OOF 預測為 0.9162；篩選出的 proxy 排名也因此改變。

完整數據見 [docs/RESULTS.md](docs/RESULTS.md) 與 `results/`。

---

## 快速開始

```bash
export PSI_ROOT=$HOME/psi_workspace
git clone https://github.com/OwenWu930302/psi-weighted-nnunet.git $PSI_ROOT/psi-weighted-nnunet
cd $PSI_ROOT/psi-weighted-nnunet
source env.sh
```

之後依 **[docs/REPRODUCE.md](docs/REPRODUCE.md)** 的第 1–10 步執行：環境安裝、資料準備、前處理、訓練、推論、分析。每一步都附有檢查指令與預期結果。開始訓練前，執行 `bash verification/preflight.sh` 做總檢查。

所有程式的路徑都由環境變數 `PSI_ROOT` 決定，只需修改 `env.sh` 的一行。

---

## 倉庫結構

```
env.sh               路徑設定（每個終端機先 source）
nnunet_extension/    Ψ 加權 trainer（唯一與 nnU-Net 互動的程式）
data_conversion/     TransUNet 資料轉 NIfTI、BTCV / ACDC 轉為 nnU-Net 格式、ACDC 依病人分組的 5 折
psi/                 十個 Ψ 的計算、Ψ8 重新推論、proxy 篩選、加權清單產生
weight_lists/        各專家實際使用的加權清單
splits/              資料切分紀錄（可重現）
configs/             nnU-Net plans 與 dataset.json（本研究實際使用）
analysis/            結果整理（analyze_nnunet.py）、BTCV 訓練集預測、proxy 篩選報告
results/             原始實驗的結果 CSV（不含影像）：psi_selection/、percase/、analysis/
verification/        與官方 nnU-Net 一致性的驗證腳本與報告
patches/             原作者環境對官方 nnU-Net 的唯一修改（單卡不執行，重現不需要）
docs/                方法、程式說明、結果、重現步驟
```

| 文件 | 內容 |
|---|---|
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | 從零開始的完整重現步驟 |
| [docs/METHODS.md](docs/METHODS.md) | 方法、訓練參數、資料切分、推論設定、已知限制 |
| [docs/CODE.md](docs/CODE.md) | 每支程式、每個函式的說明，與 nnU-Net 的差異 |
| [docs/RESULTS.md](docs/RESULTS.md) | 所有數據與解讀 |

---

## 環境

nnU-Net v2.8.1（官方 MIC-DKFZ/nnUNet，commit `468cf80`）、PyTorch 2.5.1、Python 3.10、單張 RTX 4080。

---

## 參考文獻

- Isensee F. et al. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods 18, 203–211 (2021).
- Isensee F. et al. *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation.* MICCAI (2024).
- Qamar S. et al. *UNet with Self-Adaptive Mamba-Like Attention and Causal-Resonance Learning for Medical Image Segmentation.* arXiv:2505.15234 (2025).（僅沿用資料切分協定）
- Chen J. et al. *TransUNet.*（BTCV 切分來源）
- Maier-Hein L. et al. *Metrics reloaded.* Nature Methods 21, 195–212 (2024).

## License

Apache-2.0，見 [LICENSE](LICENSE)。
