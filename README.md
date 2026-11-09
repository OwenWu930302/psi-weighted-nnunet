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
| loss 如何套用到 batch | 整個 batch 算一次 | batch 含清單病例時，**逐張計算、清單病例 × 3、以權重和正規化** |

$$L = \frac{\sum_i w_i \cdot L_{\text{CE+Dice}}(x_i)}{\sum_i w_i}, \qquad w_i \in \{1,\ 3\}$$

完整說明見 [docs/CODE.md](docs/CODE.md)；與官方的逐檔比對見 `verification/`。

---

## 資料集

| 資料集 | 模態 | 結構 | 切分 | 狀態 |
|---|---|---|---|---|
| **BTCV** | 腹部 CT | 8 個器官 | 18 訓練 / 12 測試（TransUNet 公開切分） | 完成 |
| **ACDC** | 心臟 MRI | RV / Myo / LV | 80 / 20 位病人（160 / 40 影像） | 完成 |
| REFUGE | 眼底彩照 | 視盤 / 視杯 | 400 / 400 / 400（官方 training / validation / testing） | 專家訓練完成，另見 [psi-weighted-refuge](https://github.com/OwenWu930302/psi-weighted-refuge)（FunduSegmenter） |
| BUSI | 乳房超音波 | 腫瘤 | 517 / 130（U-KAN 原作者 80 / 20 切分） | 完成，另見 [psi-weighted-busi](https://github.com/OwenWu930302/psi-weighted-busi)（U-KAN） |
| CAMUS | 超音波 | — | — | 程式已就緒，預測待補 |

資料本身不包含在倉庫中，請向各資料集官方取得（見 [docs/REPRODUCE.md](docs/REPRODUCE.md)）。

**REFUGE** 使用 FunduSegmenter（RETFound）而非 nnU-Net，流程、程式與結果放在獨立的倉庫：**[psi-weighted-refuge](https://github.com/OwenWu930302/psi-weighted-refuge)**。Ψ 定義、proxy 篩選、加權清單規則與加權 loss 與本倉庫相同。

**BUSI** 使用 U-KAN（AAAI 2025）而非 nnU-Net，流程、程式與結果同樣放在獨立的倉庫：**[psi-weighted-busi](https://github.com/OwenWu930302/psi-weighted-busi)**。

---

## 主要結果（測試集 Dice）

數值為病例平均 Dice；括號為相對 baseline 的升 / 降例數與 Wilcoxon 配對檢定 p 值。

| 資料集 | 模型 | Dice | Δ | 升 / 降 | p |
|---|---|---|---|---|---|
| BTCV（n = 12） | baseline | **0.8533** | — | — | — |
| | Ψ1 ×3 | 0.8477 | −0.0056 | 4 / 8 | 0.064 |
| | Ψ6 ×3 | 0.8412 | −0.0122 | 3 / 9 | **0.016** |
| | Ψ8 ×3 | 0.8506 | −0.0027 | 4 / 8 | 0.204 |
| | Ψ1 ×3（對齊）§ | 0.8517 | −0.0016 | 4 / 8 | 0.204 |
| | Ψ6 ×3（對齊）§ | 0.8550 | +0.0017 | 5 / 7 | 0.970 |
| | Ψ8 ×3（對齊）§ | 0.8482 | −0.0052 | 6 / 6 | 0.204 |
| | allctrl（對照組）‡ | 0.8549 | +0.0016 | 7 / 5 | 0.266 |
| ACDC（n = 40） | baseline | **0.9171** | — | — | — |
| | Ψ1 ×3 † | 0.9241 | +0.0070 | 26 / 14 | **0.030** |
| | Ψ6 ×3 † | 0.9213 | +0.0042 | 30 / 10 | **0.004** |
| | Ψ7 ×3 † | 0.9239 | +0.0068 | 23 / 17 | 0.062 |
| | Ψ10 ×3 | 0.9222 | +0.0051 | 27 / 13 | 0.146 |
| | ps1ctrl（對照組）‡ | 0.9203 | +0.0031 | 25 / 15 | **0.025** |

† ACDC 的 Ψ1 / Ψ6 / Ψ7 是以**測試集**預測判定顯著後選出的，存在測試集資訊洩漏，這三列不能作為無偏估計。Ψ10 是唯一完全依訓練集（5 折 OOF）篩選的 ACDC 專家。

‡ 對照組：權重等同 1（倍率 1.0001），但與專家一樣逐張計算 loss。與 baseline 只差在 Dice 逐張計算，與專家只差在有沒有 ×3 加權。BTCV 的 allctrl 清單為全部 18 個訓練病例，每個 batch 都逐張計算；ACDC 的 ps1ctrl 沿用 Ψ1 清單（batch 56 張，幾乎每個 batch 都逐張計算）。

§ 對齊版：BTCV 的 batch 只有 4 張，舊版專家約 20–28% 的 batch 沒有抽到清單病例，會走官方的整批 Dice，與對照組 allctrl（100% 逐張計算）不一致。對齊版把所有權重乘上 1.0001（清單與其他病例仍為 3 : 1），使每個 batch 都逐張計算，與 allctrl 只差在 ×3 加權。

1. **baseline 重現了文獻數值**：BTCV baseline 0.8533，SAMA-UNet 論文報告的 nnUNet 為 0.8493。
2. **BTCV 上加權沒有改善泛化。** 舊版專家低於對照組 allctrl（−0.004 至 −0.014），但其中一部分來自 loss 計算方式不一致（見 §）。對齊後與 allctrl 相比，測試集上 Ψ6 無差異（+0.0001，p = 0.68），Ψ1 −0.0032（p = 0.021），Ψ8 −0.0067（p = 0.052）；OOF 方向相同（Ψ6 +0.0000、Ψ1 −0.0024、Ψ8 −0.0049，皆不顯著）。
3. **ACDC 上四個專家都進步，但幅度相近**（+0.004 至 +0.007），連反向篩選的 Ψ10 也進步。對照組 ps1ctrl 本身即顯著優於 baseline（+0.0031，p = 0.025），專家只比 ps1ctrl 再高約 0.001 至 0.004；改善主要來自逐張計算 loss，而非 Ψ 選到的病例。
4. **加權確實讓被加權病例擬合得更好，但沒有轉移到測試集。** 在同一種逐張 loss 下（專家 vs 對照組），訓練集上被加權組皆提升：ACDC 四個專家（Ψ1、Ψ6、Ψ7 逐例全升，Ψ10 39 / 9）、BTCV 三個對齊版專家逐例全升（5 / 5、6 / 6、5 / 5，+0.0012 至 +0.0024）；被加權組比未加權組多升約 +0.005（BTCV）至 +0.01（ACDC）。逐例資料見 `results/weighted_cases/`。
5. **proxy 篩選必須使用 OOF 預測**：同一批 ACDC 訓練影像，用看過它們的模型預測時 Dice 為 0.9890（飽和），OOF 預測為 0.9162；篩選出的 proxy 排名也因此改變。

完整數據見 [docs/RESULTS.md](docs/RESULTS.md) 與 `results/`。

<!-- test_prominent -->
### 測試集：特徵明顯的病例（w3n 專家）

- **w3n**：拿掉 ÷Σw，改為 loss = Σ wᵢ·Lᵢ / n，被加權病例會使該 batch 的 loss 變大；權重皆乘 1.0001，使每個 batch 都逐張計算，權重全為 1 時與對照組（ps1ctrl / allctrl）相同。
- **測試集 Ψ**：由 baseline 的測試集預測計算（不使用標註，也不使用專家的預測）。
- **特徵明顯**：直接套用訓練集加權清單的門檻（前 30%：Ψ ≥ 清單最小值；Ψ10：Ψ ≤ 清單最大值；ACDC Ψ6 / Ψ7：Ψ > 0），門檻的決定不使用任何測試集資訊。
- **比較**：專家 vs 對照組（同一種逐張 loss，只差 ×3 加權）；其他病例的 Δ 代表兩模型的整體偏移，差距 = 明顯組多出的變化。

| 資料集 | 專家 | 門檻（訓練清單） | 明顯組 / 測試集 | 對照組 → 專家（明顯組） | Δ | 升 / 降 | p | 其他病例 Δ | 差距 |
|---|---|---|---|---|---|---|---|---|---|
| ACDC | Ψ1 | ≥ 1.35495 | 11 / 40 | 0.8794 → 0.8849 | +0.0056 | 5 / 6 | 0.765 | -0.0005 | +0.0060 |
| ACDC | Ψ6 | > 0 | 20 / 40 | 0.9148 → 0.9203 | +0.0055 | 10 / 10 | 0.475 | +0.0016 | +0.0039 |
| ACDC | Ψ7 | > 0 | 9 / 40 | 0.8727 → 0.8739 | +0.0012 | 4 / 5 | 0.910 | -0.0005 | +0.0017 |
| ACDC | Ψ10 | ≤ 0.0772798 | 10 / 40 | 0.8916 → 0.8976 | +0.0060 | 6 / 4 | 0.557 | -0.0009 | +0.0069 |
| BTCV | Ψ1 | ≥ 1.36336 | 3 / 12 | 0.8425 → 0.8234 | -0.0190 | 1 / 2 | 0.500 | -0.0175 | -0.0016 |
| BTCV | Ψ6 | ≥ 14 | 2 / 12 | 0.7924 → 0.7779 | -0.0145 | 0 / 2 | 0.500 | -0.0207 | +0.0062 |
| BTCV | Ψ8 | ≥ 0.262815 | 0 / 12 | — | — | — | — | -0.0243 | — |

ACDC：特徵明顯組 Δ 為 +0.0012 至 +0.0060（Wilcoxon 顯著 0 / 4），比其他病例多 +0.0017 至 +0.0069；BTCV：整個測試集 Δ 為 -0.0243 至 -0.0179（下降例數 11, 10, 11 / 12），特徵明顯組 3, 2, 0 例。

註：ACDC Ψ1 / Ψ6 / Ψ7 當初依測試集結果選出（†），只有 Ψ10 與 BTCV 三個專家無此問題。BTCV Ψ8 沒有測試病例達到門檻：訓練集門檻來自單一折模型的預測，測試集 Ψ8 來自 5 折 ensemble，ensemble 對旋轉較穩定、Ψ8 系統性偏低。BTCV 測試集僅 12 例，明顯組人數少，只能看方向。

逐例資料：`results/test_prominent/test_prominent_<資料集>.csv`（`prominent` = 是 / 否、逐器官前後）；總表：`test_prominent_summary.csv`（含整個測試集）、`test_prominent_compare.csv`；BTCV 測試集 Ψ：`results/psi_caselevel/caselevel_btcv_test.csv`。
<!-- /test_prominent -->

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
analysis/            結果整理（CSV）與作圖
results/             原始實驗的結果 CSV、圖、報告（不含影像）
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
