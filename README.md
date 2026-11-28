# 胸部 X 光多標籤疾病分類：CNN vs Vision Transformer

使用 NIH ChestX-ray14 資料集，比較 Transformer（ViT-B/16）與 CNN（ResNet-50）在胸部 X 光 14 種疾病多標籤分類上的表現，並透過熱力圖比較兩種架構關注的影像區域。

---

## 研究問題

1. 在相同的資料、前處理與訓練設定下，Transformer（ViT-B/16）是否比 CNN（ResNet-50）更適合胸部 X 光的多標籤分類？
2. 不同架構做出判斷時，關注的影像區域是否不同？是否對準了醫師判斷的病灶？
3. 模型是否可能依據其他線索（例如拍攝姿勢）判斷疾病，而不是依據真正的病灶特徵？

---

## 資料集

**NIH ChestX-ray14**（[Kaggle](https://www.kaggle.com/datasets/nih-chest-xrays/data)，Wang et al., 2017）

| 項目 | 數值 |
|---|---|
| 影像數 | 112,120 張（PNG，1024×1024，灰階） |
| 病人數 | 30,805 位 |
| 標籤 | 14 種疾病，多標籤；無疾病者標記為 No Finding（53.8%） |
| 標註方式 | 以 NLP 從放射科報告自動抽取，預期準確率 > 90% |

### 類別分佈（各疾病分布不平衡）

| 疾病 | 影像數 | 疾病 | 影像數 |
|---|---|---|---|
| Infiltration | 19,894 | Pleural_Thickening | 3,385 |
| Effusion | 13,317 | Cardiomegaly | 2,776 |
| Atelectasis | 11,559 | Emphysema | 2,516 |
| Nodule | 6,331 | Edema | 2,303 |
| Mass | 5,782 | Fibrosis | 1,686 |
| Pneumothorax | 5,302 | Pneumonia | 1,431 |
| Consolidation | 4,667 | Hernia | 227 |

### Part1 的發現

- 每位病人影像數差異大：中位數 1 張、平均 3.6 張、最多 184 張 → 必須根據病人切分，避免在訓練時拿到測試集資料。
- 拍攝姿勢與疾病相關：AP 影像有疾病的比例為 53.0%，PA 為 41.6% → 模型可能學到根據姿勢判斷疾病。
- 官方 test set 疾病比例較高：例如 Pneumothorax 在 test 為 10.4%，train 僅 3.1%。
- 年齡欄位有異常值：最大值 414 歲，16 筆 > 100 歲。

---

## 方法

### 資料切分（根據病人 ID）

| Split | 影像數量 | 來源 |
|---|---|---|
| Train | 77,988 | 官方 `train_val_list.txt`，占 90% |
| Validation | 8,536 | 官方 `train_val_list.txt`，占 10% |
| Test | 25,596 | 官方 `test_list.txt` |

### 前處理

- 全部影像預先縮為 256×256 的灰階圖片，以 memmap（存放在硬碟上的陣列）寫入並存成 `.npy` 檔
- 灰階複製為 3 通道，以 ImageNet 平均值與標準差正規化
- 訓練增強：RandomResizedCrop(224, scale 0.8–1.0)、RandomRotation(±10°)

### 模型

| 模型 | 類型 | timm 權重 | 參數量 |
|---|---|---|---|
| ResNet-50 | CNN | `resnet50.a1_in1k` | 約 23.5M |
| ViT-B/16 | Transformer | `vit_base_patch16_224.augreg_in21k_ft_in1k` | 約 85.8M |

兩個模型皆使用 ImageNet 預訓練權重，將最後的分類層替換為 14 個輸出後微調模型。

### 訓練設定

| 設定 | 值 |
|---|---|
| 損失函數 | `BCEWithLogitsLoss`（每個類別獨立的 sigmoid + Binary Cross-Entropy） |
| 優化器 | AdamW，weight decay 0.05 |
| 學習率 | ResNet-50：1e-4；ViT-B/16：3e-5 |
| 學習率排程 | OneCycleLR（前 10% warmup，之後下降） |
| Batch size | 64 |
| Epochs | 8 |
| 其他 | 混合精度（FP16）、梯度裁剪 1.0、隨機種子 42 |
| 模型選擇 | 根據 validation mean AUROC 保留最佳 epoch |
| 硬體 | Kaggle GPU（Tesla T4） |

### 評估指標

- 各類別 AUROC：因為標籤分布不平衡，多數類別的陽性比例都很低（例如 Hernia 僅 0.2%），模型對所有影像都預測「沒有」，accuracy 也能達到 99.8%，因此直接計算 accuracy 較沒有參考價值。
- Patient-level Cluster Bootstrap 95% 信賴區間檢定：以測試集作為母體，每次從測試集的病患中可重複地隨機抽出與原本相同數量的病患進行統計，重複 500 次，檢定兩模型在 14 種病症上的表現差距是否顯著。
- PA / AP 分組評估與捷徑檢查
- 熱力圖：兩個模型皆使用 Grad-CAM（ResNet-50 取 `layer4`，ViT-B/16 取最後一個 block 的 `norm1`），ViT-B/16 另外使用 Attention Rollout
- Pointing Game：以資料集提供的醫師標註病灶框確認熱力圖定位能力

---

## 結果

### Test set AUROC

Test set 共 25,596 張影像。95% 信賴區間以 Patient-level Cluster Bootstrap（B = 500）估計。

| 疾病 | 陽性數 | ResNet-50 | ViT-B/16 | 差距（ViT − ResNet）[95% CI] |
|---|---|---|---|---|
| Atelectasis | 3,279 | 0.7414 | 0.7636 | +0.022 [0.016, 0.029] |
| Cardiomegaly | 1,069 | 0.8523 | 0.8906 | +0.038 [0.028, 0.048] |
| Effusion | 4,658 | 0.8096 | 0.8272 | +0.018 [0.013, 0.023] |
| Infiltration | 6,112 | 0.6843 | 0.6885 | +0.004 [−0.002, 0.010] † |
| Mass | 1,748 | 0.7430 | 0.7991 | +0.056 [0.043, 0.072] |
| Nodule | 1,623 | 0.6842 | 0.7373 | +0.053 [0.040, 0.067] |
| Pneumonia | 555 | 0.6828 | 0.7125 | +0.030 [0.010, 0.051] |
| Pneumothorax | 2,665 | 0.8271 | 0.8494 | +0.022 [0.009, 0.036] |
| Consolidation | 1,815 | 0.7242 | 0.7546 | +0.031 [0.019, 0.041] |
| Edema | 925 | 0.8234 | 0.8436 | +0.020 [0.010, 0.029] |
| Emphysema | 1,093 | 0.8039 | **0.8819** | **+0.078** [0.064, 0.092] |
| Fibrosis | 435 | 0.7681 | 0.8230 | +0.055 [0.036, 0.078] |
| Pleural_Thickening | 1,143 | 0.7306 | 0.7606 | +0.030 [0.016, 0.045] |
| Hernia | 86 | 0.8280 | 0.8579 | +0.030 [−0.024, 0.069] † |
| **Mean** | – | **0.7645** [0.756, 0.772] | **0.7993** [0.793, 0.805] | **+0.035** [0.029, 0.039] |

† 差異不顯著。

**分析**

- ViT-B/16 在 14 個類別中 AUROC 都較高，其中 12 類達統計顯著；500 次 bootstrap 中 ViT 的 mean AUROC 均高於 ResNet-50。
- 差距最大的是 Emphysema（肺氣腫）、Mass（腫塊）、Fibrosis（纖維化）、Nodule（結節），約 +0.05 到 +0.08。
- Infiltration 在兩個模型中都是表現最差的類別（約 0.69），且無顯著差異。
- Hernia 無顯著差異，但陽性樣本只有 86 個，樣本數太少，無法下結論。
- Test 分數低於 validation（ResNet 0.789 → 0.765，ViT 0.829 → 0.799）。

### 拍攝姿勢（PA / AP）分析

| 姿勢 | 影像數 | 有疾病比例 | ResNet-50 mAUC | ViT-B/16 mAUC |
|---|---|---|---|---|
| PA（站立） | 11,096 | 56.7% | 0.7562 | 0.7929 |
| AP（多為臥床） | 14,500 | 65.1% | 0.7281 | 0.7760 |

**捷徑檢查**：只看 No Finding 影像，用模型的平均預測患病機率區分 AP 與 PA，並計算 AUROC。若模型不受姿勢影響，AUROC 應接近 0.5。

| 模型 | 平均預測患病機率（PA） | 平均預測患病機率（AP） | 區分 AP/PA 的 AUROC |
|---|---|---|---|
| ResNet-50 | 0.0453 | 0.0594 | 0.616 |
| ViT-B/16 | 0.0452 | 0.0570 | 0.588 |

- 兩個模型對沒有疾病的 AP 影像都給出較高的患病機率，顯示模型可能有輕度的姿勢相關偏差，ResNet-50 較明顯。

### 訓練過程（Validation set）

| Epoch | ResNet-50 train loss | ResNet-50 val mAUC | ViT-B/16 train loss | ViT-B/16 val mAUC |
|---|---|---|---|---|
| 1 | 0.2876 | 0.7129 | 0.1598 | 0.7991 |
| 2 | 0.1463 | 0.7498 | 0.1371 | 0.8162 |
| 3 | 0.1413 | 0.7781 | 0.1322 | 0.8219 |
| 4 | 0.1376 | 0.7820 | 0.1277 | **0.8285** |
| 5 | 0.1348 | **0.7893** | 0.1225 | 0.8276 |
| 6 | 0.1327 | 0.7878 | 0.1152 | 0.8224 |
| 7 | 0.1317 | 0.7884 | 0.1071 | 0.8180 |
| 8 | 0.1311 | 0.7893 | 0.1021 | 0.8128 |

- ResNet-50：第 5 個 epoch 之後不再明顯進步（最佳 val mAUC 0.7893），train loss 仍緩慢下降。
- ViT-B/16：第 4 個 epoch 達到最佳（0.8285），之後 train loss 持續下降但 val mAUC 下滑，有 overfitting 的情況。

![Training curves](results/figures/training_curves.png)

### ROC 曲線

![ROC curves](results/figures/roc_curves.png)

### 熱力圖與病灶定位

![Heatmaps](results/figures/heatmaps_case0.png)

綠框為放射科醫師標註的病灶位置。ResNet-50 最後一層特徵圖為 7×7，ViT-B/16 為 14×14 個 patch，因此 ViT 的熱力圖解析度較高。

**Pointing Game**：使用 `BBox_List_2017.csv` 中 984 個醫師標註的病灶框，計算熱力圖最亮的點落在框內的比例。「Center baseline」永遠指向影像正中央，作為比較基準。

| 疾病 | 病灶框數 | ResNet-50 Grad-CAM | ViT-B/16 Grad-CAM | ViT-B/16 Rollout | Center baseline |
|---|---|---|---|---|---|
| Atelectasis | 180 | **0.150** | 0.100 | 0.000 | 0.061 |
| Cardiomegaly | 146 | 0.644 | 0.925 | 0.048 | **0.973** |
| Effusion | 153 | 0.157 | **0.190** | 0.007 | 0.026 |
| Infiltration | 123 | 0.195 | 0.195 | 0.008 | **0.228** |
| Mass | 85 | 0.165 | **0.235** | 0.000 | 0.106 |
| Nodule | 79 | 0.000 | **0.013** | 0.000 | 0.000 |
| Pneumonia | 120 | 0.025 | **0.200** | 0.008 | 0.142 |
| Pneumothorax | 98 | 0.041 | **0.071** | 0.000 | 0.010 |
| **Overall** | 984 | 0.193 | **0.262** | 0.010 | 0.215 |

- ViT-B/16 Grad-CAM 整體命中率最高（26.2%），在 8 類中有 6 類高於 ResNet-50。
- ResNet-50 的整體命中率（19.3%）低於「永遠指中央」的基準（21.5%）。
- Nodule 三種方法都接近 0：結節很小，在 224×224 解析度與 7×7／14×14 的熱力圖下難以精確定位。
- Attention Rollout 命中率接近 0：它不針對特定疾病，且最亮點可能落在背景或影像邊緣的 token 上。
- 整體而言，兩個模型定位病灶的能力仍不高。只用影像層級的標籤訓練，模型不一定能學會找到病灶位置。

### 結論

1. **在本實驗設定下，ViT-B/16 的分類表現顯著優於 ResNet-50**：test mean AUROC 0.799 vs 0.765（差距 +0.035，95% CI [0.029, 0.039]），14 類中有 12 類的差異達統計顯著。
2. **ViT-B/16 的熱力圖定位也較好**，但兩者的整體定位能力都不佳，ResNet-50 甚至低於中央基準，顯示高 AUROC 不代表模型是根據實際病灶位置判斷病症。
3. **兩個模型都對 AP 影像表現較差，且有輕度姿勢相關偏差**。
4. **預訓練資料量差異**：ViT-B/16 使用 ImageNet-21k 預訓練，資料量大約是 ResNet-50 所用 ImageNet-1k 的 10 倍，這可能是 ViT-B/16 分類表現較佳的原因之一。

---

## 專案結構

```
.
├── README.md
├── notebooks/
│   ├── nih-part1-eda-split.ipynb    # 資料探索、根據病人切分訓練、驗證、測試集
│   ├── nih-part2-preprocess.ipynb   # 縮圖為 256×256 並存為 .npy
│   ├── nih-part3-training.ipynb     # 訓練 ResNet-50 與 ViT-B/16
│   └── nih-part4-evaluation.ipynb   # Test set 評估、信賴區間、PA/AP 分析、熱力圖
└── results/
    └── figures/                     # 圖表輸出
```

### 重現方式

所有 notebook 皆在 Kaggle 上執行，依序加入前一個 notebook 的輸出作為 input：

1. `nih-part1-eda-split`：Input 為 `nih-chest-xrays/data`，輸出 `nih_split.csv`
2. `nih-part2-preprocess`：Input 為 Part 1 的輸出與 `nih-chest-xrays/data`，輸出 `nih256.npy`、`nih_split.csv`（含 `npy_idx` 欄位）
3. `nih-part3-training`：Input 為 Part 2 的輸出，需開啟 GPU 與 Internet，輸出模型權重 `*_best.pt` 與訓練紀錄 `*_history.csv`
4. `nih-part4-evaluation`：Input 為 Part 2、Part 3 的輸出與 `nih-chest-xrays/data`，並開啟 GPU

---

## 參考文獻

- Wang, X. et al. (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* CVPR.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Dosovitskiy, A. et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- Abnar, S. & Zuidema, W. (2020). *Quantifying Attention Flow in Transformers.* ACL.
- Wightman, R. *PyTorch Image Models (timm).* https://github.com/huggingface/pytorch-image-models
