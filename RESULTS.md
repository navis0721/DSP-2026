# BDS（Benign Diversity-aware Sampling）實驗紀錄

> 基底：ISIC 2024 第一名方案（[ilyanovo/isic-2024](https://github.com/ilyanovo/isic-2024)）的 tabular stage（CatBoost / LightGBM / XGBoost + 影像模型 OOF 特徵）。
> 本 repo 在其上研究：**把良性欠採樣從 `RandomUnderSampler` 換成「考慮多樣性 / 風險」的抽樣，能不能提升 pAUC**，以及失敗的原因。
>
> 最後更新：2026-11-29

## 目錄
1. [方法與實驗設定](#1-方法與實驗設定)
2. [資料版本（重要）](#2-資料版本重要)
3. [結果：BDS ablation](#3-結果bds-ablation)
4. [良性異質性診斷](#4-良性異質性診斷)
5. [BDS 失敗原因診斷](#5-bds-失敗原因診斷)
6. [結論與下一步](#6-結論與下一步)
7. [檔案索引](#7-檔案索引)

---

## 1. 方法與實驗設定

### 抽樣器（`SamplingConfig`）
原 pipeline：`RandomOverSampler(0.003)` → `RandomUnderSampler(0.01)`。BDS 保持**相同的正例過採樣與良性預算**，只改變「挑哪些良性」：

| 參數 | 意義 |
|---|---|
| `cluster_col` | 分群欄位；`None` = 不分群 |
| `gamma` | 每群配額 q_c ∝ n_c^γ；0 = 每群相同，0.5 = 預設，1 = 等比例 |
| `risk_frac` | 每群配額中依 risk 由高到低挑的比例；0 = 隨機，1 = 全部挑最高 risk |
| `risk_col` | 排序分數，預設 `risk = mean(oof_eva_score, oof_edgenext_score)`（OOF，無 target leakage） |
| `patient_cap` | 每個病人最多被選幾張良性（單位：預算 / 病人數） |
| `neg_ratio` | 良性預算；0.01 = 1×、0.005 = 2×、0.05 = 1/5、0.2 = 1/20 |

三個主要組別：**A** = 只做 cluster 配額（cluster 內隨機）；**B** = 只依 risk 挑最高；**C** = cluster 配額 + risk 排序 + 病人上限（完整方法）。

### 分群來源
| 名稱 | 內容 |
|---|---|
| `cluster_labels` | 原方案的 tabular KMeans(k=29)，特徵 = `top_lof_features` |
| `cl_orig_k6`、`cl_lesion_clip_k6/k10` | k sweep：去掉身體位置特徵、0.5–99.5 百分位截斷後重新分群 |
| `cluster_img` | EVA02 影像 latent → PCA(64) → MiniBatchKMeans(k=29) |
| `cl_img_k6`、`cl_img_k10` | 同上，k 依穩定性（ARI）選 6 / 10 |

### 評估
- `StratifiedGroupKFold(5)`（group = patient），seed 1–9 → **45 folds**，與原方案的 `optimise_catboost` 相同切法。
- 模型：CatBoost（GPU、2000 iterations、原方案 Optuna 參數），242 個特徵。
- 指標：競賽 pAUC（TPR ≥ 0.8，範圍 0–0.2）。
- 比較：與 reference 在同一 (seed, fold) 上做 paired t-test，並報告勝率（45 folds 中贏的比例）。

---

## 2. 資料版本（重要）

影像模型 OOF（`oof_eva_score`、`oof_edgenext_score`、`old_set_*`）有兩個版本：

| 版本 | 路徑 | 對應結果 |
|---|---|---|
| **author**（之後一律使用） | `data/artifacts/author/` | `ablation_benign_sampling_author.csv` |
| local（自己重訓） | `data/artifacts/*.parquet` | `ablation_benign_sampling.csv` |

⚠️ local 的 `oof_forecasts_eva_base.parquet` 在 2026-11-28 被覆寫，**已無法重現 `ablation_benign_sampling.csv`**（同設定 random 只得 0.1785，原本 0.1818）。
local 結果保留作紀錄，結論方向與 author 一致；**之後所有實驗都用 author 資料**。
注意 author 的 OOF 是標準化分數（平均 0、std 1、可為負）。

---

## 3. 結果：BDS ablation

### 3.1 author 資料（主要結果）
來源：`notebooks/top-model.author-ablation.ipynb`

| 設定 | 分群 | γ | risk_frac | 病人上限 | 良性預算 | pAUC (mean±std) | Δ vs random | 勝率 | p |
|---|---|---|---|---|---|---|---|---|---|
| `random` | — | — | 0.0 | — | 1× | 0.1824 ± 0.0047 | — | — | — |
| `baseline_imblearn` | — | — | — | — | 1× | 0.1825 ± 0.0051 | +0.0001 | 0.56 | 0.70 |
| `A_img_k10` | cl_img_k10 | 0.5 | 0.0 | — | 1× | 0.1825 ± 0.0048 | +0.0001 | 0.62 | 0.43 |
| `B_risk_only` | — | — | 1.0 | — | 1× | 0.1726 ± 0.0082 | **−0.0099** | 0.04 | 2.4e-14 |
| `C_img` | cluster_img | 0.5 | 1.0 | 2.0 | 1× | 0.1772 ± 0.0073 | **−0.0052** | 0.13 | 1.3e-09 |
| `C_img_best` | cluster_img | 0.0 | 0.5 | 2.0 | 2× | 0.1821 ± 0.0053 | −0.0003 | 0.44 | 0.20 |

### 3.2 local 資料：完整預算
來源：`notebooks/top-model.ablation-run.ipynb`（資料已無法重現，見 §2）

| 設定 | 分群 | γ | risk_frac | 病人上限 | 良性預算 | pAUC (mean±std) | Δ vs random | 勝率 | p |
|---|---|---|---|---|---|---|---|---|---|
| `random` | — | — | 0.0 | — | 1× | 0.1818 ± 0.0061 | — | — | — |
| `baseline_imblearn` | — | — | — | — | 1× | 0.1814 ± 0.0062 | −0.0004 | 0.47 | 0.14 |
| `A_cluster_only` | cluster_labels | 0.5 | 0.0 | — | 1× | 0.1815 ± 0.0063 | −0.0002 | 0.44 | 0.33 |
| `B_risk_only` | — | — | 1.0 | — | 1× | 0.1727 ± 0.0082 | −0.0090 | 0.04 | 8.7e-12 |
| `C_full` | cluster_labels | 0.5 | 1.0 | 2.0 | 1× | 0.1787 ± 0.0067 | −0.0031 | 0.09 | 1.8e-08 |
| `C_nocap` | cluster_labels | 0.5 | 1.0 | — | 1× | 0.1731 ± 0.0072 | −0.0086 | 0.04 | 2.4e-14 |
| `C_gamma0` | cluster_labels | 0.0 | 1.0 | 2.0 | 1× | 0.1791 ± 0.0065 | −0.0026 | 0.18 | 8.4e-07 |
| `C_gamma1` | cluster_labels | 1.0 | 1.0 | 2.0 | 1× | 0.1770 ± 0.0071 | −0.0048 | 0.11 | 4.0e-11 |
| `C_mixed50` | cluster_labels | 0.5 | 0.5 | 2.0 | 1× | 0.1806 ± 0.0065 | −0.0011 | 0.27 | 7.2e-04 |
| `C_budget2x` | cluster_labels | 0.5 | 1.0 | 2.0 | 2× | 0.1809 ± 0.0068 | −0.0008 | 0.36 | 0.010 |

### 3.3 local 資料：影像分群
來源：`notebooks/top-model.img-clusters.ipynb`、`notebooks/top-model.kaggle-combo-check.ipynb`

| 設定 | 分群 | γ | risk_frac | 病人上限 | 良性預算 | pAUC (mean±std) | Δ vs random | 勝率 | p |
|---|---|---|---|---|---|---|---|---|---|
| `random` | — | — | 0.0 | — | 1× | 0.1818 ± 0.0061 | — | — | — |
| `A_img_k10` | cl_img_k10 | 0.5 | 0.0 | — | 1× | 0.1815 ± 0.0063 | −0.0003 | 0.40 | 0.21 |
| `C_img` | cluster_img | 0.5 | 1.0 | 2.0 | 1× | 0.1785 ± 0.0071 | −0.0032 | 0.16 | 7.4e-08 |
| `C_img_k6` | cl_img_k6 | 0.5 | 1.0 | 2.0 | 1× | 0.1774 ± 0.0073 | −0.0044 | 0.11 | 1.5e-08 |
| `C_img_k10` | cl_img_k10 | 0.5 | 1.0 | 2.0 | 1× | 0.1779 ± 0.0070 | −0.0039 | 0.16 | 2.2e-08 |
| `C_img_g0` | cluster_img | 0.0 | 1.0 | 2.0 | 1× | 0.1790 ± 0.0068 | −0.0027 | 0.22 | 3.0e-06 |
| `C_img_mixed50` | cluster_img | 0.5 | 0.5 | 2.0 | 1× | 0.1806 ± 0.0062 | −0.0011 | 0.29 | 5.1e-04 |
| `C_img_b2x` | cluster_img | 0.5 | 1.0 | 2.0 | 2× | 0.1809 ± 0.0067 | −0.0009 | 0.29 | 2.4e-03 |
| `C_img_best` | cluster_img | 0.0 | 0.5 | 2.0 | 2× | 0.1813 ± 0.0062 | −0.0005 | 0.36 | 0.088 |

### 3.4 local 資料：小預算（多樣性在只留少量良性時是否有用）
來源：`notebooks/top-model.ablation-small-budget.ipynb`、`notebooks/top-model.ksweep-ablation.ipynb`、`notebooks/top-model.img-clusters.ipynb`

| 設定 | 分群 | γ | 病人上限 | 良性預算 | pAUC (mean±std) | Δ vs random_bX | 勝率 | p |
|---|---|---|---|---|---|---|---|---|
| `random_b5` | — | — | — | 1/5 | 0.1811 ± 0.0067 | — | — | — |
| `A_b5` | cluster_labels | 0.5 | — | 1/5 | 0.1809 ± 0.0067 | −0.0003 | 0.38 | 0.16 |
| `A_g0_b5` | cluster_labels | 0.0 | — | 1/5 | 0.1807 ± 0.0065 | −0.0005 | 0.31 | 0.047 |
| `A_cap_b5` | cluster_labels | 0.5 | 2.0 | 1/5 | 0.1799 ± 0.0074 | −0.0012 | 0.20 | 2.4e-06 |
| `A_orig_k6_b5` | cl_orig_k6 | 0.5 | — | 1/5 | 0.1807 ± 0.0069 | −0.0004 | 0.33 | 0.041 |
| `A_lesion_clip_k6_b5` | cl_lesion_clip_k6 | 0.5 | — | 1/5 | 0.1807 ± 0.0065 | −0.0004 | 0.31 | 0.091 |
| `A_lesion_clip_k10_b5` | cl_lesion_clip_k10 | 0.5 | — | 1/5 | 0.1811 ± 0.0064 | −0.0001 | 0.40 | 0.71 |
| `A_lesion_clip_k10_g0_b5` | cl_lesion_clip_k10 | 0.0 | — | 1/5 | 0.1805 ± 0.0069 | −0.0007 | 0.29 | 3.9e-03 |
| `A_img_b5` | cluster_img | 0.5 | — | 1/5 | 0.1814 ± 0.0061 | +0.0002 | 0.51 | 0.30 |
| `A_img_k6_b5` | cl_img_k6 | 0.5 | — | 1/5 | 0.1813 ± 0.0065 | +0.0001 | 0.53 | 0.47 |
| `A_img_k10_b5` | cl_img_k10 | 0.5 | — | 1/5 | 0.1814 ± 0.0059 | +0.0003 | 0.49 | 0.29 |
| `random_b20` | — | — | — | 1/20 | 0.1804 ± 0.0063 | — | — | — |
| `A_b20` | cluster_labels | 0.5 | — | 1/20 | 0.1803 ± 0.0061 | −0.0000 | 0.49 | 0.90 |
| `A_g0_b20` | cluster_labels | 0.0 | — | 1/20 | 0.1800 ± 0.0064 | −0.0004 | 0.44 | 0.22 |
| `A_cap_b20` | cluster_labels | 0.5 | 2.0 | 1/20 | 0.1793 ± 0.0070 | −0.0011 | 0.33 | 1.3e-03 |

### 3.5 Kaggle 提交版本
`notebooks/kaggle/wb360-bds-{A,B,C}.ipynb`：在 `wb360-aligned-submission-fastall.ipynb` 上，把 CatBoost / LightGBM / XGBoost 每個 fold 的良性抽樣換成 BDS（使用作者 EVA02 latent 的影像分群）。

| Notebook | 設定 | CV pAUC | Public LB | Private LB |
|---|---|---|---|---|
| wb360-bds-A | A：EVA cluster(k=10) 配額、cluster 內隨機 | 0.1815 | _TODO_ | _TODO_ |
| wb360-bds-B | B：只依 risk 挑最高 | 0.1727 | _TODO_ | _TODO_ |
| wb360-bds-C | C：EVA cluster(k=29)、γ=0、risk_frac=0.5、cap 2×、預算 2× | 0.1813 | _TODO_ | _TODO_ |

### 3.6 ablation 小結
- **沒有任何 BDS 設定顯著贏過 random**。最好的情況（A 系列、`C_img_best`）只是和 random 持平。
- **risk 排序是主要的負面因素**，而且越依賴 risk 越差（local，tabular 分群、γ=0.5）：risk_frac 1.0（`C_full`）0.1787 → 0.5（`C_mixed50`）0.1806 → 0（`A_cluster_only`）0.1815。
- **病人上限很關鍵**：`C_nocap`（0.1731）幾乎和 `B_risk_only` 一樣差，加上限後的 `C_full` 是 0.1787。但在隨機抽樣（A 系列）下，上限反而略有損失（`A_cap_b5` −0.0012）。
- 預算加倍（2×）可以稀釋 risk 排序的傷害（`C_budget2x` −0.0008）。
- 分群方式（tabular / 影像、不同 k、γ）對 A 組幾乎沒有影響，小預算下也一樣。

### 3.7 author 資料：三種修法（`top-model.author-fixes.ipynb`）

針對 §5 的診斷提出的三種修法，seed 1–9（45 folds），和 §3.1 同一份 CSV、同樣的 fold 切分。

| 修法 | 設定 |
|---|---|
| 1. 改用 tabular-only OOF 分數排序 | `B_tab`、`B_tab_cap` |
| 2. 依 risk 機率抽樣（p ∝ (1−λ)/N + λ·rank^α，λ=0.5、α=3），可選 1/p 加權 | `S_img`、`S_img_ipw` |
| 3. 病人上限 2.0 | `B_cap`、`S_img_ipw_cap` |
| 三者組合 | `S_tab_ipw_cap` |

`risk_tab`：用去掉 18 個影像／舊資料特徵（`oof_*`、`old_set_*` 及衍生）後的 224 個特徵，以 5-fold CatBoost 產生的 OOF 分數。它本身是比影像 risk 更好的排序器（pAUC 0.171 vs 0.161），但和影像 risk 在良性上的 Spearman 只有 0.45，top-1% 良性重疊 18%。

| 設定 | pAUC | vs random | 勝率 | p | 補回 B→random 差距 |
|---|---|---|---|---|---|
| baseline_imblearn | 0.18253 | +0.00011 | 0.56 | 0.70 | — |
| **random** | **0.18242** | — | — | — | 100% |
| S_img_ipw | 0.18210 | −0.00031 | 0.42 | 0.061 | 97% |
| S_img | 0.18205 | −0.00037 | 0.44 | 0.12 | 96% |
| S_tab_ipw_cap | 0.18186 | −0.00056 | 0.40 | 0.012 | 94% |
| S_img_ipw_cap | 0.18179 | −0.00063 | 0.31 | 0.005 | 94% |
| B_tab | 0.17998 | −0.00244 | 0.11 | <1e-5 | 75% |
| B_tab_cap | 0.17897 | −0.00344 | 0.07 | <1e-5 | 65% |
| B_cap | 0.17528 | −0.00714 | 0.13 | <1e-5 | 28% |
| B_risk_only | 0.17255 | −0.00986 | 0.04 | <1e-5 | 0% |

圖：`data/artifacts/author_fixes/fixes_vs_random.png`。

**解讀**
- **三種修法都能補回大部分損失，但沒有一種贏過 random。** 最好的 `S_img_ipw` 只是和 random 打平（p=0.06，方向仍是負的）。
- **修法 1（換排序分數）補回 75%**：硬性只挑高風險良性時，換成非影像分數能大幅減輕傷害，支持 H1（「排序分數就是模型特徵」）。但剩下的 −0.0024 仍然非常顯著；`risk_tab` 也是模型可見特徵的函數，所以剩下的損失可以歸因於「依任何模型可見資訊截斷良性分布」。
- **修法 2（機率抽樣）補回約 96%**：保證每個良性至少有一半的隨機抽樣機率後，結果幾乎回到 random。1/p 加權沒有額外幫助（`S_img` → `S_img_ipw` +0.00005）。換句話說，傾斜越少越好，極限就是 random。
- **修法 3（病人上限）只在硬性選擇 + 影像 risk 時有幫助**（`B_cap` +0.0027 vs B）。搭配 `B_tab` 反而 −0.0010；搭配機率抽樣也 −0.0003，因為上限讓 1/p 權重變得極端（w_max ≈ 25，有效樣本數只剩 46%）。
- 結論：在這個 pipeline 中，**往高風險傾斜的良性抽樣沒有任何形式是有益的**，各種修法只是讓它退回 random。

---

## 4. 良性異質性診斷
來源：`notebooks/top-model.benign-diagnostics.ipynb`、`top-model.ksweep.ipynb`；圖在 `data/artifacts/benign_heterogeneity/`

- **tabular 分群的結構很弱**：benign 的 silhouette = 0.099（打亂 label 的對照是 −0.22；> 0.25 才算有明顯結構）。
- 各群差異主要來自色相（`tbp_lv_H`、`mean_hue_difference`，η² ≈ 0.69–0.70）和身體位置（`position_distance_3d`、`tbp_lv_y`，η² ≈ 0.79–0.80），而不是病灶本身的型態。
- 抽樣器實際選出的 benign 和全部 benign 的差異（TV = cluster 組成的 total variation、SMD = 標準化平均差）：
  - A：TV 0.084，risk 的 SMD 0.08，幾乎沒有偏移。
  - B：TV 0.29，risk 的 SMD **1.18**，分布嚴重偏移。
  - C：TV 0.084，risk 的 SMD 0.82。
- 解讀：良性樣本本身沒有明顯的子群，所以「依群配額」的 A 組基本上就等於隨機抽樣，這也說明了為什麼它和 random 持平。

---

## 5. BDS 失敗原因診斷
來源：`notebooks/top-model.bds-failure-diagnostics.ipynb`（author 資料、seed 1–4 × 5 folds）；圖在 `data/artifacts/bds_failure_diag/author/figures/`
（產生器：`tools/build_bds_failure_diag.py`；local 版結果在 `.../local/`）

重現：random 0.1822、B_risk_only 0.1731，與 author ablation 在同樣 seed 下的分數完全一致。

### 5.1 檢驗的假設
| # | 假設 | 檢查方法 | 結果 |
|---|---|---|---|
| H1 | risk 本身就是模型特徵，依它挑樣本等於截斷特徵分布，模型因此學到「影像分數高 ≠ 惡性」 | 特徵重要度、PDP；拿掉影像特徵的對照實驗 | **解釋約一半** |
| H1′ | 低 risk 良性完全沒被涵蓋（B 的訓練集沒看過 69.5% 的良性），模型在該區只能外推 | 逐樣本 pAUC 分解 | **解釋另一半** |
| H2 | 高風險良性集中在少數病人，模型學到病人特質 | 病人集中度；`B_cap`（B + 病人上限） | **約佔 28%** |
| H3 | 高風險良性有較多標籤雜訊 | iddx / lesion_id 組成、縮圖 | **證據弱** |

### 5.2 關鍵數字
- **pAUC**：random 0.1822、B 0.1731（−0.0092，20 對中贏 1 次）、B_cap 0.1756（−0.0066）。
- **H1：特徵重要度**：影像衍生特徵的重要度佔比從 0.414（random）降到 0.235（B）；`oof_eva_score` 從 0.214 降到 0.061。
- **H1：對照實驗**：拿掉 10 個影像衍生特徵後，B − random 的差距從 −0.0092 縮小到 −0.0042，縮小 54%（兩個差距的 paired t-test p = 0.0004）。
  - local 資料上的同一個實驗：差距只縮小 0.8%。這表示 H1 的強度取決於模型有多依賴影像分數；author 版的影像分數比較強，影響就比較大。
- **pAUC 分解**：pAUC 只取決於最難的那 20% 惡性，它們各自前面壓了多少良性。依 risk 分層看 B 的損失來源：
  - 惡性端：risk 在 p50–80 的惡性，貢獻 −0.011（最大來源）；p80–90 的惡性 −0.005。
  - 良性端：risk 低於 p50 的良性，損失 +0.0086。
  - 影像分數最高的惡性反而變好：p95–99 的貢獻 +0.007。
  - 解讀：B 讓模型不再相信影像分數，中等影像分數的惡性就不再被拉到大量良性的前面。
- **H2：病人集中度**：B 下單一病人最多被選 3886 張良性，加上限後是 231 張。被 B 大量選中的 30 個病人，驗證時良性的平均排名百分位從 0.492 降到 0.402（越低越像良性）。
- **H3：高風險良性的組成**：risk 前 1% 的良性中，98% 只標 "Benign"、Indeterminate 0.4%、有 `lesion_id` 16%（一般良性 5%）。它們的特徵是 nevi confidence 偏低（不像痣）、病灶偏大、ACEMID / MSKCC 比例偏高，看起來是特定的病灶族群，不像標籤雜訊。
  - 待人工檢視的清單：`data/artifacts/bds_failure_diag/author/suspect_benign_for_review.csv`（1237 筆：random 訓練的 GBDT 也給了比惡性中位數還高的分數）。

---

## 6. 結論與下一步

**結論**：在這個 pipeline 中，良性樣本缺乏明顯的子群結構，所以「多樣性配額」沒有帶來好處；「挑高風險良性」則明顯有害。損失大約一半來自「排序分數本身是模型特徵」，另一半來自「低風險良性沒被涵蓋」；病人集中度會再放大損失。

**三種修法的結果（§3.7）**：換成非影像排序分數補回 75% 的損失，機率抽樣補回約 96%，但沒有任何設定贏過 random；病人上限只在原始 B 有幫助。這確認了「排序分數是模型特徵」和「低風險良性沒被涵蓋」這兩個機制，也顯示往高風險傾斜的良性欠採樣在這個 pipeline 中沒有可利用的空間。

**下一步（建議）**
1. 停止在「選哪些良性」這個方向上繼續加變體；random（或 imblearn）作為最終設定。
2. 若要做 WB360 重建的 ablation，在 sampler 加 `RISK_SOURCE` 開關（`img` / `tab_full` 訓練時才有的完整欄位 / `tab_mode` 該 MODE 可見的欄位），並同步用同一套欄位重算病人層級特徵（`*_patient_norm`、`of`、`*__cluster`）和 `cluster_labels`。依 §3.7 的結果，只需要跑 `B_tab` 類型的設定確認趨勢即可。
3. `*_m` 特徵的修正（見下）可能比抽樣更值得做。

**已知問題**：`*_m` 特徵是「分數 ÷ 病人平均分數」。author 的分數平均接近 0，病人平均也可能接近 0，這個比值就會非常不穩定。建議之後評估改成「分數 − 病人平均」。

---

## 7. 檔案索引

| 路徑 | 內容 |
|---|---|
| `notebooks/top-model.ipynb` | 原方案的 tabular notebook，加上第一版 BDS ablation（seed 1–3） |
| `notebooks/top-model.ablation-run.ipynb` | 完整 ablation（local，seed 1–9） |
| `notebooks/top-model.ablation-small-budget.ipynb` | 小預算（1/5、1/20） |
| `notebooks/top-model.benign-diagnostics.ipynb` | 良性異質性診斷 |
| `notebooks/top-model.ksweep.ipynb`、`top-model.ksweep-ablation.ipynb` | tabular 分群的 k sweep，以及對應的 ablation |
| `notebooks/top-model.img-clusters.ipynb` | 影像 latent 分群 |
| `notebooks/top-model.kaggle-combo-check.ipynb` | 決定 Kaggle 版要用哪組設定 |
| `notebooks/top-model.author-ablation.ipynb` | author 資料上的 ablation |
| `notebooks/top-model.bds-failure-diagnostics.ipynb` | BDS 失敗原因診斷（`OOF_SOURCE` 開關） |
| `notebooks/top-model.author-fixes.ipynb` | 三種修法（tabular-only 排序、機率抽樣 + IPW、病人上限）；以 headless 執行，notebook 未存輸出，log 數字見 §3.7 |
| `notebooks/kaggle/` | Kaggle 提交用 notebook，以及產生它們的腳本 |
| `notebooks/extract_latents_*.py`、`pretrain_old_data.py`、`train_competition.py` | 影像模型預訓練、latent 抽取 |
| `data/artifacts/ablation_benign_sampling*.csv` | 每個 fold 的 ablation 結果（含完整 config JSON） |
| `data/artifacts/benign_heterogeneity/`、`data/artifacts/bds_failure_diag/*/figures/` | 診斷圖 |
| `tools/strip_progress.py` | 清掉 notebook 輸出中的進度條 |
| `tools/build_bds_failure_diag.py` | 產生診斷 notebook |
| `tools/build_author_fixes.py` | 產生三種修法的 notebook |
| `data/artifacts/author_fixes/fixes_vs_random.png` | 修法 vs random 的 paired 差異圖 |

未納入 repo：原始資料與影像（`data/original/`、`notebooks/images/`、`external_images_resized/`、`kaggle_dataset/`）、模型權重（`models/`）、OOF parquet、診斷用的 pickle 快取、log。
