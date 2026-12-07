# BDS（Benign Diversity-aware Sampling）實驗紀錄

> 基底：ISIC 2024 第一名方案（[ilyanovo/isic-2024](https://github.com/ilyanovo/isic-2024)）的 tabular stage（CatBoost / LightGBM / XGBoost + 影像模型 OOF 特徵）。
> 本 repo 在其上研究：**把良性欠採樣從 `RandomUnderSampler` 換成「考慮多樣性 / 風險」的抽樣，能不能提升 pAUC**，以及失敗的原因。
> 另外也測試了引入外部資料的特徵（族群發生率、膚色 ITA、部位別先驗、MILK10k 影像模型，見 §6）。
>
> 最後更新：2026-12-04

## 目錄
1. [方法與實驗設定](#1-方法與實驗設定)
2. [資料版本（重要）](#2-資料版本重要)
3. [結果：BDS ablation](#3-結果bds-ablation)
4. [良性異質性診斷](#4-良性異質性診斷)
5. [BDS 失敗原因診斷](#5-bds-失敗原因診斷)
6. [外部資料特徵：族群發生率、膚色 ITA、部位別先驗、MILK10k 影像模型](#6-外部資料特徵族群發生率膚色-ita部位別先驗milk10k-影像模型)
7. [結論與下一步](#7-結論與下一步)
8. [檔案索引](#8-檔案索引)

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
- 模型：CatBoost（GPU、2000 iterations、原方案 Optuna 參數），242 個特徵。Kaggle 提交是 CatBoost + LightGBM + XGBoost 的 rank 平均；三種模型與集成的 CV 見 §3.12。
- 指標：競賽 pAUC（TPR ≥ 0.8，範圍 0–0.2）。
- 比較：與 reference 在同一 (seed, fold) 上做 paired t-test，並報告勝率（45 folds 中贏的比例）。
- pAUC 一律是**逐 fold 計算再平均**，不是把 OOF 合併後算一次；兩種算法的比較見 §3.11。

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
在 `wb360-aligned-submission-fastall.ipynb`（WB360 `MODE = "original"`）上，把 CatBoost / LightGBM / XGBoost 每個 fold 的良性抽樣換成 BDS 或 §3.7 的修法；其餘（特徵、模型、seed、ensemble）不變。
- `notebooks/kaggle/wb360-bds-{A,B,C}.ipynb`：產生器 `make_wb360_bds_notebooks.py`，使用作者 EVA02 latent 的影像分群。
- `notebooks/kaggle/wb360-bds-{S,Btab,Bcap}.ipynb`：產生器 `make_wb360_bds_fixes.py`。Btab 的 tabular-only OOF 分數在 kernel 內計算（5-fold CatBoost，排除 `predictions_*`、`old_set_*`）。

CV 是本機單一 CatBoost 的結果（修法的數字來自 §3.7）；Kaggle 版是三種 GBDT 的 ensemble，兩者不能直接比較，只看排序是否一致。

| Notebook | 設定 | CV pAUC | Public LB | Private LB |
|---|---|---|---|---|
| wb360（baseline） | 原本的 `RandomUnderSampler` | 0.1825 | 0.18608 | 0.17284 |
| **wb360-bds-S** | 修法 2：機率抽樣（λ=0.5、α=3，不加權） | 0.1821 | **0.18629** | **0.17384** |
| wb360-bds-A | A：EVA cluster(k=10) 配額、cluster 內隨機 | 0.1815 | 0.18617 | 0.17269 |
| wb360-bds-C | C：EVA cluster(k=29)、γ=0、risk_frac=0.5、cap 2×、預算 2× | 0.1813 | 0.18568 | 0.17145 |
| wb360-bds-Btab | 修法 1：tabular-only OOF 分數排序，只挑最高 | 0.1800 | 0.18492 | 0.17135 |
| wb360-bds-Bcap | 修法 3：B + 病人上限 2.0 | 0.1753 | 0.18477 | 0.16864 |
| wb360-bds-B | B：只依影像 risk 挑最高 | 0.1727 | 0.18271 | 0.16887 |

C 有兩次提交（不同 kernel 版本）：0.18568 / 0.17145 與 0.18559 / 0.17154，差異可忽略，表中列 Version 4。

**LB 解讀**
- **排序和 CV 大致一致**：B 最差；Btab 比 B 高（Public +0.0022、Private +0.0025）；S 和 A 這類「接近隨機」的抽樣最好。這和 §3.7「往高風險傾斜越少越好」的結論相符。
- **Bcap 在 Private 上沒有幫助**（0.16864 vs B 0.16887），Public 上 +0.0021。CV 上的 +0.0027 在 Private LB 上沒有重現。
- **S 的 Private 最高，但很可能是雜訊**：比 baseline 只高 Public +0.0002、Private +0.0010。在 CV 上 S（0.1821）和 baseline / random 打平。
  - Public 和 Private 的排序互換（Public 最高的是 S 和 A，Private 上 A 卻低於 baseline），表示前四名之間的 LB 差距主要是隨機波動。
  - 不建議依 Private LB 選方法（等於對 test set 調參）。
- **§3.8 的 C 系修法沒有提交**：它們在 CV 上全部顯著輸給 `C_img_best` 和 S，一次 LB 分數也無法分辨它們的差異。
- **若還有提交額度**：同一設定只換 seed、多交 2–3 次（baseline 與 S），量出 LB 本身的波動，比再交新變體更有資訊量。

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

### 3.8 author 資料：以 C 為底的修法（`top-model.author-cfixes.ipynb`）

§3.7 的修法都是以 B（不分群）為底。這裡保留 `C_img_best` 的**影像 cluster 配額（29 群、γ=0）＋ 病人上限 2×**，只換每群配額內的挑選方式。seed 1–9（45 folds），結果寫入同一份 CSV。

| 設定 | 群內挑選 | 預算 | pAUC | vs random | p | vs C_img_best | p |
|---|---|---|---|---|---|---|---|
| `random` | — | 1× | 0.1824 | — | — | +0.0003 | — |
| `C_img_best` | 一半依影像 risk 取最高、一半隨機 | 2× | 0.1821 | −0.0003 | 0.20 | — | — |
| `C_soft_best` | 機率抽樣（同 S：p ∝ (1−λ)/n_c + λ·rank_c^α，群內 rank） | 2× | 0.1814 | −0.0010 | 1.8e-04 | −0.0007 | 7.1e-04 |
| `C_tab_best` | 一半依 `risk_tab` 取最高、一半隨機 | 2× | 0.1812 | −0.0012 | 2.1e-04 | −0.0009 | 4.8e-04 |
| `C_soft_tab_best` | 機率抽樣，分數用 `risk_tab` | 2× | 0.1807 | −0.0017 | 1.2e-05 | −0.0014 | 5.4e-06 |
| `C_soft_b1` | 機率抽樣 | 1× | 0.1804 | −0.0020 | 5.2e-07 | −0.0017 | 1.2e-07 |
| `C_tab_b1` | 一半依 `risk_tab` 取最高、一半隨機 | 1× | 0.1799 | −0.0026 | 1.9e-11 | −0.0022 | 3.2e-12 |

**解讀**
- **5 個 C 系修法全部顯著輸給 `C_img_best` 和 random**。把群內挑選換成機率抽樣或 tabular 分數都沒有幫助。
- **2× 預算一律比 1× 好**（`C_soft_best` vs `C_soft_b1` +0.0010；`C_tab_best` vs `C_tab_b1` +0.0013）。
- **加上 cluster 配額和病人上限反而讓機率抽樣變差**：同樣 1× 預算、同樣機率抽樣，`S_img`（不分群、無上限）0.1821，`C_soft_b1` 0.1804（−0.0017）。§3.7 中病人上限本身只造成約 −0.0003，所以主要原因推測是 γ=0「每群配額相同」讓小群被過度抽樣（未直接驗證）。一個 fold 的檢查中，`C_soft_best` 最小的抽樣機率只有平均值的 1.6%（S 是 50%），表示配額和上限把部分良性的機率壓到接近 0。

### 3.9 多指標比較（`top-model.author-metrics.ipynb`、`top-model.author-cfixes.ipynb`、`top-model.author-metrics-S.ipynb`）

除了 pAUC，另外逐 fold 計算 AUROC、Sensitivity@0.5、Specificity / NNT @ 80%·90% sensitivity（NNT = (TP+FP)/TP）、Patient top-15 sensitivity。seed 1–5 × 5 fold，與 baseline 同 fold 成對比較。

| 設定 | pAUC | AUROC | Sens@0.5 | Spec@80 | Spec@90 | NNT@80 | NNT@90 | PatTop15 |
|---|---|---|---|---|---|---|---|---|
| baseline_imblearn | 0.1820 | 0.9783 | 0.183 | 0.9749 | 0.9341 | 34.0 | 78.8 | 0.772 |
| random | 0.1822 | 0.9784 | 0.177 | 0.9752 | 0.9346 | 33.4 | 77.6 | 0.772 |
| S_img（= Kaggle `wb360-bds-S`） | 0.1815 | 0.9779 | 0.094* | 0.9752 | 0.9374 | 33.6 | 73.9 | 0.776 |
| A_img_k10 | 0.1825 | 0.9787 | 0.148* | 0.9747 | 0.9401 | 34.4 | 70.7 | 0.777 |
| B_risk_only | 0.1724* | 0.9683* | 0.070* | 0.9695 | 0.9226 | 41.0 | 90.9 | 0.773 |
| C_img | 0.1770* | 0.9732* | 0.074* | 0.9754 | 0.9303 | 33.4 | 82.4 | 0.773 |
| C_img_best | 0.1819 | 0.9782 | 0.069* | 0.9747 | 0.9376 | 34.5 | 73.9 | 0.775 |
| C_tab_best | 0.1811* | 0.9773* | 0.065* | 0.9735 | 0.9365 | 35.9 | 75.7 | 0.775 |
| C_tab_b1 | 0.1795* | 0.9754* | 0.065* | 0.9721 | 0.9252* | 38.0 | 88.5* | 0.768 |
| C_soft_best | 0.1813* | 0.9774* | 0.077* | 0.9741 | 0.9346 | 35.2 | 77.4 | 0.772 |
| C_soft_b1 | 0.1801* | 0.9761* | 0.085* | 0.9743 | 0.9344 | 35.2 | 77.6 | 0.780 |
| C_soft_tab_best | 0.1804* | 0.9765* | 0.073* | 0.9742 | 0.9268* | 35.0 | 87.0* | 0.774 |

\* 與 baseline 成對比較 p < 0.05。

S 的設定與 Kaggle 版相同（`SoftConfig('S_img', alpha=3.0, mix=0.5)`，不加權）。Kaggle 版本身是三種 GBDT 的 ensemble，沒有 test 標籤可以算這些指標，所以這裡是 author 流程上的單一 CatBoost。重跑的 pAUC 與 `ablation_benign_sampling_author.csv` 中 S_img 的同 seed / fold 結果一致（最大差 1.6e-5）。表中是 seed 1–5（0.1815）；§3.5 / §3.7 的 0.1821 是 seed 1–9。

**解讀**
- **pAUC 較差的方法，在其他指標上也沒有變好**。AUROC 和 pAUC 的方向完全一致。
- A 和 `C_img_best` 在 Spec@90 / NNT@90 有改善的趨勢（NNT@90 70.7、73.9 vs 78.8），但都不顯著（p = 0.13、0.17）。
- PatTop15 的差異都不顯著；最大的是 `C_soft_b1` +0.008（p = 0.067）。
- **S（Kaggle 提交中 Private LB 最高的設定）在所有排序指標上都和 baseline 打平**：pAUC −0.0005（p = 0.26）、AUROC −0.0004（p = 0.33）、Spec@90 +0.0033（p = 0.25）、NNT@90 73.9 vs 78.8（p = 0.17）、PatTop15 +0.004（p = 0.17）。方向和 A、`C_img_best` 一樣，高 sensitivity 端略好，但都不顯著。這也支持 §3.5 的判斷：S 在 Private LB 的 +0.0010 是雜訊。
- **Sens@0.5 在所有 BDS 設定都顯著下降**，但這是校準造成的：BDS 改變了訓練集的正負比例組成，模型輸出的機率尺度跟著改變，0.5 這個固定門檻的意義不同。看排序的指標（pAUC、AUROC、Spec@固定 sensitivity）才有可比性。

### 3.10 seed 間多樣化抽樣與集成評估（`top-model.author-dirichlet.ipynb`）

想法：最終提交是多個 seed 的集成。若每個 seed 刻意抽**不同區域**的良性，模型之間差異會變大，集成可能比 random 更好。
為了避免整群丟棄造成盲點，不做硬性丟棄，而是每個 (seed, fold) 給各組一個隨機權重 w_g ~ Gamma(a, 1)（即 Dirichlet 比例），良性被抽中的機率 ∝ w_g（總和 = random 的預算），Bernoulli 抽樣。a 越小，seed 之間的差異越大。

| 設定 | 分組 | a |
|---|---|---|
| `P_dir_a2` / `P_dir_a05` | 病人（patient_id） | 2 / 0.5 |
| `F_dir_a2` / `F_dir_a05` | GBDT 特徵空間分群：195 個數值特徵 → 標準化 → PCA(32) → MiniBatchKMeans(30) | 2 / 0.5 |

seed 1–9 × 5 fold，baseline / random 同時重跑並保存 OOF。**集成方式：每個 (seed, fold) 的驗證預測先各自轉成 rank，再對 9 個 seed 平均**。整個 seed 一起轉 rank 的話，5 個 fold 模型的分數尺度不同會互相干擾。差異檢定用病人層級 paired bootstrap（300 次）。

| 設定 | fold 平均 pAUC | 單一 seed pAUC | 9-seed 集成 pAUC | 集成增益 | vs baseline（p） | vs random（p） | seed 間 OOF 相關 |
|---|---|---|---|---|---|---|---|
| baseline_imblearn | 0.1825 | 0.1826 | **0.1838** | +0.0012 | — | +0.0000（0.97） | 0.916 |
| random | 0.1824 | 0.1825 | **0.1838** | +0.0013 | −0.0000（0.97） | — | 0.906 |
| P_dir_a2 | 0.1824 | 0.1824 | **0.1838** | +0.0014 | +0.0001（0.80） | +0.0001（0.77） | 0.903 |
| P_dir_a05 | 0.1820 | 0.1820 | 0.1835 | +0.0014 | −0.0003（0.22） | −0.0003（0.053） | 0.901 |
| F_dir_a2 | 0.1819 | 0.1819 | 0.1836 | +0.0017 | −0.0001（0.51） | −0.0001（0.55） | 0.895 |
| F_dir_a05 | 0.1807 | 0.1809 | 0.1832 | +0.0023 | −0.0006（0.053） | −0.0006（0.020） | 0.877 |

結果表：`data/artifacts/ablation_author_dirichlet_summary_foldrank.csv`（notebook §5）。

**解讀**
- **兩種分組都沒有贏過 baseline / random**。最好的 `P_dir_a2` 和 baseline 一樣（0.1838），權重差異越大（a=0.5）越差。
- **多樣性確實變大了，但被單一模型的損失抵消**：seed 間 OOF 相關從 0.916 降到最低 0.877，集成增益從 +0.0012 增加到 +0.0023；但單一模型同時掉了最多 0.0017，集成只能補回一半左右。
- **集成本身能帶來的增益很小**：baseline / random 的 9-seed 集成增益只有約 +0.0013，多樣化抽樣能利用的空間上限很低。
- **GBDT 特徵空間也沒有明顯的群結構**：silhouette 只有 0.042（影像 latent、tabular 分群也都很低，見 §4）。各群的惡性率從 0 到 9‰，差距很大，所以給群加權重等於間接改變良性的風險組成，這可能是 `F_dir` 掉得比較多的原因。
- **外部資料（ISIC archive、PAD-UFES-20、MILK10k 等）的評估**：外部資料沒有 GBDT 需要的 3D TBP 表格特徵，無法直接放進良性抽樣池；比較可行的用法是替 2024 良性預測病灶類型當作分組（2024 train 中 99.8% 的良性只標 "Benign"）。但病人分組和特徵空間分組都沒有效果，預期類型分組也很難有效，因此沒有實作。

### 3.11 Pooled OOF pAUC vs 逐 fold 平均（`top-model.author-pooled.ipynb`）

本文件其他 CV 數字都是**逐 fold 平均**：每個 (seed, fold) 各算一次 pAUC，再對 45 個值平均。這裡另外計算 **pooled OOF**，確認結論不受計算方式影響。S_img、C_soft_best、random 重跑 seed 1–9 × 5 fold 並保存 OOF（設定同 ablation csv）。baseline_imblearn 與 Dirichlet 的 OOF 取自 §3.10。

| 欄位 | 算法 |
|---|---|
| 逐 fold 平均 | 現行做法：45 個 (seed, fold) 的 pAUC 平均 |
| pooled | 同一個 seed 的 5 個 fold OOF 合併，算一次 pAUC；再對 9 個 seed 平均 |
| pooled（fold 內 rank） | 同上，但先把每個 fold 的預測轉成 fold 內 percentile rank，去掉 fold 模型之間的分數尺度差異 |
| seed 平均預測 | 每張影像的 9 個原始預測取平均，全部影像算一次 pAUC（不先轉 rank） |

| 設定 | 逐 fold 平均 | pooled（± seed 間 std） | pooled（fold 內 rank） | seed 平均預測 | pooled − random（p） | pooled 贏 random 的 seed 數 |
|---|---|---|---|---|---|---|
| baseline_imblearn | 0.1825 | **0.1798** ± 0.0023 | 0.1826 | **0.1830** | +0.0040（0.25） | 4/9 |
| random | 0.1824 | 0.1758 ± 0.0094 | 0.1825 | 0.1771 | — | — |
| P_dir_a2 | 0.1824 | 0.1766 ± 0.0095 | 0.1824 | 0.1750 | +0.0008（0.63） | 3/9 |
| S_img（= Kaggle `wb360-bds-S`） | 0.1821 | 0.1777 ± 0.0056 | 0.1821 | 0.1816 | +0.0019（0.44） | 4/9 |
| P_dir_a05 | 0.1820 | 0.1771 ± 0.0068 | 0.1820 | 0.1771 | +0.0013（0.49） | 4/9 |
| F_dir_a2 | 0.1819 | 0.1776 ± 0.0070 | 0.1819 | 0.1769 | +0.0019（0.29） | 3/9 |
| C_soft_best（= Kaggle `wb360-bds-Csoft`） | 0.1815 | 0.1746 ± 0.0105 | 0.1816 | 0.1697 | −0.0012（0.30） | 3/9 |
| F_dir_a05 | 0.1807 | 0.1741 ± 0.0102 | 0.1809 | 0.1735 | −0.0017（0.26） | 2/9 |

p 為與 random 同 seed 的 paired t-test（n = 9）。seed 1–5 的舊 OOF（`ablation_author_oof_preds.parquet`）結果相同：pooled 比逐 fold 低 0.002–0.012，B_risk_only 0.1724 → 0.1608、C_img 0.1770 → 0.1709，兩者在 pooled 下仍每個 seed 都輸 random；A / C_img_best / baseline / random 仍在 0.001 內。

**解讀**
- **pooled 一律比逐 fold 低，但排序能力沒有變差**：轉成 fold 內 rank 後再 pooled，所有設定都和逐 fold 平均相差 ≤ 0.0002。差距完全來自 5 個 fold 模型的分數尺度（calibration）不同，合在同一條 ROC 上互相干擾。
- **pooled 很不穩定，由少數 seed 決定**：seed 6 除了 baseline 以外全部大跌（random 0.1549、S 0.1644、C_soft 0.1479），random 在 seed 7 也掉到 0.1673。所以 random 在逐 fold 排第 2，pooled 卻排第 6；pooled 下沒有任何設定和 random 有顯著差異（p ≥ 0.25）。**主要指標維持逐 fold 平均**，pooled 只用來看分數尺度在 fold 間是否一致。
- **S**：逐 fold 略低於 random（−0.0004，p = 0.13），pooled 與 seed 平均預測則略高（+0.0019；0.1816 vs 0.1771），seed 間 std 也較小（0.0056 vs 0.0094）。都不顯著，與 §3.9 的結論一致：S ≈ random。
- **C_soft_best**：逐 fold 顯著輸 random（−0.0009，p = 0.0004），pooled（−0.0012）與 seed 平均預測（0.1697）也最差，兩種算法方向一致。
- **baseline_imblearn 在 pooled 下最穩定**（std 0.0023，其他 0.006–0.010）。推測（未驗證）：imblearn 路徑 5 個 fold 用同一個抽樣 random_state，其他設定每個 fold 的抽樣 seed 不同，fold 模型之間的分數尺度可能差更多。
- **與 §3.10 集成的關係**：§3.10 的 9-seed 集成先在每個 (seed, fold) 內轉 rank 再平均，random = 0.1838；這裡的 seed 平均預測直接平均原始分數，random 只有 0.1771。兩者的差距同樣是 fold 間分數尺度不同造成的，也說明 §3.10 先轉 rank 的做法是必要的。
- **重現性**：random、S_img 與 ablation csv 的逐 fold pAUC 一致（45 fold 中 42 個完全相同，其餘差 ≤ 5e-4，應為 GPU 非決定性）。C_soft_best 45 個 fold 都有小差異（平均 0.18154 vs 0.18137，|差| 平均 0.0009），原因未查明，可能是這次的影像 cluster 標籤與 §3.8 不完全相同；差異量不影響上述結論。

結果表：`data/artifacts/ablation_author_pooled_pauc.csv`（摘要）、`ablation_author_pooled_pauc_per_seed.csv`（每個 seed）。

### 3.12 三種 GBDT 與集成（`top-model.author-gbdt3.ipynb`）

其他 CV 都只用 CatBoost，但 Kaggle 提交是 CatBoost + LightGBM + XGBoost 的 rank 平均。這裡對主要比較組重跑 seed 1–9 × 5 fold：
- 每個 (seed, fold) 只抽樣一次，三種模型用**同一份**抽樣後的訓練資料。CatBoost 設定同 ablation csv；LightGBM / XGBoost 用 Kaggle notebook 的參數（`lgb_params` / `xgb_params`），random_state = seed，LightGBM 在本機用 CPU。
- 集成：同一 fold 內三個模型的驗證預測各轉 percentile rank 後平均（= Kaggle 的 `get_model_predictions` 再 /3）。
- 與 Kaggle 的差異：Kaggle 三種模型各用不同的 fold 切法（seed×10+17 / seed×10+88），訓練時對影像分數加 N(0, 0.1) 雜訊。這裡三種模型共用 fold、不加雜訊（與 CatBoost CV 相同），才能逐 fold 集成，只比較抽樣方法。

| 設定 | CatBoost | LightGBM | XGBoost | **集成** | 集成 − random（p） | 集成勝率 |
|---|---|---|---|---|---|---|
| baseline_imblearn | 0.1825 | 0.1812 | 0.1808 | 0.1822 | +0.0001（0.57） | 0.67 |
| random | 0.1824 | 0.1812 | 0.1804 | 0.1821 | — | — |
| A_img_k10 | 0.1825 | 0.1815 | 0.1804 | 0.1823 | +0.0002（0.32） | 0.53 |
| B_risk_only | 0.1726* | 0.1694* | 0.1678* | 0.1728* | −0.0094（< 0.001） | 0.02 |
| C_img_best | 0.1822 | 0.1805* | 0.1802 | 0.1820 | −0.0002（0.38） | 0.49 |
| S_img（= Kaggle `wb360-bds-S`） | 0.1821 | **0.1818** | 0.1803 | **0.1824** | +0.0003（0.22） | 0.51 |
| C_soft_best（= Kaggle `wb360-bds-Csoft`） | 0.1815* | 0.1785* | 0.1791* | 0.1808* | −0.0014（< 0.001） | 0.13 |

\* 與 random 同 (seed, fold) 成對比較 p < 0.05。

**解讀**
- **結論與只用 CatBoost 相同**：B、C_soft_best 在每一種模型和集成下都顯著輸 random；其他設定都在 random ± 0.001 內，只有 C_img_best 在 LightGBM 下顯著（−0.0007）。
- **集成沒有比 CatBoost 單模型好**：CV 用的 CatBoost（2000 iterations）最強，LightGBM 約低 0.001、XGBoost 約低 0.002，所以三者 rank 平均通常比 CatBoost 單模型略低（−0.0002 到 −0.0008），只有 S_img（+0.0004）和 B 略有增益。
- **S_img 的排名依模型而變**：CatBoost 排第 5，但 LightGBM（+0.0006，p = 0.08）和集成排第 1；集成的優勢來自 LightGBM。這和 S 在 Kaggle Private LB 最高的方向一致，但差距不顯著，仍在雜訊範圍內（§3.5）。
- **C_soft_best 在 LightGBM 下損失最大**（−0.0028，45 fold 只贏 1 個）。它的良性預算是 2 倍、正例數不變，200 iterations 的 LightGBM 可能比較吃虧。
- **各模型的排序大致一致**：7 個方法的 Spearman，CatBoost vs XGBoost 0.96、CatBoost vs 集成 0.61；後三名（C_img_best、C_soft_best、B）在每種模型下都一樣，變動的只有彼此差 ≤ 0.0004 的前四名。
- **重現性**：CatBoost 與 ablation csv 核對，baseline、random、A、B、S_img 重現（B 45 fold 全同，其餘 ≥ 40 fold 相同，差 ≤ 6e-4）。**C_img_best（44/45 fold）和 C_soft_best（45/45）幾乎每個 fold 都不同**，平均只差 0.0001–0.0002。兩者正是用 29 群 `cluster_img`（MiniBatchKMeans）的設定；A 用另外算的 k = 10 分群，可以重現。這支持 §3.11 的推測：這次的 29 群標籤與原本的不完全相同。差異量不影響結論。

結果表：`data/artifacts/ablation_author_gbdt3_per_fold.csv`（逐 fold，四種模型）、`ablation_author_gbdt3_summary.csv`（摘要、vs random / baseline）。

### 3.13 全部 author 抽樣設定的三模型集成多指標（`top-model.author-gbdt3.ipynb`、`top-model.author-gbdt3-more.ipynb`）

§3.9 的多指標和 §3.1–3.10 的 pAUC 都只用 CatBoost。這裡把 author 資料上所有抽樣設定（ablation csv 的 21 組 + §3.10 的 4 組 Dirichlet）改成 Kaggle 式三模型集成重跑，做法同 §3.12：seed 1–9 × 5 fold，每個 (seed, fold) 抽樣一次、CatBoost / LightGBM / XGBoost 共用；集成 = fold 內 rank 平均，排序類指標都用它。rank 沒有 0.5 門檻的意義，**集成的 Sens@0.5 改用三個模型機率的平均**。IPW 設定（`S_*_ipw*`）的樣本權重三個模型都用。指標定義同 §3.9（另存 Sens@Spec90 / 95）。預算設定：`random_b2` = random、良性預算 2×（同 `C_img_best`）；`random_b4` = 4×，超過每 fold 的良性數，等於全部良性；`C_img_best_b1` = `C_img_best` 改成 1× 預算。

| 設定 | 來源 | CatBoost pAUC | pAUC | AUROC | Sens@0.5 | Spec@80 | Spec@90 | NNT@80 | NNT@90 | PatTop15 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_imblearn |  | 0.1825 | 0.1822 | 0.9784 | 0.295 | 0.9747 | 0.9358 | 34.0 | 75.6 | 0.771 |
| random |  | 0.1824 | 0.1821 | 0.9783 | 0.289 | 0.9740 | 0.9363 | 35.1 | 74.9 | 0.771 |
| A_img_k10 | §3.1 | 0.1825 | 0.1823 | 0.9783 | 0.253\* | 0.9742 | 0.9364 | 34.8 | 75.1 | 0.772 |
| B_risk_only | §3.1 | 0.1726\* | 0.1728\* | 0.9688\* | 0.128\* | 0.9724\* | 0.9236\* | 37.0\* | 89.2\* | 0.763\* |
| C_img | §3.1 | 0.1772\* | 0.1778\* | 0.9740\* | 0.133\* | 0.9748 | 0.9306 | 34.1 | 82.5 | 0.772 |
| C_img_best | §3.1 | 0.1822 | 0.1820 | 0.9780\* | 0.140\* | 0.9745 | 0.9352 | 34.3 | 76.8 | 0.773 |
| B_cap | §3.7 | 0.1753\* | 0.1755\* | 0.9716\* | 0.128\* | 0.9740 | 0.9310 | 35.1 | 81.2 | 0.771 |
| B_tab | §3.7 | 0.1800\* | 0.1799\* | 0.9759\* | 0.124\* | 0.9719\* | 0.9243\* | 37.7\* | 89.4\* | 0.764\* |
| B_tab_cap | §3.7 | 0.1790\* | 0.1791\* | 0.9750\* | 0.128\* | 0.9714\* | 0.9217\* | 38.4\* | 92.4\* | 0.766 |
| S_img | §3.7（= Kaggle `wb360-bds-S`） | 0.1821 | 0.1824 | 0.9786 | 0.173\* | 0.9746 | 0.9393 | 34.3 | 71.5 | 0.775 |
| S_img_ipw | §3.7 | 0.1821 | 0.1818\* | 0.9780\* | 0.274\* | 0.9746 | 0.9365 | 34.0 | 74.8 | 0.771 |
| S_img_ipw_cap | §3.7 | 0.1818\* | 0.1819 | 0.9781 | 0.274\* | 0.9751 | 0.9370 | 33.4 | 74.5 | 0.771 |
| S_tab_ipw_cap | §3.7 | 0.1819\* | 0.1819\* | 0.9779\* | 0.270\* | 0.9741 | 0.9354 | 34.9 | 76.1 | 0.774 |
| C_tab_best | §3.8 | 0.1810\* | 0.1807\* | 0.9767\* | 0.141\* | 0.9737 | 0.9306\* | 35.5 | 81.7\* | 0.768 |
| C_tab_b1 | §3.8 | 0.1800\* | 0.1796\* | 0.9754\* | 0.130\* | 0.9707\* | 0.9258\* | 39.3\* | 87.7\* | 0.766 |
| C_soft_best | §3.8（= Kaggle `wb360-bds-Csoft`） | 0.1815\* | 0.1808\* | 0.9766\* | 0.158\* | 0.9732\* | 0.9296\* | 35.9 | 82.9\* | 0.766 |
| C_soft_b1 | §3.8 | 0.1803\* | 0.1808\* | 0.9767\* | 0.164\* | 0.9736 | 0.9327 | 35.6 | 79.4 | 0.776 |
| C_soft_tab_best | §3.8 | 0.1808\* | 0.1802\* | 0.9760\* | 0.149\* | 0.9731\* | 0.9270\* | 36.1\* | 86.0\* | 0.769 |
| random_b2 | 預算 2× | 0.1825 | 0.1819\* | 0.9779\* | 0.199\* | 0.9736 | 0.9352 | 35.5 | 76.4 | 0.766 |
| random_b4 | 預算 4×（全部良性） | 0.1825 | 0.1813\* | 0.9770\* | 0.145\* | 0.9721\* | 0.9338 | 37.4\* | 78.1 | 0.758\* |
| C_img_best_b1 | 預算 1× | 0.1815\* | 0.1818 | 0.9780 | 0.145\* | 0.9753 | 0.9354 | 33.3 | 75.9 | 0.779\* |
| P_dir_a2 | §3.10 | 0.1824 | 0.1820 | 0.9781 | 0.301 | 0.9747 | 0.9360 | 34.0 | 75.6 | 0.773 |
| P_dir_a05 | §3.10 | 0.1819 | 0.1817\* | 0.9777\* | 0.306 | 0.9735 | 0.9368 | 35.6\* | 74.5 | 0.771 |
| F_dir_a2 | §3.10 | 0.1819\* | 0.1817\* | 0.9776\* | 0.311\* | 0.9737 | 0.9360 | 35.3 | 75.6 | 0.763\* |
| F_dir_a05 | §3.10 | 0.1807\* | 0.1808\* | 0.9758\* | 0.348\* | 0.9710\* | 0.9284\* | 38.6\* | 84.5\* | 0.751\* |

\* 與 baseline_imblearn 同 (seed, fold) 成對比較 p < 0.05（45 fold）。CatBoost pAUC 欄為同一次重跑的 CatBoost 單模型，供對照。

**解讀**
- **集成下沒有任何設定在排序指標上顯著贏 baseline**：pAUC、Spec@90、NNT@90 都沒有顯著較好的設定，17 組 pAUC 顯著較差。S_img 的 pAUC、AUROC、Spec@90、NNT@90 仍是最好（NNT@90 71.5 vs 75.6），但都不顯著。
- **唯一的顯著改善**是 `C_img_best_b1` 的 PatTop15（+0.008，vs random p = 0.013），但它的 pAUC（−0.0004）和 NNT 都沒有變好；24 組 × 8 個指標下出現幾個 p < 0.05 是預期內的，不視為真正的增益。
- **排名大致和只用 CatBoost 一樣，例外是加大良性預算**：`random_b2` / `random_b4` 在 CatBoost 下和 baseline 打平（0.1825），集成下卻顯著較差（0.1819，p = 0.04；0.1813，p = 0.0001）。原因是 LightGBM 從 1× 的 0.1812 掉到 4× 的 0.1775：Kaggle 的 LightGBM / XGBoost 參數（`scale_pos_weight`、200 iterations）固定，是在 1× 的良性比例下調的。2× 預算的設定（`C_*_best` 等）在集成下也都比 CatBoost 單模型差一些（與 §3.12 的 C_soft_best 一致）。
- **IPW 在集成下比 S_img 略差**（`S_img_ipw` −0.0006，p vs baseline = 0.046）。它的 Sens@0.5 較高（0.27 vs 0.17）只是機率尺度回到 baseline 附近，排序並沒有變好。
- **Sens@0.5 仍反映校準**：所有改變良性組成的設定都顯著改變 Sens@0.5；Dirichlet（`F_dir`）甚至「顯著較高」，但排序指標全部顯著較差。
- **重現性**：CatBoost 逐 fold pAUC 與原結果核對，15 組重現（平均相同或差 ≤ 4e-5，不同的 fold 為 GPU 非決定性的量級）。用 29 群 `cluster_img` 的 `C_img_best_b1`、`C_soft_b1`、`C_soft_tab_best`、`C_tab_b1`、`C_tab_best` 大多數 fold 不同，平均差 ≤ 0.0003（同 §3.11–3.12 的情況），不影響結論。

結果表：`data/artifacts/ablation_author_gbdt3_metrics_summary.csv`（`model` = cb / lgb / xgb / ens；mean、vs baseline / random / S_img 的差值、p、勝率）、逐 fold `ablation_author_gbdt3_metrics_per_fold.csv`（`tools/gbdt3_metrics.py`）。

### 3.14 手機篩檢情境：25 項重建特徵 / 無 WB360 下的 M3（S_img）vs random（`tools/build_phone_m3.py`）

問題：M3（S_img）的抽樣機率來自影像模型（EdgeNeXt、EVA02 的 OOF 平均），不需要 WB360。在拿不到真實 3D-TBP 尺寸與座標的手機情境下，套用 M3 是否仍有改善？

設定：重現組員 Kaggle 基底 `wb360-reproduce-frozen.ipynb` 的 tabular 訓練（`DROP_ATTRIBUTION=True`、`USE_MILK=False`；特徵工程、`columns_to_drop`、三種 GBDT 參數、seed 規則與影像分數加噪同 `tools/build_wb360_feature_importance.py`），只換 WB360 MODE 與抽樣：
- `pred_wb360`：25 項無尺度 WB360 欄位改用 Stage-1 `edgenext_spatial_v4` 由影像預測（train 用其 OOF，`wb360-reg-models-v4/oof_pred_wb360.parquet`），尺寸 / 3D 座標 / 位置相關特徵全部移除（113 個特徵）。
- `no_wb360`：所有依賴 WB360 的特徵都移除（22 個特徵）。
- random = 原本的 `RandomOverSampler(0.003)` + `RandomUnderSampler(0.01)`；S = Kaggle `wb360-bds-S` 的 `SoftConfig('S_img', alpha=3.0, mix=0.5)`（不加權）。

seed 1–9 × 5 fold；三個模型各自的 split 同 notebook（cb = s、lgb = 10s+17、xgb = 10s+88），集成 = CatBoost 的 fold 上三模型 OOF（同 seed 序號）的 fold 內 rank 平均。同一 MODE 下 random 與 S 的 split 相同，逐 (seed, fold) 配對 t 檢定（45 fold）。指標定義同 §3.9。

| WB360 設定 | 抽樣 | 集成 pAUC | AUROC | Spec@80 | Spec@90 | NNT@80 | NNT@90 | PatTop15 | CatBoost pAUC | CatBoost NNT@90 |
|---|---|---|---|---|---|---|---|---|---|---|
| 25 項重建特徵 | random | 0.1739 | 0.9684 | 0.9652 | 0.9102 | 46.0 | 105.3 | 0.728 | 0.1731 | 109.7 |
| 25 項重建特徵 | S_img | 0.1737 | 0.9683 | 0.9651 | 0.9074 | 46.1 | 108.4 | 0.725 | 0.1718\* | 110.2 |
| 無 WB360 | random | 0.1698 | 0.9611 | 0.9502 | 0.8872 | 65.8 | 132.6 | 0.640 | 0.1694 | 135.4 |
| 無 WB360 | S_img | 0.1701 | 0.9614 | 0.9506 | 0.8869 | 65.3 | 133.2 | 0.636 | 0.1692 | 134.8 |
| 完整特徵（§3.13，參考） | baseline_imblearn | 0.1822 | 0.9784 | 0.9747 | 0.9358 | 34.0 | 75.6 | 0.771 | 0.1825 | — |
| 完整特徵（§3.13，參考） | S_img | 0.1824 | 0.9786 | 0.9746 | 0.9393 | 34.3 | 71.5 | 0.775 | 0.1821 | — |

\* S vs random 配對 p < 0.05。完整特徵兩列是 §3.13 的 author pipeline（保留 `attribution`），只作方向參考，不和上面四列逐 fold 配對。

S − random（集成；括號為 p、S 較好的 fold 比例）：
- 25 項重建特徵：pAUC −0.0002（0.55，44%）、NNT@80 +0.2（0.88）、NNT@90 +3.1（0.31，51%）、Spec@90 −0.0028（0.27）。
- 無 WB360：pAUC +0.0003（0.23，58%）、NNT@80 −0.5（0.70）、NNT@90 +0.6（0.84，33%）。

**解讀**
- **兩種手機設定下，M3 都沒有帶來 pAUC 或 NNT 的改善**：集成的所有排序指標都和 random 打平（p ≥ 0.23）。25 項重建特徵時 NNT@90 甚至往壞的方向（105 → 108，不顯著）。
- **單模型下 M3 有時顯著較差**：25 項重建特徵時 CatBoost pAUC −0.0014（p = 0.02，S 只贏 24% fold）、XGBoost −0.0011（p = 0.02）；無 WB360 時 XGBoost −0.0012（p = 0.02）。LightGBM 兩種設定都打平。和 §3.12 一樣，集成把單模型的差異抹平。
- **完整特徵下 M3 本來就只是和 random 打平**（§3.13），所以「與完整特徵相近的改善」並不存在；手機情境下的結果和完整特徵一致：M3 ≈ random。
- **NNT 的差異來自特徵，不是抽樣**：NNT@90 完整特徵約 75、25 項重建特徵約 105、無 WB360 約 133。25 項重建特徵大約補回移除 WB360 損失的三分之一（pAUC 0.170 → 0.174，完整 0.182）；換抽樣方式在三種設定下都沒有可測量的效果。
- **原因**：M3 的 risk 只依影像 OOF，與 WB360 無關，三種設定下抽到的良性分布相同；而 §3.7 已顯示往高 risk 傾斜沒有可利用的空間（傾斜越少越接近 random）。缺少 WB360 時 GBDT 更依賴影像分數，但這也沒有讓 M3 的抽樣變得有用。

結果：`data/artifacts/phone_m3/cv_fold_metrics.csv`（逐 (setting, model, seed, fold) 的指標）、`summary.csv`（S vs random 的差值、p、勝率；`tools/phone_m3_compare.py`）；OOF `oof_{mode}_{random,S}.parquet` 未納入 repo。

**保留醫院欄位（`DROP_ATTRIBUTION=False`）**：組員的 `wb360-bds-S.ipynb` 改成保留 `attribution`（醫院 one-hot，+7 個特徵）後，以同一流程重跑（`build_phone_m3.py --keep-attribution`）。這次四種 WB360 設定（完整特徵 `original`、真實 25 欄 `real_subset`、25 項重建特徵、無 WB360）都跑了 random 與 S_img，全部在同一個本地 pipeline 內逐 fold 配對；`real_subset|random` 同時是 §3.15 的對照。

| WB360 設定 | 抽樣 | 集成 pAUC | AUROC | Spec@90 | NNT@80 | NNT@90 | PatTop15 | CatBoost pAUC | 不保留醫院時的集成 pAUC / NNT@90 |
|---|---|---|---|---|---|---|---|---|---|
| 完整特徵 | random | 0.1821 | 0.9784 | 0.9362 | 33.3 | 75.1 | 0.774 | 0.1818 | —（§3.13 author：0.1822 / 75.6） |
| 完整特徵 | S_img | 0.1825 | 0.9788 | 0.9371 | 33.5 | 74.2 | 0.778 | 0.1817 | —（§3.13 author：0.1824 / 71.5） |
| 真實 25 欄 | random | 0.1775 | 0.9732 | 0.9277 | 39.1 | 85.0 | 0.768 | 0.1769 | 0.1762 / 92.6 |
| 真實 25 欄 | S_img | 0.1779 | 0.9736 | 0.9274 | 39.5 | 85.7 | 0.761 | 0.1767 | — |
| 25 項重建特徵 | random | 0.1757 | 0.9706 | 0.9175 | 42.9 | 96.6 | 0.727 | 0.1747 | 0.1739 / 105.3 |
| 25 項重建特徵 | S_img | 0.1757 | 0.9706 | 0.9146 | 41.8 | 100.1 | 0.723 | 0.1743 | 0.1737 / 108.4 |
| 無 WB360 | random | 0.1717 | 0.9639 | 0.8940 | 59.4 | 124.8 | 0.642 | 0.1714 | 0.1698 / 132.6 |
| 無 WB360 | S_img | 0.1721 | 0.9644 | 0.8950 | 57.5 | 123.7 | 0.639 | 0.1709 | 0.1701 / 133.2 |

完整特徵本來就保留 `attribution`（`original` 不移除任何欄位），所以沒有「不保留醫院」的本地版本；最後一欄列 §3.13 的 author pipeline 數字作參考。本地 random 0.1821 與 §3.13 的 0.1822 一致，確認本地 pipeline 重現了 author 結果。

S − random（集成；括號為 p、S 較好的 fold 比例）：
- 完整特徵：pAUC +0.0004（p = 0.12，56%）、NNT@80 +0.2（0.83）、NNT@90 −1.0（0.65）、PatTop15 +0.004（0.36）。
- 真實 25 欄：pAUC +0.0003（0.23，58%）、NNT@80 +0.4（0.57）、NNT@90 +0.7（0.80）、PatTop15 −0.007（0.13）。
- 25 項重建特徵：pAUC −0.0000（0.87，51%）、NNT@80 −1.2（0.23）、NNT@90 +3.5（0.16）、PatTop15 −0.004（0.31）。
- 無 WB360：pAUC +0.0004（0.10，62%）、NNT@80 −2.0（0.14）、NNT@90 −1.0（0.66）。
- 單模型：四種設定 × 三個模型中，只有 25 項重建特徵下的 XGBoost 顯著（較差：pAUC −0.0019，p = 0.001）；CatBoost 在重建特徵下不再顯著（−0.0005，p = 0.37，不保留醫院時 −0.0014，p = 0.02）；沒有任何單模型顯著較好。

**解讀**
- **四種設定下 M3 都和 random 打平**：集成 pAUC 差異都在 −0.0000 到 +0.0004（p ≥ 0.10），NNT 也沒有一致的方向。完整特徵下 S_img 的 +0.0004 和 §3.13 的 author 結果（+0.0002）相同，都不顯著。所以「手機情境能否保有完整特徵下的 M3 改善」的前提不成立：完整特徵下本來就沒有可測量的改善。
- **醫院欄位讓三種手機設定的集成 pAUC 一致提高約 0.0015–0.002、NNT@90 下降約 8**，但 M3 vs random 的結論不變。
- **特徵才是差異來源**：集成 pAUC 完整 0.1821 > 真實 25 欄 0.1775 > 重建 0.1757 > 無 WB360 0.1717；NNT@90 75 → 85 → 97 → 125。以無 WB360 → 完整特徵的差距為 100%，真實 25 欄補回 56%、重建特徵補回 38%；重建特徵補回了真實 25 欄增益的 69%（不保留醫院時 64%）。

結果：`data/artifacts/phone_m3_attr/cv_fold_metrics.csv`、`summary.csv`（`tools/phone_m3_compare.py --attr`）；`data/artifacts/phone_m3/cv_fold_metrics.csv` 也補上不保留醫院的 `real_subset|random`。

### 3.15 重建特徵下掉出病人前 15 名的惡性病灶（`tools/phone_top15_drop.py`、`tools/plot_phone_top15.py`）

問題：重建特徵找回了大部分 pAUC，但每位病人只看風險最高的 15 個病灶時，敏感度（PatTop15）仍明顯下降。哪些惡性病灶在改用重建特徵後掉出前 15？

設定：比較 §3.14 的 `real_subset` 與 `pred_wb360`（皆 random 抽樣；同一套特徵欄位、模型與 split，只差 25 個 WB360 欄位是真實值還是 Stage-1 `edgenext_spatial_v4` 的 OOF 預測）。每個 seed 的集成分數 = cb / lgb / xgb OOF 各自 pct-rank 後平均，在病人內排序取前 15。惡性病灶依 9 個 seed 中進入前 15 的比例分類：`stable_in`（真實 ≥ 5/9、重建 ≥ 5/9）、`dropped`（真實 ≥ 5/9、重建 ≤ 4/9）、`gained`（反之）、`stable_out`。重建誤差 e = (預測 − 真實) / SD(真實)。drop rate = dropped / (dropped + stable_in)。

| | 保留醫院欄位 | 不保留醫院欄位 |
|---|---|---|
| PatTop15（集成，逐 fold 平均）真實 → 重建 | 76.8% → 72.7% | 77.2% → 72.8% |
| 惡性病灶（n = 393）stable_in / dropped / gained / stable_out | 274 / 31 / 8 / 80 | 277 / 26 / 11 / 79 |
| 每個 seed 少抓的惡性病灶 | 16.4（4.2%） | 17.3（4.4%） |
| drop rate：前胸腹 / 上肢 / 頭頸 / 背 / 下肢 | 17% / 18% / 8% / 6% / 5% | 15% / 14% / 6% / 6% / 3% |
| drop rate：SCC / BCC / 黑色素瘤 | 15% / 12% / 6% | 15% / 10% / 4% |
| 長徑中位數 dropped vs stable_in（Mann–Whitney p） | 3.9 vs 5.5 mm（0.050） | 3.3 vs 5.4 mm（0.016） |
| 病人病灶數中位數 dropped vs stable_in（p） | 793 vs 415（0.0001） | 770 vs 420（0.002） |
| drop rate：病灶數 ≥ 1000 的病人 | 26%（12/46） | 22%（10/46） |
| 醫院 drop rate 最高 | Frazer 17%（11/63） | Frazer 18%（11/62） |
| 誤差顯著較大的特徵（Bonferroni，p < 0.002） | `norm_color`（p < 0.001）、`radial_color_std_max`（ratio 1.54，p = 0.002） | `norm_color`（p = 0.001） |

兩個版本的 dropped 名單高度重疊：不保留醫院的 26 個中有 25 個在保留醫院時也掉出。本地 frozen 基底的 PatTop15 數值和題目引用的 75.4% → 71.7%（Kaggle 版 pipeline）不同，但下降幅度相近（約 4 個百分點）。

**解讀**
- **掉出的是「小、偏前胸腹與上肢、屬於病灶很多的病人」的 BCC / SCC**：典型例子是 1–2 mm 的 BCC / 原位 SCC，真實特徵下排病人內第 1–2 名，重建後掉到第 40–120 名。黑色素瘤較少掉出（6%）。
- **形狀特徵最難重建**：4 個形狀特徵（`eccentricity`、`area_perim_ratio`、`norm_border`、`symm_2axis`）在惡性病灶上的 R² 只有 0.42–0.61（顏色 / 亮度特徵多在 0.85 以上）。dropped 病灶的形狀誤差是 stable_in 的 1.35–1.46 倍，且方向一致偏正（例如 `eccentricity` 平均 +0.50 SD vs +0.13、`area_perim_ratio` +0.56 vs +0.12）：重建把小病灶預測得比較「不規則」，病人內百分位被往上推，失去和周圍良性的差異。個別差異因樣本少（31 個）未達 Bonferroni。
- **顏色變異特徵是另一個來源**：`norm_color`、`radial_color_std_max`（保留醫院時兩者都 Bonferroni 顯著）在 dropped 病灶上誤差較大且偏負，重建低估了惡性病灶的顏色不均。
- **病人病灶數多時影響最大**：病灶 ≥ 1000 的病人 drop rate 約 22–26%，因為前 15 名的競爭者多，小幅的分數變動就足以擠出去。
- **醫院欄位不改變這個模式**：整體位準略升，dropped 名單幾乎相同。

圖（`data/artifacts/phone_top15{,_attr}/`）：`fig1_rank_shift.png`（每個惡性病灶在病人內的名次，真實 vs 重建）、`fig2_drop_rate.png`（依部位、診斷、大小、病人病灶數的 drop rate）、`fig3_feature_error.png`（25 個特徵在惡性病灶上的 R²，以及 dropped vs stable_in 的平均絕對誤差）。表：`lesion_top15.csv`（全部惡性病灶的分類、名次、部位、大小、25 欄誤差）、`dropped_malignant.csv`（掉出名單與誤差最大的 3 個特徵）、`feature_error_compare.csv`、`patTop15_per_seed.csv`。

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

## 6. 外部資料特徵：族群發生率、膚色 ITA、部位別先驗、MILK10k 影像模型
來源：`notebooks/top-model.author-external.ipynb`（產生器 `tools/build_author_external.py`，特徵在 `tools/external_features.py`）；描述圖 `data/artifacts/author_external_desc.png`

`attribution`（醫院）是唯一能直接連到外部資料的欄位，但 train 只有 7 家醫院，任何醫院層級的外部特徵最多只有 7 種值。公開的 `test-metadata.csv` 範例中還出現了 train 沒有的 **FNQH Cairns**，因此要另外檢查特徵能不能泛化到沒看過的醫院。

### 6.1 特徵
| 特徵 | 來源 / 公式 | 說明 |
|---|---|---|
| `inc_rate` | IARC CI5-XII（2013–2017）[^ci5] | 醫院對應的癌症登記處 × 性別 × 年齡的黑色素瘤發生率（log10，每 10 萬人年）；`age_approx` 在相鄰兩個 5 歲組之間內插，性別缺失時用兩性合計 |
| `inc_registry` | 同上 | 登記處的年齡標準化發生率（Segi 世界標準人口）→ 每家醫院一個常數，當作「醫院層級外部特徵」的對照 |
| `ita_ext`、`ita_patient_med`、`ita_patient_hrank`、`ita_patient_dev` | ITA = arctan((Lext − 50) / Bext)（Chardon 1991） | 病灶周圍皮膚的 ITA、病人中位數、病人在**院內**的百分位、病灶相對病人中位數的偏差 |

醫院 → 登記處：MSK → New York State；Hospital Clínic Barcelona → Girona + Tarragona（Catalonia）；Basel → Basel；Frazer → Queensland；ACEMID MIA → NSW/ACT；ViDIR → Austria；FNQH Cairns → Queensland。CI5-XII 沒有希臘，**Athens 用 Cyprus + 南義大利登記處當代理值**。整理後的發生率表：`data/external/ci5_xii_melanoma_rates.csv`。

[^ci5]: Bray F, et al. (eds). *Cancer Incidence in Five Continents, Vol. XII*. IARC 2023. https://ci5.iarc.who.int/ci5-xii/download

### 6.2 描述性分析
| 特徵 | 病灶層級 AUC（整體 / 院內） | 病人層級 AUC（整體 / 院內） |
|---|---|---|
| `age_approx` | 0.570 / 0.557 | 0.706 / 0.698 |
| `inc_rate` | 0.617 / 0.561 | 0.657 / 0.698 |
| `inc_registry` | 0.603 / 0.500 | 0.508 / 0.500 |
| `ita_patient_med` | 0.586 / 0.530 | 0.455 / 0.440 |
| `ita_patient_hrank` | 0.515 / 0.530 | 0.441 / 0.440 |
| `ita_patient_dev` | 0.417 / 0.412 | — |

院內 AUC = 各醫院 AUC 以陽性數加權平均；病人層級 = 病人是否有任何惡性病灶。

- **院內 `inc_rate` 幾乎就是年齡**：院內 Spearman(inc_rate, age) = 0.84–0.997，病人層級院內 AUC 與年齡相同（0.698）。整體 AUC 較高只是混入了醫院間陽性率的差異。
- **醫院層級發生率和「每張影像」的陽性率相關，但和「每位病人」的陽性率無關**：7 家醫院 Spearman(ASR, 病灶陽性率) = 0.86、(ASR, 病人陽性率) = 0.00。病灶陽性率還受每位病人拍幾張影響（284–843 張/人）。
- **ITA 量到的主要是各醫院 Vectra 的色彩校正差異**：周圍皮膚 ITA 中位數 MSK +22.8、Queensland +6.8、NSW −11.5、Austria −10.6、Barcelona −14.7。照文獻閾值，歐洲與 NSW 病人會被分成「棕色皮膚」，所以 Fitzpatrick 分級不能直接用。院內百分位修掉了這個偏移，但病人層級 AUC 只有 0.44（方向與「淺膚色風險較高」相反）。病灶層級 `ita_ext` 和既有的 `tbp_lv_Lext` 相關 0.995，而 `tbp_lv_Lext_patient_norm` 已經是特徵。

### 6.3 模型 ablation
模型、抽樣與 `baseline_imblearn` 完全相同，只加特徵；重跑的 base = 0.1825，與原 csv 的 `baseline_imblearn` 一致。
兩種驗證：**標準 CV**（author folds，seed 1–9 × 5）與 **LOHO**（leave-one-hospital-out，seed 1–3 × 7 家）。LOHO 的 **pooled** = 把 7 家留出時的預測串起來算一個 pAUC，需要跨醫院的分數可比，最接近多家醫院混合的 hidden test。

| 設定 | 標準 CV pAUC | Δ vs base（p） | LOHO 各院加權平均 Δ | LOHO pooled pAUC | Δ pooled（± SE） |
|---|---|---|---|---|---|
| base | 0.1825 | — | — | 0.1716 | — |
| +inc_rate | 0.1825 | −0.0000（0.98） | −0.0001 | 0.1687 | −0.0029 ± 0.0023 |
| +inc_registry | 0.1827 | +0.0002（0.24） | −0.0001 | **0.1559** | **−0.0157 ± 0.0079** |
| +ita | 0.1825 | −0.0000（0.91） | −0.0003 | 0.1667 | −0.0049 ± 0.0048 |
| +inc_rate+ita | 0.1827 | +0.0002（0.37） | −0.0001 | 0.1688 | −0.0028 ± 0.0043 |

結果表：`data/artifacts/ablation_author_external_summary.csv`、逐院 `ablation_author_external_loho_per_hospital.csv`、逐 fold `ablation_author_external.csv`。

**解讀**
- **標準 CV 完全持平**，AUROC 也一樣（0.9788–0.9790）。
- **LOHO 單看各醫院內部的排序也持平**（加權平均 Δ ≤ 0.0003），**但 pooled 全部變差**，醫院層級的 `inc_registry` 最明顯（−0.0157）。模型把這個常數學成「整家醫院的分數平移」：不影響院內排序，但醫院混在一起時排序就亂了。只有 7 個點，沒辦法用連續的醫院特徵外推到沒看過的醫院。
- **新特徵只是取代了既有特徵**：`inc_rate` 的重要度排第 27，`age_approx` 掉到第 183；`ita_patient_hrank` 排第 21，但都沒有帶來增益。
- 注意：author 流程用驗證 fold 做 early stopping，絕對分數偏高，但對各設定相同；LOHO 只有 3 個 seed，Athens（6 個陽性）、Basel（13 個）的單院數字雜訊很大。

**S_img 抽樣 + 三模型集成（`top-model.author-ext-soft.ipynb`）**：上表都是 baseline_imblearn + CatBoost。另外用 S_img 抽樣（= Kaggle `wb360-bds-S`）加外部特徵，以 §3.12 的三模型集成重跑標準 CV（seed 1–9 × 5，只看 pAUC）。抽樣只依列、risk 與 seed 決定，和 §3.12 的 S_img 是同一份訓練列，可逐 fold 配對。

| 設定（集成） | pAUC | Δ vs S_img（p） | 勝率 vs S_img | Δ vs baseline_imblearn（p） |
|---|---|---|---|---|
| S_img | 0.1824 | — | — | +0.0002（0.48） |
| S_img + inc_rate | 0.1823 | −0.0001（0.50） | 0.51 | +0.0000（0.86） |
| S_img + ita | 0.1823 | −0.0001（0.46） | 0.53 | +0.0000（0.82） |
| S_img + inc_rate + ita | 0.1824 | −0.0000（0.85） | 0.51 | +0.0001（0.57） |

換成 S_img 抽樣與三模型集成，外部特徵一樣持平。OOF：`data/artifacts/ablation_author_ext_soft_oof.parquet`；pAUC 也在 `ablation_author_gbdt3_metrics_summary.csv`（只有 pAUC 列）。

**小結**：族群發生率和 ITA 這兩類外部知識，對這個 pipeline 都沒有幫助；醫院層級的外部特徵在跨醫院情境下反而有害。

### 6.4 部位別先驗（黑色素瘤、BCC、SCC）
來源：`notebooks/top-model.author-site.ipynb`（產生器 `tools/build_author_site.py`，特徵在 `tools/site_features.py`）

**CI5-XII detailed 的 BCC/SCC 不能用**：C44 雖有 SCC（141）、BCC（142）分項，但對應的登記處大多沒登錄角質細胞癌：New York State 的 SCC 0 例、BCC 36 例，Queensland 的 BCC 1 例，NSW/ACT 的 C44 只有 77 例，Austria 的 C44 為 0；Basel 只有 SCC（BCC = 0）。只有 Catalonia 與南義大利完整，但 train 的 236 個 BCC/SCC 陽性中只有 30 個（Barcelona）落在這些登記處。全資料庫中，C44 有病例的登記處裡有 91 個 BCC = 0、219 個 SCC = 0，表示「0」多半是「沒登錄」。黑色素瘤則有 C43.0–C43.7 部位分項，8 個登記處都完整（未指明部位占 4–26%，Austria 最高）。

| 特徵 | 來源 | 說明 |
|---|---|---|
| `mel_rtd_fine` | UTHSC 2024[^uthsc] Table 1 病例數＋Table 4 %BSA | 黑色素瘤的相對腫瘤密度 RTD =（部位病例 %）/（部位體表面積 %），性別 × 細部位（`tbp_lv_location`，去掉左右） |
| `mel_rtd_ci5`、`mel_site_inc` | CI5-XII detailed（C43.0–C43.7），C43.8/C43.9 依比例分攤 | 登記處 × 性別 × 年齡內的部位占比 / %BSA；`mel_site_inc` 為 log10（部位別發生率 / %BSA），含登記處層級 |
| `mel_rr_lesion`、`pat_site_share` | CI5 部位占比＋病人自己的病灶分布 | log2（族群部位占比 / 病人在該部位的病灶占比）：用病人自己的 TBP 病灶分布取代族群 BSA 當分母 |
| `kc_rtd_bcc`、`kc_rtd_scc` | Subramaniam 2017[^qskin] Table 1 | BCC / SCC 的 RTD × 細部位（上臂/前臂+手、大腿/小腿+足、胸腹、背臀），Lund–Browder %BSA |
| `kc_rtd_*_age`、`kc_rtd_*_sex` | 同上 Table 2、補充資料 eTable 2 | 依年齡（40–54 / 55–69 歲，47–62 歲間線性內插）或性別分層的 RTD |

整理後的表：`data/external/ci5_xii_melanoma_site_rates.csv`、`melanoma_rtd_uthsc2024.csv`、`kc_rtd_subramaniam2017.csv`。細部位合併回四大區域後，與論文的大區域 RTD 一致（例：上肢 BCC 0.72 / SCC 1.84）。

**用哪一國的 BCC/SCC 資料**：比較了 Queensland（Subramaniam 2017）、Vaud（Franceschi 1996[^vaud]）、Saarland（Stang 2003[^saar]）三個來源。歐洲兩個登記處約 3/4 的 BCC/SCC 在臉上，但 ISIC 的 BCC 只有 22% 在頭頸部，SCC 只有 38%，因為各醫院 TBP 病灶中頭頸部只占 2.5–3.7%。用各來源的部位比例去解釋 ISIC 陽性的部位分布，對數概似（每例）以 Queensland 最好：BCC −1.35（Vaud −1.88、Saarland −1.94），SCC −1.50（−1.72、−1.67）。Queensland 也是唯一有細部位、病理確認、且有年齡與性別分層的來源。歐洲醫院的 BCC/SCC 陽性太少（Barcelona 30、Vienna 9、Basel 2），沒辦法驗證「依醫院選來源」，所以四家都用 Queensland。

**描述性分析**（單變量 AUC，各惡性類型 vs 全部良性）：`kc_rtd_scc` 對 SCC 0.785、`kc_rtd_bcc` 對 BCC 0.621、`mel_rtd_fine` 對黑色素瘤 0.582；院內 AUC 與整體相近（約 0.59–0.62），訊號來自部位而非醫院。依性別分層沒有更好（SCC 0.778、BCC 0.608）。

**模型 ablation**（設定同 §6.3；`base_rerun` 在本 notebook 重跑 base，與沿用的 base 快取最大差 7e-5）：

| 設定 | 標準 CV pAUC | Δ vs base（p） | LOHO 各院加權平均 Δ | LOHO pooled pAUC | Δ pooled（± SE） |
|---|---|---|---|---|---|
| base | 0.1825 | — | — | 0.1716 | — |
| +rtd_fine | 0.1826 | +0.0001（0.52） | −0.0003 | 0.1675 | −0.0041 ± 0.0017 |
| +rtd_ci5 | 0.1825 | −0.0000（0.78） | +0.0003 | 0.1630 | −0.0086 ± 0.0049 |
| +site_inc | 0.1826 | +0.0000（0.84） | −0.0007 | 0.1675 | −0.0041 ± 0.0004 |
| +rr_lesion | 0.1825 | +0.0000（0.93） | +0.0006 | 0.1677 | −0.0039 ± 0.0041 |
| +rtd_kc | 0.1826 | +0.0001（0.51） | −0.0004 | 0.1694 | −0.0022 ± 0.0031 |
| +rtd_kc_age | 0.1825 | −0.0000（0.81） | −0.0002 | 0.1634 | −0.0082 ± 0.0016 |
| +rtd_kc_sex | 0.1825 | −0.0000（0.79） | −0.0001 | 0.1642 | −0.0074 ± 0.0052 |
| +rtd_all（mel_rtd_fine + kc_rtd_*_sex） | 0.1825 | −0.0000（0.96） | −0.0002 | 0.1675 | −0.0041 ± 0.0003 |
| 安慰劑 `placebo_noise`（純隨機數） | 0.1825 | +0.0000（0.95） | −0.0002 | 0.1703 | −0.0013 ± 0.0014 |
| 安慰劑 `placebo_site`（每個性別 × 細部位一個隨機常數） | 0.1826 | +0.0000（0.80） | +0.0002 | 0.1641 | −0.0075 ± 0.0037 |

結果表：`data/artifacts/ablation_author_site_summary.csv`、`ablation_author_site_loho_per_hospital.csv`、`ablation_author_site.csv`。

**解讀**
- **標準 CV 與 LOHO 院內排序都持平**：外部先驗和 ISIC 的部位分布確實吻合，但模型本來就把 `anatom_site_general`、`tbp_lv_location` 當類別特徵，可以從 40 萬個病灶直接學到同樣的部位風險。
- **LOHO pooled 的下降不是外部資料造成的**：結構相同、數值隨機的 `placebo_site` 也掉 0.0075，與真正的先驗相當；純隨機數只掉 0.0013。也就是說，任何「部位層級的數值欄位」都會讓跨醫院 pooled 變差，外部 RTD 的數值沒有比隨機常數好。
- 體表面積比例的個人差異不是問題：部位常數對樹模型等同類別重新編號，%BSA 的精確度不影響模型；`mel_rr_lesion` 改用病人自己的病灶分布當分母，也沒有幫助。

**小結**：部位別外部先驗（CI5 detailed、UTHSC 2024、Subramaniam 2017）對這個 pipeline 沒有幫助，不納入正式特徵。

[^uthsc]: A retrospective single-institute study reveals a vertical gradient of the density of cutaneous melanoma from head to toe. *Skin Health Dis* 2024. doi:10.1002/ski2.463
[^qskin]: Subramaniam P, Olsen CM, Thompson BS, Whiteman DC, Neale RE. Anatomical distributions of basal cell carcinoma and squamous cell carcinoma in a population-based study in Queensland, Australia. *JAMA Dermatol* 2017;153(2):175–182（含補充資料 eTable 2）.
[^vaud]: Franceschi S, Levi F, Randimbison L, La Vecchia C. Site distribution of different types of skin cancer: new aetiological clues. *Int J Cancer* 1996;67(1):24–28.
[^saar]: Stang A, et al. Nonmelanoma skin cancer in the Federal State of Saarland, Germany, 1995–1999. *Br J Cancer* 2003;89. PMC2394312.

### 6.5 MILK10k 影像模型的多類機率
來源：影像模型 `notebooks/train_milk10k.py`；ablation `notebooks/top-model.author-milk10k.ipynb`（產生器 `tools/build_author_milk10k.py`）

**資料**：MILK10k[^milk]（ISIC 2025 challenge 訓練集）有 5,240 個病灶，每個病灶一張臨床近拍、一張皮膚鏡（600×450），標籤是 11 類 one-hot。BCC 占 48%（2,522），NV 746、BKL 544、SCCKA 473、MEL 450、AKIEC 303，其餘 5 類各 9–52 例。下載自 `https://isic-archive.s3.amazonaws.com/challenges/milk10k/`，放在 `data/external/milk10k/`（未納入 repo）。和 ISIC 2024 沒有相同的 `isic_id`；MILK10k 沒有病人 ID，無法檢查是否為同一病人。

**影像模型**：EVA02-small（`eva02_small_patch14_336.mim_in22k_ft_in1k`，輸入 224px）＋ 11 類 head，只用 MILK10k 訓練，所以 ISIC 2024 特徵不需要 OOF。
- 以病灶為單位做 5-fold（同一病灶的兩張圖在同一 fold，依診斷分層）；ISIC 2024 的特徵是 5 個 fold 模型的平均。
- 模擬 TBP 的增強：隨機裁切 → 縮到 96–160px 再放大 → JPEG 壓縮、模糊、色偏（ISIC 2024 影像約 110–160px）。
- CE 加 1/√頻率的類別權重、label smoothing 0.1；AdamW lr 5e-5、最多 20 epoch、依「縮到 128px 的驗證集」macro AUC early stop。
- 兩個版本：`both`（兩種影像都當樣本）、`clin`（只用臨床近拍，domain 較接近 TBP；輸出檔的 tag 是 `clinical`）。

MILK10k 5-fold CV（只看臨床近拍、縮到 128px）：

| 版本 | macro AUC（11 類） | 惡性 AUC | MEL AUC |
|---|---|---|---|
| `both` | 0.854 | 0.811 | 0.908 |
| `clin` | 0.869 | 0.831 | 0.913 |

縮到 128px 只讓分數降約 0.002–0.006。惡性 AUC 偏低，是因為 MILK10k 的良性幾乎都經過切片，本來就是難例。

**特徵**（前綴 `mk_{both|clin}__`）：合併組機率 `g_mel`、`g_bcc`、`g_scc`（SCCKA+AKIEC）、`g_benign`；`malig`（MEL+BCC+SCCKA+MAL_OTH）；病人內 z-score `*_pz`（malig、g_mel、g_bcc、g_scc；單一病灶的病人 = 0）；`c_*` 為 11 類原始機率。MAL_OTH 只有 9 個訓練病例，不單獨使用。

**描述性分析**（ISIC 2024，單變量）：

| 特徵 | 整體 AUC | melanoma | BCC | SCC | pAUC | Spearman vs `oof_eva_score` |
|---|---|---|---|---|---|---|
| `oof_eva_score`（ISIC 2024 OOF） | 0.933 | 0.922 | 0.935 | 0.954 | 0.159 | 1 |
| `mk_both__malig` | 0.734 | 0.590 | 0.837 | 0.814 | 0.052 | 0.14 |
| `mk_clin__malig` | 0.754 | 0.626 | 0.842 | 0.835 | 0.057 | 0.12 |
| `mk_both__g_mel` / `g_bcc` / `g_scc`（各自對應的類型） | — | 0.821 | 0.812 | 0.858 | — | 0.01 / 0.02 / 0.17 |

MILK10k 的分數能轉移到 TBP 影像，也能分辨惡性類型（各組機率對應類型的 AUC 0.81–0.86），而且和既有影像分數幾乎無關；院內 AUC 與整體相近（0.73–0.75）。但強度遠低於 ISIC 2024 自己訓練的影像模型。

**模型 ablation**（設定同 §6.3；`base_rerun` 與沿用的 base 一致）：

| 設定 | 標準 CV pAUC | Δ vs base（p） | LOHO 各院加權平均 Δ | LOHO pooled pAUC | Δ pooled（± SE） |
|---|---|---|---|---|---|
| base | 0.1825 | — | — | 0.1716 | — |
| +both_raw | 0.1826 | +0.0000（0.81） | +0.0001 | 0.1702 | −0.0014 ± 0.0041 |
| +clin_raw | 0.1824 | −0.0001（0.54） | +0.0001 | 0.1637 | −0.0079 ± 0.0026 |
| +both（＋病人內 z） | 0.1825 | +0.0000（0.90） | +0.0001 | 0.1676 | −0.0040 ± 0.0050 |
| +clin（＋病人內 z） | 0.1822 | −0.0003（0.14） | −0.0000 | 0.1675 | −0.0041 ± 0.0023 |
| +both_11 | 0.1825 | −0.0000（0.94） | −0.0002 | 0.1682 | −0.0034 ± 0.0038 |
| +clin_11 | 0.1824 | −0.0001（0.70） | +0.0001 | 0.1687 | −0.0029 ± 0.0006 |
| +both+clin | 0.1825 | −0.0001（0.65） | −0.0003 | 0.1684 | −0.0032 ± 0.0023 |
| 安慰劑（+both 的特徵整塊在病灶間打亂） | 0.1830 | +0.0004（0.01） | +0.0002 | 0.1679 | −0.0037 ± 0.0031 |

`clin` 直接對 `both` 配對：標準 CV −0.0003 ± 0.0002（p = 0.06），LOHO pooled −0.0001 ± 0.0039（p = 0.98）。

結果表：`data/artifacts/ablation_author_milk10k_summary.csv`、`ablation_author_milk10k_loho_per_hospital.csv`、`ablation_author_milk10k.csv`、描述性分析 `ablation_author_milk10k_desc.csv`；影像模型 CV：`milk10k_eva_{both,clinical}_cv_summary.csv`。

**解讀**
- **標準 CV 與 LOHO 院內排序都持平**，所有版本都在雜訊範圍內：安慰劑本身就得到 +0.0004（p = 0.01），表示這個 pipeline 的雜訊約 ±0.0004。
- **LOHO pooled 的下降與安慰劑相同**（−0.003 到 −0.008 對 −0.0037），和 §6.3、§6.4 一樣是「多加特徵」的一般現象，不是 MILK10k 特有的問題。
- **單獨訊號 `clin` 較好，但沒有轉換成 GBDT 增益**；在 GBDT 裡 `both` 只是在雜訊邊緣略好。
- **模型有用到這些特徵，但只是取代別的特徵**：seed 1 fold 0 的重要度中，`mk_*__malig` 排第 11–14、`mk_both__g_bcc_pz` 排第 12，但 `oof_eva_score`（28）與 `oof_edgenext_score`（24）遠遠領先。pAUC 看的高靈敏度區段，in-domain 影像分數（AUC 0.93）已經涵蓋，外部模型（AUC 0.75）補不上。
- 注意：`clin` 版本的訓練 log（`notebooks/train_milk10k_clin.log`）被兩個同時執行的 process 寫入而混雜；權重與輸出完整（5 個 fold 都有），數字以 `milk10k_eva_clinical_cv_summary.csv` 為準。

**小結**：MILK10k 影像模型的多類機率在 TBP 影像上有真實、與既有分數無關的訊號，但當 GBDT 特徵沒有帶來增益，不納入正式特徵。若要繼續使用 MILK10k，較有機會的是用它預訓練或做 multi-task，再在 ISIC 2024 上 fine-tune 影像模型本身（需重跑 OOF）。

[^milk]: MILK10k（MILK study team），ISIC Archive，doi:10.34970/648456. https://challenge.isic-archive.com/landing/milk10k/

---

## 7. 結論與下一步

**結論**：在這個 pipeline 中，良性樣本缺乏明顯的子群結構，所以「多樣性配額」沒有帶來好處；「挑高風險良性」則明顯有害。損失大約一半來自「排序分數本身是模型特徵」，另一半來自「低風險良性沒被涵蓋」；病人集中度會再放大損失。

**三種修法的結果（§3.7）**：換成非影像排序分數補回 75% 的損失，機率抽樣補回約 96%，但沒有任何設定贏過 random；病人上限只在原始 B 有幫助。這確認了「排序分數是模型特徵」和「低風險良性沒被涵蓋」這兩個機制，也顯示往高風險傾斜的良性欠採樣在這個 pipeline 中沒有可利用的空間。

**Kaggle LB（§3.5）**：提交的排序和 CV 大致一致（baseline ≈ S ≈ A > C > Btab > Bcap ≈ B），Btab 在 LB 上也補回了 B 的部分損失；病人上限在 Private LB 上沒有效果。S 的 Private 最高（比 baseline +0.0010），但在 LB 雜訊範圍內。

**以 C 為底的修法（§3.8）**：群內改用機率抽樣或 tabular 分數，全部顯著輸給 `C_img_best` 和 random。

**其他指標（§3.9）**：pAUC 較差的方法，在 AUROC、Spec / NNT、PatTop15 上也沒有變好。

**seed 間多樣化抽樣（§3.10）**：以病人或 GBDT 特徵群做 Dirichlet 加權，模型之間的差異變大，但單一模型的損失抵消了集成的好處；9-seed 集成最好也只和 baseline 打平（0.1838）。

**Pooled OOF（§3.11）**：pooled pAUC 比逐 fold 平均低 0.002–0.012，原因是 fold 模型之間分數尺度不同（轉成 fold 內 rank 後兩者一致）。pooled 下也沒有任何設定顯著贏過 random，結論不變；pooled 波動大，主要指標維持逐 fold 平均。

**三種 GBDT 與集成（§3.12）**：換成 LightGBM、XGBoost 或 Kaggle 式三模型集成，結論不變：B、C_soft_best 一律顯著較差，其他設定都和 random 打平。S_img 在 LightGBM 與集成下排第一（集成 +0.0003，p = 0.22），但不顯著。集成並沒有比 CatBoost 單模型好。

**全部設定的三模型集成多指標（§3.13）**：author 資料上 25 組抽樣設定都改用三模型集成重跑，§3.9 的指標沒有任何設定在排序指標上顯著贏 baseline；S_img 仍排第一但不顯著。加大良性預算（`random_b2` / `random_b4`）在 CatBoost 下打平、在集成下顯著較差，因為 Kaggle 的 LightGBM / XGBoost 參數是依 1× 的良性比例調的。

**手機篩檢情境（§3.14）**：只用 25 項影像重建的 WB360 特徵或完全不用 WB360 時，M3（S_img）與 random 仍然打平（集成 pAUC −0.0002 / +0.0003，NNT@90 +3.1 / +0.6，皆不顯著；CatBoost 單模型在 25 項重建特徵下顯著較差 −0.0014）。NNT 的差異來自特徵（NNT@90 完整約 75、重建約 105、無 WB360 約 133），不是抽樣。保留醫院欄位後三種手機設定一致提升（集成 pAUC +0.0015–0.002、NNT@90 約 −8）；在保留醫院的同一 pipeline 內，完整特徵、真實 25 欄、重建、無 WB360 四種設定的 M3 都與 random 打平（集成 pAUC 差 −0.0000 到 +0.0004，p ≥ 0.10）。

**重建特徵下掉出前 15 的惡性病灶（§3.15）**：PatTop15 真實 → 重建約 77% → 73%，每個 seed 少抓 16–17 個惡性。掉出的多是病灶很多的病人身上的小型（中位數 3–4 mm）BCC / SCC，集中在前胸腹與上肢；形狀特徵（R² 0.42–0.61）與顏色變異特徵的重建誤差在這些病灶上較大。保不保留醫院欄位，名單幾乎相同。

**外部資料特徵（§6）**：CI5 族群發生率（醫院 × 性別 × 年齡）與 ITA 膚色在標準 CV 持平（S_img 抽樣 + 三模型集成下也持平）；leave-one-hospital-out 的 pooled pAUC 反而下降，醫院層級的發生率常數最嚴重（−0.0157）。發生率在院內幾乎等於年齡，ITA 主要反映各醫院的相機校正。部位別先驗（黑色素瘤、BCC、SCC 的相對腫瘤密度，§6.4）同樣持平；pooled 的下降與隨機部位常數（安慰劑）相同，外部數值沒有額外價值。MILK10k 影像模型的多類機率（§6.5）在 TBP 影像上有獨立的訊號（惡性 AUC 0.73–0.75，與既有影像分數 Spearman ≈ 0.1），但遠弱於 in-domain 影像分數（0.93），加進 GBDT 同樣持平；只用臨床近拍（`clin`）或兩種影像都用（`both`）沒有差別。

**整體**：依風險挑、分群配額、機率抽樣、seed 間多樣化都試過了，**沒有任何一種「選哪些良性」的方式贏過 random**。良性預算（每 fold 約 96k 張）已經夠大，random 對良性分佈的覆蓋已經很好，良性抽樣不是這個 GBDT 的瓶頸。

**下一步（建議）**
1. 停止在「選哪些良性」這個方向上繼續加變體；random（或 imblearn）作為最終設定。
   - 若還有提交額度，同一設定只換 seed 多交幾次（baseline 與 S），量出 LB 本身的波動，確認 S 在 Private 上的 +0.0010 是否在雜訊範圍內。
2. 若要做 WB360 重建的 ablation，在 sampler 加 `RISK_SOURCE` 開關（`img` / `tab_full` 訓練時才有的完整欄位 / `tab_mode` 該 MODE 可見的欄位），並同步用同一套欄位重算病人層級特徵（`*_patient_norm`、`of`、`*__cluster`）和 `cluster_labels`。依 §3.7 的結果，只需要跑 `B_tab` 類型的設定確認趨勢即可。
3. `*_m` 特徵的修正（見下）可能比抽樣更值得做。

**已知問題**：`*_m` 特徵是「分數 ÷ 病人平均分數」。author 的分數平均接近 0，病人平均也可能接近 0，這個比值就會非常不穩定。建議之後評估改成「分數 − 病人平均」。

---

## 8. 檔案索引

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
| `notebooks/top-model.author-fixes.ipynb` | 三種修法（tabular-only 排序、機率抽樣 + IPW、病人上限） |
| `notebooks/top-model.author-metrics.ipynb` | A / B / C 的多指標比較（seed 1–5，保存 OOF） |
| `notebooks/top-model.author-cfixes.ipynb` | 以 C 為底的修法（群內機率抽樣 / tabular 分數）＋多指標 |
| `notebooks/top-model.author-metrics-S.ipynb`、`tools/build_author_metrics_s.py` | S（= Kaggle `wb360-bds-S`）的 6 項指標（seed 1–5），併入 §3.9 的比較 |
| `notebooks/top-model.author-dirichlet.ipynb` | seed 間多樣化抽樣（病人 / 特徵群 Dirichlet 權重）＋集成評估 |
| `notebooks/top-model.author-pooled.ipynb`、`tools/build_author_pooled.py` | pooled OOF pAUC vs 逐 fold 平均（重跑 random / S_img / C_soft_best 並保存 OOF） |
| `notebooks/top-model.author-gbdt3.ipynb`、`tools/build_author_gbdt3.py` | 主要比較組的 CatBoost / LightGBM / XGBoost 與三模型集成 CV（共用抽樣，保存 OOF） |
| `notebooks/top-model.author-gbdt3-more.ipynb`、`tools/build_author_gbdt3_more.py` | 其餘 18 組 author 抽樣設定（§3.1 C_img、§3.7、§3.8、預算、§3.10 Dirichlet）的三模型集成 CV（保存 OOF） |
| `tools/gbdt3_metrics.py` | 由三模型 OOF 計算 §3.9 指標 + Sens@Spec90/95（§3.13；cb / lgb / xgb / 集成） |
| `notebooks/top-model.author-ext-soft.ipynb`、`tools/build_author_ext_soft.py` | S_img 抽樣 + 外部特徵（CI5 發生率、ITA）的三模型集成 CV（§6.3，只看 pAUC） |
| `tools/build_phone_m3.py`、`tools/phone_m3_compare.py` | 手機篩檢情境（`pred_wb360` 25 項重建特徵 / `no_wb360`）× 抽樣（random / S_img）的三模型 CV 與配對比較（§3.14；`pred_wb360` 需要 `wb360-reg-models-v4/oof_pred_wb360.parquet`） |
| `data/artifacts/phone_m3/cv_fold_metrics.csv`、`summary.csv` | §3.14：逐 fold 多指標、S vs random 摘要 |
| `data/artifacts/phone_m3_attr/cv_fold_metrics.csv`、`summary.csv` | §3.14 保留醫院欄位版（`build_phone_m3.py --keep-attribution`；四種 WB360 設定 × random / S_img） |
| `tools/phone_top15_drop.py`、`tools/plot_phone_top15.py` | §3.15：真實 vs 重建特徵的病人前 15 名比對、掉出名單與重建誤差分析、簡報圖（`--attr` = 保留醫院欄位版） |
| `data/artifacts/phone_top15/`、`data/artifacts/phone_top15_attr/` | §3.15：惡性病灶分類表、掉出名單、特徵誤差比較、3 張圖 |
| `notebooks/top-model.author-external.ipynb` | 外部資料特徵（CI5 發生率、ITA）：描述性分析＋標準 CV / LOHO ablation |
| `notebooks/kaggle/` | Kaggle 提交用 notebook，以及產生它們的腳本 |
| `notebooks/extract_latents_*.py`、`pretrain_old_data.py`、`train_competition.py` | 影像模型預訓練、latent 抽取 |
| `data/artifacts/ablation_benign_sampling*.csv` | 每個 fold 的 ablation 結果（含完整 config JSON） |
| `data/artifacts/benign_heterogeneity/`、`data/artifacts/bds_failure_diag/*/figures/` | 診斷圖 |
| `tools/strip_progress.py` | 清掉 notebook 輸出中的進度條 |
| `tools/build_bds_failure_diag.py` | 產生診斷 notebook |
| `tools/build_author_fixes.py` | 產生三種修法的 notebook |
| `tools/build_author_cfixes.py`、`tools/build_author_dirichlet.py` | 產生 C 系修法、seed 間多樣化抽樣的 notebook |
| `data/artifacts/ablation_author_metrics_*.csv`、`ablation_author_cfixes_*.csv` | 多指標：逐 fold 結果、平均、vs baseline（S 為 `ablation_author_metrics_S_*.csv`） |
| `data/artifacts/ablation_author_dirichlet_per_fold.csv`、`ablation_author_dirichlet_summary_foldrank.csv` | 多樣化抽樣：逐 fold pAUC、集成結果 |
| `data/artifacts/ablation_author_pooled_pauc.csv`、`ablation_author_pooled_pauc_per_seed.csv` | pooled OOF：摘要、每個 seed 的 pooled pAUC |
| `data/artifacts/ablation_author_gbdt3_per_fold.csv`、`ablation_author_gbdt3_summary.csv` | 三種 GBDT 與集成：逐 fold pAUC、摘要 |
| `data/artifacts/ablation_author_gbdt3_metrics_summary.csv`、`ablation_author_gbdt3_metrics_per_fold.csv` | 全部 author 抽樣設定 + S_img 外部特徵：四種模型（含集成）的多指標摘要與逐 fold 結果 |
| `data/artifacts/author_fixes/fixes_vs_random.png` | 修法 vs random 的 paired 差異圖 |
| `tools/external_features.py`、`tools/build_author_external.py` | 外部特徵（CI5 發生率、ITA；`python tools/external_features.py <CI5-XII 解壓目錄>` 重建發生率表）、產生外部特徵 notebook |
| `data/external/ci5_xii_melanoma_rates.csv` | CI5-XII 黑色素瘤發生率（登記處 × 性別 × 5 歲組；cases、person-years） |
| `data/artifacts/ablation_author_external*.csv`、`data/artifacts/author_external_desc.png` | 外部特徵：逐 fold 結果、摘要、LOHO 逐院結果、描述圖 |
| `notebooks/top-model.author-site.ipynb` | 部位別先驗（CI5 detailed、UTHSC 2024、Subramaniam 2017）＋安慰劑：描述性分析＋標準 CV / LOHO ablation |
| `tools/site_features.py`、`tools/build_author_site.py` | 部位特徵（`python tools/site_features.py <CI5-XIId 解壓目錄>` 重建三張表）、產生部位先驗 notebook |
| `data/external/ci5_xii_melanoma_site_rates.csv`、`melanoma_rtd_uthsc2024.csv`、`kc_rtd_subramaniam2017.csv` | CI5-XII 黑色素瘤部位別病例與人年；UTHSC 2024 黑色素瘤部位病例數與 %BSA；Subramaniam 2017 BCC/SCC 部位病例數與 RTD（年齡、性別分層） |
| `data/artifacts/ablation_author_site*.csv` | 部位先驗：逐 fold 結果、摘要、LOHO 逐院結果 |
| `notebooks/train_milk10k.py` | MILK10k 上訓練 EVA02-small 11 類模型（5-fold，TBP 模擬增強），輸出 ISIC 2024 多類機率特徵 |
| `notebooks/top-model.author-milk10k.ipynb`、`tools/build_author_milk10k.py` | MILK10k 特徵（`both` / `clin`）＋安慰劑：描述性分析＋標準 CV / LOHO ablation |
| `data/artifacts/ablation_author_milk10k*.csv`、`milk10k_eva_*_cv_summary.csv` | MILK10k：逐 fold 結果、摘要、LOHO 逐院結果、描述性分析；影像模型的 MILK10k CV |

未納入 repo：原始資料與影像（`data/original/`、`data/external/milk10k/`、`notebooks/images/`、`external_images_resized/`、`kaggle_dataset/`）、模型權重（`models/`）、OOF parquet、診斷用的 pickle 快取、log。
