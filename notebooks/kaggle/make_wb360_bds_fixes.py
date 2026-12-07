"""
BDS 三種修法（tools/build_author_fixes.py / RESULTS.md §3.7）的 Kaggle 提交版，基底與 make_wb360_bds_notebooks.py 相同
（wb360-aligned-submission-fastall.ipynb，WB360 MODE = "original"）。

    cd /mnt/nas/users/lyx/isic-2024/notebooks/kaggle
    python make_wb360_bds_fixes.py

輸出：
  wb360-bds-S.ipynb     機率抽樣：每張良性保留一半隨機機會（λ=0.5、α=3，不加權）           CV S_img     0.1821
  wb360-bds-Btab.ipynb  改用非影像（tabular-only）OOF 分數排序，只挑最高的                  CV B_tab     0.1800
  wb360-bds-Bcap.ipynb  B（只挑影像 risk 最高）+ 病人上限 2.0                              CV B_cap     0.1753
（CV：作者資料、單一 CatBoost、seed 1–9 × 5 fold；random 0.1824、B_risk_only 0.1726）

與 wb360-bds-{A,B,C} 的差別只有：
  1. [BDS] cell 多了 SoftConfig / soft 抽樣（與 build_author_fixes.py 相同），bds_resample 依 CFG.strategy 分派
  2. Btab：在 columns_to_drop 定義之後插入一格 [BDS-TAB]，於 kernel 內用 5-fold CatBoost 算 tabular-only OOF 分數
     （排除 predictions_* 影像特徵與 old_set_* 舊資料模型特徵），寫進 BDS_META['risk_tab']。
  3. 這四份的設定都不用 cluster（cluster_col=None），[BDS] cell 只在 CFG.cluster_col 有值時才讀
     isic2024-bds-clusters-author（OPTIONAL_CLUSTERS），所以 Input 與 wb360-aligned-submission-fastall.ipynb 相同，
     不需要額外 dataset。抽樣邏輯與 seed 不變，結果與讀 dataset 的版本相同。
"""
import copy
import json

import make_wb360_bds_notebooks as wb

# True：[BDS] cell 只在 CFG.cluster_col 有值時才找 / 讀 isic2024-bds-clusters-author。
# make_wb360_bds_cfixes.py（C 系列，cluster 標籤改內嵌）呼叫 main() 前會設成 False，保留原本的讀檔程式碼給它替換。
OPTIONAL_CLUSTERS = True

CLUSTERS_FIND_OLD = (
    "_hits = [p for d in range(1, 5) for p in glob.glob('/kaggle/input/' + '*/' * d + 'train_img_clusters_author.parquet')]\n"
    "assert _hits, '找不到 train_img_clusters_author.parquet：請把 isic2024-bds-clusters-author dataset 加進 Input'\n"
    "BDS_DIR = os.path.dirname(sorted(_hits)[0])\n"
    "print('BDS_DIR =', BDS_DIR)\n")
CLUSTERS_META_OLD = '''_cl = pd.read_parquet(f'{BDS_DIR}/train_img_clusters_author.parquet').set_index('isic_id')
BDS_META = pd.DataFrame({
    'target': df_train['target'].to_numpy(),
    'patient_id': df_train['patient_id'].to_numpy(),
    # Benign ranking score：兩個影像模型 OOF 預測的平均（OOF -> 沒有 target leakage）
    'risk': df_train[['predictions_eva', 'predictions_edg']].mean(axis=1).to_numpy(),
    'cluster_img': _ids.map(_cl['cluster_img']).to_numpy(),
    'cl_img_k10': _ids.map(_cl['cl_img_k10']).to_numpy(),
})

CFG = eval(SAMPLING_EXPR)
if CFG is not None and CFG.cluster_col:
    assert BDS_META[CFG.cluster_col].notna().all(), 'train 有影像沒有 cluster 標籤'
'''
CLUSTERS_META_NEW = '''BDS_META = pd.DataFrame({
    'target': df_train['target'].to_numpy(),
    'patient_id': df_train['patient_id'].to_numpy(),
    # Benign ranking score：兩個影像模型 OOF 預測的平均（OOF -> 沒有 target leakage）
    'risk': df_train[['predictions_eva', 'predictions_edg']].mean(axis=1).to_numpy(),
})

CFG = eval(SAMPLING_EXPR)
# 影像 cluster 標籤只有用到 cluster 的設定（A / C 系列）才需要；本設定若 cluster_col=None 就不讀，也不需要該 dataset
if CFG is not None and CFG.cluster_col:
    _hits = [p for d in range(1, 5) for p in glob.glob('/kaggle/input/' + '*/' * d + 'train_img_clusters_author.parquet')]
    assert _hits, '找不到 train_img_clusters_author.parquet：請把 isic2024-bds-clusters-author dataset 加進 Input'
    BDS_DIR = os.path.dirname(sorted(_hits)[0])
    print('BDS_DIR =', BDS_DIR)
    _cl = pd.read_parquet(f'{BDS_DIR}/train_img_clusters_author.parquet').set_index('isic_id')
    BDS_META['cluster_img'] = _ids.map(_cl['cluster_img']).to_numpy()
    BDS_META['cl_img_k10'] = _ids.map(_cl['cl_img_k10']).to_numpy()
    assert BDS_META[CFG.cluster_col].notna().all(), 'train 有影像沒有 cluster 標籤'
'''
MD_CLUSTERS_OLD = "額外 Input：dataset `isic2024-bds-clusters-author`（`train_img_clusters_author.parquet`：作者 EVA02 latent 的影像 cluster 標籤）。\n"
MD_CLUSTERS_NEW = ("**不需要額外 Input**：本設定不用影像 cluster，Input 與 `wb360-aligned-submission-fastall.ipynb` 相同"
                   "（只有 `CFG.cluster_col` 有值時才會讀 `isic2024-bds-clusters-author`）。\n")

FIXES = {
    'S': dict(
        title='修法 2：機率抽樣，每張良性保留一半隨機機會',
        desc='每張良性被抽中的機率 p ∝ (1−λ)/N + λ·rank(risk)^α / Σ，λ=0.5、α=3：一半預算隨機、一半往高影像 risk 傾斜，'
             '不加 1/p 權重。每張良性至少有隨機抽樣一半的機會，訓練集涵蓋整個良性分布。'
             'CV（作者資料，seed 1–9 × 5 fold）pAUC 0.1821，random 0.1824，B 0.1726。',
        cfg="SoftConfig('S_img', alpha=3.0, mix=0.5)"),
    'Btab': dict(
        title='修法 1：改用非影像分數排序（tabular-only OOF），只挑最高的良性',
        desc='排序分數改成只用 tabular 特徵（排除影像模型 predictions_* 與舊資料模型 old_set_*）的 5-fold CatBoost OOF 分數，'
             '在本 notebook 內計算。其餘同 B（只挑分數最高的 benign，不分群、不設病人上限）。'
             'CV pAUC 0.1800（B 0.1726，random 0.1824）。',
        cfg="SamplingConfig('B_tab', risk_frac=1.0, risk_col='risk_tab')"),
    'Bcap': dict(
        title='修法 3：只依影像 risk 排序 + 每個病人上限',
        desc='同 B（只挑影像 risk 最高的 benign），但每個病人最多選 2×（預算 / 病人數）張。CV pAUC 0.1753（B 0.1726，random 0.1824）。',
        cfg="SamplingConfig('B_cap', risk_frac=1.0, patient_cap=2.0)"),
    'random': dict(
        title='對照組：原本的 RandomOverSampler + RandomUnderSampler（不改抽樣）',
        desc='SAMPLING_EXPR = None，走原本的 imblearn 路徑，訓練結果與 wb360-aligned-submission-fastall.ipynb 相同；'
             '只為了和 BDS / 修法版本用同一份程式碼與 Input 比較 LB。CV（author 資料）random 0.1824。',
        cfg='None'),
}

SOFT_CODE = '''

# ---- 修法 2：機率抽樣（soft sampling，與 tools/build_author_fixes.py 相同） ----
@dataclass(frozen=True)
class SoftConfig:
    name: str
    strategy: str = 'soft'
    risk_col: str = 'risk'
    alpha: float = 3.0                   # 往高 risk 傾斜的程度：w = rank_pct(risk)^alpha
    mix: float = 0.5                     # λ：預算中依 w 分配的比例；1−λ 平均分給所有良性
    ipw: bool = False                    # Kaggle 版不加權（CV 上 S_img 與 S_img_ipw 幾乎相同）
    patient_cap: Optional[float] = None
    cluster_col: Optional[str] = None
    pos_ratio: float = 0.003
    neg_ratio: float = sampling_ratio


def soft_probs(ben, cfg, n_budget):
    n = len(ben)
    w = ben[cfg.risk_col].rank(pct=True).to_numpy() ** cfg.alpha
    p = n_budget * ((1 - cfg.mix) / n + cfg.mix * w / w.sum())
    if cfg.patient_cap is not None:
        pats = pd.factorize(ben['patient_id'])[0]
        cap = max(1.0, cfg.patient_cap * n_budget / (pats.max() + 1))
        for _ in range(50):
            s = np.bincount(pats, weights=p)
            over = s[pats] > cap * (1 + 1e-6)
            if not over.any():
                break
            p = np.where(over, p * cap / s[pats], p)
            free = ~over
            p[free] *= (n_budget - p[over].sum()) / p[free].sum()
    return np.minimum(p, 1.0)


def resample_fold_soft(tr, cfg, seed):
    """所有正例（+ 過採樣）+ 以獨立 Bernoulli(p_i) 抽出的良性（數量期望值 = 預算）。"""
    assert not cfg.ipw, 'Kaggle 版的訓練函式沒有傳 sample weight'
    y = tr['target'].to_numpy()
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos_os, n_budget = imblearn_counts(len(pos), len(neg), cfg.pos_ratio, cfg.neg_ratio)
    rng = np.random.default_rng(seed)
    extra_pos = rng.choice(pos, n_pos_os - len(pos), replace=True)
    ben = tr.iloc[neg]
    p = soft_probs(ben, cfg, n_budget)
    take = rng.random(len(neg)) < p
    pat_cnt = ben['patient_id'].values[take]
    diag = {
        'n_benign_selected': int(take.sum()),
        'max_per_patient': int(pd.Series(pat_cnt).value_counts().max()),
        'n_patients_used': int(pd.Series(pat_cnt).nunique()),
        'risk_selected_mean': float(ben[cfg.risk_col].values[take].mean()),
        'risk_benign_mean': float(ben[cfg.risk_col].mean()),
        'p_min_ratio': float(p.min() * len(neg) / n_budget),
    }
    return np.concatenate([pos, extra_pos, neg[take]]), diag

'''

DISPATCH_OLD = "    idx, diag = resample_fold(tr, CFG, seed=seed)\n"
DISPATCH_NEW = ("    _fold_fn = resample_fold_soft if CFG.strategy == 'soft' else resample_fold\n"
                "    idx, diag = _fold_fn(tr, CFG, seed=seed)\n")

# risk_tab 需要的欄位在 BDS_META 建好之後才補上（[BDS-TAB] cell），先讓 BDS cell 不要因為缺欄位出錯
META_ANCHOR = "CFG = eval(SAMPLING_EXPR)\n"

CELL_TAB = '''# [BDS-TAB] 修法 1：tabular-only OOF 分數（排序用，不進模型） ------------------------------------
# 和影像 OOF 一樣是「全資料一次 5-fold OOF」：每列的分數來自沒看過它的模型；只用來挑訓練用的良性。
# 特徵 = 模型實際使用的特徵（feature_cols − columns_to_drop）再排除影像模型 predictions_* 與舊資料模型 old_set_*。
import time
if CFG is not None and CFG.risk_col == 'risk_tab':
    _t0 = time.time()
    _cols_all = [c for c in feature_cols if c not in columns_to_drop]
    TAB_ONLY_COLS = [c for c in _cols_all if not c.startswith('predictions_') and not c.startswith('old_set')]
    print(f'{len(_cols_all)} features -> {len(TAB_ONLY_COLS)} tabular-only '
          f'(dropped {sorted(set(_cols_all) - set(TAB_ONLY_COLS))})')
    _cats = [c for c in cat_cols if c in TAB_ONLY_COLS]
    _oof = np.full(len(df_train), np.nan)
    _tsp = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for _f, (_tr, _va) in enumerate(_tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
        _x, _y = Pipeline([
            ('sampler_1', RandomOverSampler(sampling_strategy=0.003, random_state=_f)),
            ('sampler_2', RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=_f)),
        ]).fit_resample(df_train.iloc[_tr][TAB_ONLY_COLS], df_train.iloc[_tr]['target'])
        _clf = cb.CatBoostClassifier(        # 參數同 model_config_cb，iterations 1000（與 CV 的 risk_tab 相同）
            loss_function='Logloss', eval_metric='AUC', task_type='GPU', devices='0',
            learning_rate=0.02606161517843435, l2_leaf_reg=18.04422276698195, depth=6,
            bagging_temperature=0.8735940473548339, border_count=256, grow_policy='Lossguide',
            min_data_in_leaf=38, iterations=1000, od_wait=100, random_state=_f)
        _clf.fit(cb.Pool(_x, _y.values, cat_features=_cats), verbose=False)
        _oof[_va] = _clf.predict(df_train.iloc[_va][TAB_ONLY_COLS], prediction_type='RawFormulaVal')
        print(f'  tab-OOF fold {_f}: pAUC={custom_metric_raw(_oof[_va], df_train.target.values[_va]):.4f}')
    assert not np.isnan(_oof).any()
    BDS_META['risk_tab'] = _oof
    print(f'tab-OOF done in {time.time() - _t0:.0f}s; pAUC risk_tab={custom_metric_raw(_oof, df_train.target.values):.4f}, '
          f'risk(image)={custom_metric_raw(BDS_META["risk"].values, df_train.target.values):.4f}')
'''


def main():
    orig = (wb.CELL_BDS, wb.MD_BDS, wb.HERE)
    try:
        assert wb.CELL_BDS.count(DISPATCH_OLD) == 1 and wb.CELL_BDS.count(META_ANCHOR) == 1
        if OPTIONAL_CLUSTERS:
            assert wb.CELL_BDS.count(CLUSTERS_FIND_OLD) == 1 and wb.CELL_BDS.count(CLUSTERS_META_OLD) == 1
            assert wb.MD_BDS.count(MD_CLUSTERS_OLD) == 1
            assert all('cluster_col' not in a['cfg'] for a in FIXES.values()), '有設定用到 cluster，不能拿掉 dataset 說明'
            wb.CELL_BDS = (wb.CELL_BDS.replace(CLUSTERS_FIND_OLD, '')
                           .replace(CLUSTERS_META_OLD, CLUSTERS_META_NEW))
            wb.MD_BDS = wb.MD_BDS.replace(MD_CLUSTERS_OLD, MD_CLUSTERS_NEW)
        wb.CELL_BDS = (wb.CELL_BDS.replace(DISPATCH_OLD, DISPATCH_NEW)
                       .replace("\n\n# sampler 需要的欄位", SOFT_CODE + "\n# sampler 需要的欄位", 1))
        assert 'class SoftConfig' in wb.CELL_BDS
        wb.MD_BDS = wb.MD_BDS + ("\n修法版：[BDS] cell 另含 `SoftConfig`（機率抽樣）；"
                                 "`risk_col='risk_tab'` 時，[BDS-TAB] cell 會在本 notebook 內計算 tabular-only OOF 分數。\n")
        for name, a in FIXES.items():
            wb.build(name, a)
            out = wb.HERE / f'wb360-bds-{name}.ipynb'
            nb = json.load(open(out))
            if a['cfg'].find("risk_col='risk_tab'") >= 0:
                cells = nb['cells']
                i_drop = next(i for i, c in enumerate(cells)
                              if c['cell_type'] == 'code' and ''.join(c['source']).lstrip().startswith('columns_to_drop = ['))
                cells.insert(i_drop + 1, copy.deepcopy(wb.code(CELL_TAB)))
                json.dump(nb, open(out, 'w'), ensure_ascii=False, indent=1)
                print('  + [BDS-TAB] cell after', i_drop)
    finally:
        wb.CELL_BDS, wb.MD_BDS, wb.HERE = orig


if __name__ == '__main__':
    main()
