"""Build notebooks/top-model.author-gbdt3.ipynb: CatBoost / LightGBM / XGBoost + 三模型集成的 CV（author 資料）。

ablation 的 CV 只用 CatBoost；Kaggle 提交是 CatBoost + LightGBM + XGBoost 三種 GBDT 的 rank 平均。這裡對主要比較組
（baseline_imblearn、random、A_img_k10、B_risk_only、C_img_best、S_img、C_soft_best）在 seed 1–9 × 5 fold 上：
  - 每個 (seed, fold) 只抽樣一次，三種模型用**同一份**抽樣後的訓練資料（CatBoost 設定 = ablation csv，逐 fold 會核對）
  - LightGBM / XGBoost 用 Kaggle notebook 的參數（lgb_params / xgb_params），random_state = seed
  - 集成：同一 fold 內三個模型的驗證預測各轉 percentile rank 後平均（= Kaggle 的 get_model_predictions + /3）
與 Kaggle 的差異：Kaggle 三種模型各用不同的 fold 切法（seed×10+17 / seed×10+88），訓練時對影像分數加 N(0, 0.1) 雜訊；
這裡三種模型共用 fold、不加雜訊（與既有 CatBoost CV 相同），才能逐 fold 集成、只比較抽樣方法。
LightGBM 在本機用 CPU（Kaggle 為 GPU），結果可能有極小差異。

    python tools/build_author_gbdt3.py
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=dl --ExecutePreprocessor.timeout=-1 top-model.author-gbdt3.ipynb
"""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / 'notebooks'
fixes = json.load(open(NB / 'top-model.author-fixes.ipynb'))
abl = json.load(open(NB / 'top-model.author-ablation.ipynb'))
cfix = json.load(open(NB / 'top-model.author-cfixes.ipynb'))


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n').splitlines(keepends=True)}


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(keepends=True)}


def clean(c):
    return dict(c, outputs=[], execution_count=None) if c['cell_type'] == 'code' else c


def find(nb, needle):
    hits = [c for c in nb['cells'] if c['cell_type'] == 'code' and needle in ''.join(c['source'])]
    assert len(hits) == 1, (needle, len(hits))
    return clean(hits[0])


cells = [md(r"""
# 三種 GBDT（CatBoost / LightGBM / XGBoost）＋集成的 CV（author 資料）

Kaggle 提交是三種 GBDT 的 rank 平均，但 ablation CV 只有 CatBoost。這裡對主要比較組重跑 seed 1–9 × 5 fold：
每個 (seed, fold) 抽樣一次，三種模型用同一份訓練資料；集成 = 同一 fold 內三個模型的預測各轉 rank 後平均。
LightGBM / XGBoost 參數同 Kaggle notebook；三種模型共用 fold、不對影像分數加雜訊（與 CatBoost CV 相同）。
""")]
cells += [clean(c) for c in fixes['cells'][1:29]]                  # setup … ablation helpers（make_catboost 等）
cells += [find(abl, 'IMG_LATENT_PATH = ')]                          # cluster_img、IMG_Z
cells += [find(fixes, 'class SoftConfig')]                          # SoftConfig, resample_fold_soft
cells += [find(cfix, 'class CSoftConfig')]                          # CSoftConfig, resample_fold_csoft

cells += [md('---\n## 執行：三種模型共用抽樣，逐 fold 存驗證預測'), code(r"""
import lightgbm as lgb
import xgboost as xgb
from sklearn.cluster import KMeans

df_train['cl_img_k10'] = KMeans(10, n_init=4, random_state=42).fit_predict(IMG_Z)   # 同 top-model.author-metrics.ipynb

# Kaggle notebook 的參數（wb360-aligned-submission-fastall / wb360-bds-*）；random_state 改成每個 seed 不同，LightGBM 用 CPU
LGB_PARAMS = {
    'objective': 'binary', 'verbosity': -1, 'n_iter': 200, 'boosting_type': 'gbdt', 'n_jobs': 16,
    'lambda_l1': 0.08758718919397321, 'lambda_l2': 0.0039689175176025465, 'learning_rate': 0.03231007103195577,
    'max_depth': 4, 'num_leaves': 103, 'colsample_bytree': 0.8329551585827726, 'colsample_bynode': 0.4025961355653304,
    'bagging_fraction': 0.7738954452473223, 'bagging_freq': 4, 'min_data_in_leaf': 85, 'scale_pos_weight': 2.7984184778875543,
}
XGB_PARAMS = {
    'enable_categorical': True, 'tree_method': 'hist', 'device': 'cuda',
    'learning_rate': 0.08501257473292347, 'lambda': 8.879624125465703, 'alpha': 0.6779926606782505, 'max_depth': 6,
    'subsample': 0.6012681388711075, 'colsample_bytree': 0.8437772277074493, 'colsample_bylevel': 0.5476090898823716,
    'colsample_bynode': 0.9928601203635129, 'scale_pos_weight': 3.29440313334688,
}

GBDT3_PRED_PATH = Path('../data/artifacts/ablation_author_gbdt3_oof.parquet')
SEEDS = range(1, 10)
GBDT3_RUN = [
    SamplingConfig('baseline_imblearn', strategy='imblearn'),
    SamplingConfig('random'),
    SamplingConfig('A_img_k10', cluster_col='cl_img_k10', gamma=0.5, risk_frac=0.0),
    SamplingConfig('B_risk_only', risk_frac=1.0),
    SamplingConfig('C_img_best', cluster_col='cluster_img', gamma=0.0, risk_frac=0.5, patient_cap=2.0, neg_ratio=sampling_ratio / 2),
    SoftConfig('S_img', risk_col='risk', alpha=3.0, mix=0.5, ipw=False),
    CSoftConfig('C_soft_best', neg_ratio=sampling_ratio / 2),
]


def resample_any(tr, cols, cfg, random_seed, fold_n):
    # 與各自原本的 CV 函式相同的抽樣（同 seed）
    if getattr(cfg, 'strategy', None) == 'imblearn':
        return Pipeline([
            ('sampler_1', RandomOverSampler(sampling_strategy=cfg.pos_ratio, random_state=random_seed)),
            ('sampler_2', RandomUnderSampler(sampling_strategy=cfg.neg_ratio, random_state=random_seed)),
        ]).fit_resample(tr[cols], tr['target']), None
    wts = None
    if isinstance(cfg, CSoftConfig):
        idx, _ = resample_fold_csoft(tr, cfg, seed=random_seed * 100 + fold_n)
    elif isinstance(cfg, SoftConfig):
        idx, wts, _ = resample_fold_soft(tr, cfg, seed=random_seed * 100 + fold_n)
    else:
        idx, _ = resample_fold(tr, cfg, seed=random_seed * 100 + fold_n)
    return (tr[cols].iloc[idx].reset_index(drop=True), tr['target'].iloc[idx].reset_index(drop=True)), wts


def run_gbdt3(cfg, mc=None):
    mc = ablation_model_config if mc is None else mc
    cols = [c for c in feature_cols if c not in columns_to_drop]
    out = []
    for random_seed in SEEDS:
        t0 = time.time()
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
        for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
            tr = df_train.iloc[train_index].reset_index(drop=True)
            va = df_train.iloc[val_index].reset_index(drop=True)
            (x, y), wts = resample_any(tr, cols, cfg, random_seed, fold_n)
            assert wts is None or np.allclose(wts, 1.0), 'Kaggle 版不加權'   # S_img（ipw=False）回傳全 1 權重
            pred = {}
            clf = make_catboost(mc, random_seed)                      # 同 ablation csv 的 CatBoost
            clf.fit(Pool(x, y.values, cat_features=cat_cols, weight=wts),     # 同原本 run_soft_experiment（全 1）
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
            pred['cb'] = clf.predict_proba(va[cols])[:, 1]
            m = lgb.LGBMClassifier(**LGB_PARAMS, random_state=random_seed).fit(x, y)
            pred['lgb'] = m.predict_proba(va[cols])[:, 1]
            m = xgb.XGBClassifier(**XGB_PARAMS, random_state=random_seed).fit(x, y)
            pred['xgb'] = m.predict_proba(va[cols])[:, 1]
            out.append(pd.DataFrame({'name': cfg.name, 'seed': random_seed, 'fold': fold_n, 'row': val_index,
                                     'target': va['target'].values, **{f'pred_{k}': v for k, v in pred.items()}}))
        _p = pd.concat(out[-5:])
        _m = {k: _p.groupby('fold').apply(lambda d: custom_metric_raw(d[f'pred_{k}'].values, d.target.values)).mean()
              for k in ('cb', 'lgb', 'xgb')}
        print(f'  [{cfg.name}] seed {random_seed}: ' + '  '.join(f'{k} {v:.4f}' for k, v in _m.items())
              + f'  ({time.time() - t0:.0f}s)', flush=True)
    return pd.concat(out, ignore_index=True)


P = pd.read_parquet(GBDT3_PRED_PATH) if GBDT3_PRED_PATH.exists() else pd.DataFrame()
for _cfg in GBDT3_RUN:
    if len(P) and (P['name'] == _cfg.name).any():
        print(f'[{_cfg.name}] cached'); continue
    P = pd.concat([P, run_gbdt3(_cfg)], ignore_index=True)
    P.to_parquet(GBDT3_PRED_PATH)
"""), code(r"""
# 核對：CatBoost 逐 fold pAUC 應與 ablation_benign_sampling_author.csv 相同
_fold = P.groupby(['name', 'seed', 'fold']).apply(lambda d: custom_metric_raw(d.pred_cb.values, d.target.values)).rename('pauc_new')
_abl = load_ablation_results().rename(columns={'random_seed': 'seed'}).set_index(['name', 'seed', 'fold'])['pauc']
_chk = _fold.to_frame().join(_abl, how='left')
_chk['d'] = (_chk.pauc_new - _chk.pauc).abs()
print(_chk.groupby('name').agg(n=('d', 'size'), n_missing=('pauc', lambda s: s.isna().sum()),
                               n_diff=('d', lambda s: (s > 1e-6).sum()), max_abs_diff=('d', 'max'),
                               new=('pauc_new', 'mean'), csv=('pauc', 'mean')).round(5).to_string())
"""), md('---\n## 結果'), code(r"""
P['pred_ens'] = (P.groupby(['name', 'seed', 'fold'])[['pred_cb', 'pred_lgb', 'pred_xgb']].rank(pct=True)).mean(axis=1)
MODELS = ['cb', 'lgb', 'xgb', 'ens']
F = (P.groupby(['name', 'seed', 'fold'])
      .apply(lambda d: pd.Series({m: custom_metric_raw(d[f'pred_{m}'].values, d.target.values) for m in MODELS}))
      .reset_index())
F.to_csv('../data/artifacts/ablation_author_gbdt3_per_fold.csv', index=False)

ORDER = [c.name for c in GBDT3_RUN]
rows = []
for model in MODELS:
    piv = F.pivot_table(index=['seed', 'fold'], columns='name', values=model)
    for name in ORDER:
        r = {'model': model, 'name': name, 'pauc_mean': piv[name].mean(), 'pauc_std': piv[name].std()}
        for ref in ('random', 'baseline_imblearn'):
            if name != ref:
                d = piv[name] - piv[ref]
                r[f'diff_vs_{ref}'] = d.mean(); r[f'win_vs_{ref}'] = (d > 0).mean()
                r[f'p_vs_{ref}'] = ttest_rel(piv[name], piv[ref]).pvalue
        rows.append(r)
S = pd.DataFrame(rows)
S.to_csv('../data/artifacts/ablation_author_gbdt3_summary.csv', index=False)

print('=== pAUC（seed 1–9 × 5 fold 平均）===')
display(S.pivot(index='name', columns='model', values='pauc_mean').loc[ORDER, MODELS].round(4))
print('=== vs random：差值（* p < 0.05）===')
_d = S.pivot(index='name', columns='model', values='diff_vs_random').loc[ORDER, MODELS]
_p = S.pivot(index='name', columns='model', values='p_vs_random').loc[ORDER, MODELS]
display(_d.round(4).astype(str) + np.where(_p < 0.05, '*', ''))
print('=== vs random：paired p ==='); display(_p.round(3))
print('=== vs random：勝率（45 fold）==='); display(S.pivot(index='name', columns='model', values='win_vs_random').loc[ORDER, MODELS].round(2))
print('=== 集成增益（ens − 三個模型中最好的單一模型）===')
_m = S.pivot(index='name', columns='model', values='pauc_mean').loc[ORDER]
display((_m['ens'] - _m[['cb', 'lgb', 'xgb']].max(axis=1)).round(4).rename('ens_gain'))
"""), code(r"""
# 各模型的排名是否一致（Spearman，7 個方法）
_m = S.pivot(index='name', columns='model', values='pauc_mean').loc[ORDER]
display(_m.rank(ascending=False).astype(int))
display(_m.corr(method='spearman').round(2))
""")]

nb = {'cells': cells, 'metadata': fixes['metadata'], 'nbformat': fixes['nbformat'], 'nbformat_minor': fixes['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-gbdt3.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
