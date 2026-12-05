"""Build notebooks/top-model.author-ext-soft.ipynb: S_img 抽樣 + 外部特徵（CI5 發生率、ITA 膚色），三種 GBDT + 集成（author 資料）。

§6 的外部特徵實驗只用 baseline_imblearn 抽樣、CatBoost 單模型。這裡改成：
  - 抽樣：S_img（SoftConfig alpha=3, mix=0.5, 不加權）
  - 特徵：原特徵 + {inc_rate}、{ita_*}、{inc_rate + ita_*}（定義同 tools/external_features.py / §6）
  - 模型：CatBoost / LightGBM / XGBoost，設定與 top-model.author-gbdt3.ipynb 完全相同；集成 = fold 內 rank 平均
抽樣只依列與 risk、seed 決定，與特徵欄位無關，所以和 ablation_author_gbdt3_oof.parquet 中的 S_img / baseline_imblearn
用的是同一份訓練列，可逐 fold 配對比較（差別只在多了外部特徵）。
OOF 存到 data/artifacts/ablation_author_ext_soft_oof.parquet（欄位同 gbdt3 OOF）；只看 pAUC（tools/gbdt3_metrics.py 只對這幾組算 pAUC）。

    python tools/build_author_ext_soft.py
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=dl --ExecutePreprocessor.timeout=-1 top-model.author-ext-soft.ipynb
    cd .. && python tools/gbdt3_metrics.py
"""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / 'notebooks'
fixes = json.load(open(NB / 'top-model.author-fixes.ipynb'))
gbdt3 = json.load(open(NB / 'top-model.author-gbdt3.ipynb'))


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


# 從 gbdt3 notebook 取 LGB_PARAMS / XGB_PARAMS 原文，確保設定一致
_run = ''.join(find(gbdt3, 'LGB_PARAMS = {')['source'])
PARAMS = _run[_run.index('LGB_PARAMS = {'):_run.index("GBDT3_PRED_PATH")].rstrip()

cells = [md(r"""
# S_img + 外部特徵（CI5 發生率、ITA 膚色）：三種 GBDT ＋ 集成（author 資料）

§6 的外部特徵只在 baseline_imblearn + CatBoost 上測過。這裡用 S_img 抽樣（= Kaggle `wb360-bds-S`）加上
`inc_rate`、`ita_*`、兩者合併，seed 1–9 × 5 fold，CatBoost / LightGBM / XGBoost（設定同 `top-model.author-gbdt3.ipynb`）
與 fold 內 rank 平均集成。只看 pAUC。
不加外部特徵的 S_img / baseline_imblearn 取自 `ablation_author_gbdt3_oof.parquet`（同一份抽樣，可逐 fold 配對）。
""")]
cells += [clean(c) for c in fixes['cells'][1:29]]                  # setup … ablation helpers（make_catboost 等）
cells += [find(fixes, 'class SoftConfig')]                          # SoftConfig, resample_fold_soft

cells += [md('---\n## 外部特徵'), code(r"""
import sys
sys.path.insert(0, '../tools')
from external_features import add_external_features

df_train = add_external_features(df_train)
EXT = {
    'inc_rate': ['inc_rate'],
    'ita': ['ita_ext', 'ita_patient_med', 'ita_patient_hrank', 'ita_patient_dev'],
}
display(df_train[sum(EXT.values(), [])].describe().T.round(3))
""")]

cells += [md('---\n## 執行：三種模型共用抽樣，逐 fold 存驗證預測'), code(r"""
import lightgbm as lgb
import xgboost as xgb

""" + PARAMS + r"""

EXT_SOFT_PRED_PATH = Path('../data/artifacts/ablation_author_ext_soft_oof.parquet')
SEEDS = range(1, 10)
BASE_COLS = [c for c in feature_cols if c not in columns_to_drop]
S_CFG = SoftConfig('S_img', risk_col='risk', alpha=3.0, mix=0.5, ipw=False)
RUNS = [   # (結果名稱, 抽樣設定, 外部特徵)
    ('S_img+inc_rate', S_CFG, EXT['inc_rate']),
    ('S_img+ita', S_CFG, EXT['ita']),
    ('S_img+inc_rate+ita', S_CFG, EXT['inc_rate'] + EXT['ita']),
]


def resample_cols(tr, cols, cfg, random_seed, fold_n):
    # 與 gbdt3 的 resample_any 相同（同 seed）；只差在取的欄位多了外部特徵
    idx, wts, _ = resample_fold_soft(tr, cfg, seed=random_seed * 100 + fold_n)
    assert np.allclose(wts, 1.0)
    return (tr[cols].iloc[idx].reset_index(drop=True), tr['target'].iloc[idx].reset_index(drop=True)), wts


def run_ext_gbdt3(name, cfg, ext, mc=None):
    mc = ablation_model_config if mc is None else mc
    cols = BASE_COLS + ext
    out = []
    for random_seed in SEEDS:
        t0 = time.time()
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
        for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
            tr = df_train.iloc[train_index].reset_index(drop=True)
            va = df_train.iloc[val_index].reset_index(drop=True)
            (x, y), wts = resample_cols(tr, cols, cfg, random_seed, fold_n)
            pred = {}
            clf = make_catboost(mc, random_seed)
            clf.fit(Pool(x, y.values, cat_features=cat_cols, weight=wts),
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
            pred['cb'] = clf.predict_proba(va[cols])[:, 1]
            m = lgb.LGBMClassifier(**LGB_PARAMS, random_state=random_seed).fit(x, y)
            pred['lgb'] = m.predict_proba(va[cols])[:, 1]
            m = xgb.XGBClassifier(**XGB_PARAMS, random_state=random_seed).fit(x, y)
            pred['xgb'] = m.predict_proba(va[cols])[:, 1]
            out.append(pd.DataFrame({'name': name, 'seed': random_seed, 'fold': fold_n, 'row': val_index,
                                     'target': va['target'].values, **{f'pred_{k}': v for k, v in pred.items()}}))
        _p = pd.concat(out[-5:])
        _m = {k: _p.groupby('fold').apply(lambda d: custom_metric_raw(d[f'pred_{k}'].values, d.target.values)).mean()
              for k in ('cb', 'lgb', 'xgb')}
        print(f'  [{name}] seed {random_seed}: ' + '  '.join(f'{k} {v:.4f}' for k, v in _m.items())
              + f'  ({time.time() - t0:.0f}s)', flush=True)
    return pd.concat(out, ignore_index=True)


P = pd.read_parquet(EXT_SOFT_PRED_PATH) if EXT_SOFT_PRED_PATH.exists() else pd.DataFrame()
if len(P):
    P = P[P['name'].isin([r[0] for r in RUNS])].reset_index(drop=True)   # 只保留 S_img 的外部特徵實驗
for _name, _cfg, _ext in RUNS:
    if len(P) and (P['name'] == _name).any():
        print(f'[{_name}] cached'); continue
    P = pd.concat([P, run_ext_gbdt3(_name, _cfg, _ext)], ignore_index=True)
    P.to_parquet(EXT_SOFT_PRED_PATH)
"""), md('---\n## pAUC 摘要（完整指標見 `tools/gbdt3_metrics.py`）'), code(r"""
G = pd.read_parquet('../data/artifacts/ablation_author_gbdt3_oof.parquet')
G = G[G.name.isin(['baseline_imblearn', 'random', 'S_img'])]
A = pd.concat([G, P], ignore_index=True)
A['pred_ens'] = A.groupby(['name', 'seed', 'fold'])[['pred_cb', 'pred_lgb', 'pred_xgb']].rank(pct=True).mean(axis=1)
MODELS = ['cb', 'lgb', 'xgb', 'ens']
F = (A.groupby(['name', 'seed', 'fold'])
      .apply(lambda d: pd.Series({m: custom_metric_raw(d[f'pred_{m}'].values, d.target.values) for m in MODELS}))
      .reset_index())
ORDER = ['baseline_imblearn', 'random', 'S_img'] + [r[0] for r in RUNS]
print('=== pAUC（seed 1–9 × 5 fold 平均）===')
display(F.groupby('name')[MODELS].mean().loc[ORDER].round(4))
for ref in ('S_img', 'baseline_imblearn'):
    print(f'=== 集成 pAUC vs {ref}（差值 / paired p / 勝率）===')
    piv = F.pivot_table(index=['seed', 'fold'], columns='name', values='ens')
    display(pd.DataFrame({n: {'diff': (piv[n] - piv[ref]).mean(), 'p': ttest_rel(piv[n], piv[ref]).pvalue,
                              'win': ((piv[n] - piv[ref]) > 0).mean()} for n in ORDER if n != ref}).T.round(4))
""")]

nb = {'cells': cells, 'metadata': fixes['metadata'], 'nbformat': fixes['nbformat'], 'nbformat_minor': fixes['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-ext-soft.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
