"""Build notebooks/top-model.author-gbdt3-more.ipynb: 其餘只跑過 CatBoost 的 author 抽樣設定，改成三種 GBDT + 集成重跑。

top-model.author-gbdt3.ipynb 已涵蓋主要 7 組（baseline_imblearn、random、A_img_k10、B_risk_only、C_img_best、S_img、C_soft_best）。
這裡補上 ablation_benign_sampling_author.csv 其餘 14 組與 §3.10 的 4 組 Dirichlet：
  §3.1  C_img
  §3.7  B_cap、B_tab、B_tab_cap、S_img_ipw、S_img_ipw_cap、S_tab_ipw_cap
  §3.8  C_tab_best、C_tab_b1、C_soft_b1、C_soft_tab_best
  預算   random_b2、random_b4、C_img_best_b1（top-model.author-budget.ipynb）
  §3.10 P_dir_a2、P_dir_a05、F_dir_a2、F_dir_a05
設定、抽樣 seed（random_seed*100+fold）、CatBoost 參數都和原本的 notebook 相同；LightGBM / XGBoost 參數與做法同 gbdt3
（每個 (seed, fold) 抽樣一次，三個模型共用；集成 = fold 內 rank 平均）。IPW 設定（S_*_ipw*）的樣本權重三個模型都會用。
OOF 存到 data/artifacts/ablation_author_gbdt3_more_oof.parquet（欄位同 gbdt3 OOF），指標由 tools/gbdt3_metrics.py 計算。

    python tools/build_author_gbdt3_more.py
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=dl --ExecutePreprocessor.timeout=-1 top-model.author-gbdt3-more.ipynb
    cd .. && python tools/gbdt3_metrics.py
"""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / 'notebooks'
fixes = json.load(open(NB / 'top-model.author-fixes.ipynb'))
abl = json.load(open(NB / 'top-model.author-ablation.ipynb'))
cfix = json.load(open(NB / 'top-model.author-cfixes.ipynb'))
dirn = json.load(open(NB / 'top-model.author-dirichlet.ipynb'))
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


_run = ''.join(find(gbdt3, 'LGB_PARAMS = {')['source'])
PARAMS = _run[_run.index('LGB_PARAMS = {'):_run.index("GBDT3_PRED_PATH")].rstrip()

cells = [md(r"""
# 其餘 author 抽樣設定：三種 GBDT（CatBoost / LightGBM / XGBoost）＋集成

`top-model.author-gbdt3.ipynb` 只重跑了主要 7 組。這裡把其餘只用 CatBoost 跑過的 18 組（§3.1 C_img、§3.7 修法、§3.8 C 為底的修法、
預算實驗、§3.10 Dirichlet）用同樣方式重跑：seed 1–9 × 5 fold，每個 (seed, fold) 抽樣一次、三個模型共用，集成 = fold 內 rank 平均。
CatBoost 逐 fold pAUC 會和原本的結果核對。
""")]
cells += [clean(c) for c in fixes['cells'][1:29]]                  # setup … ablation helpers（make_catboost、SamplingConfig 等）
cells += [find(abl, 'IMG_LATENT_PATH = ')]                          # cluster_img
cells += [find(fixes, 'class SoftConfig')]                          # SoftConfig, resample_fold_soft
cells += [find(cfix, 'TAB_RISK_PATH = ')]                           # risk_tab（讀快取）
cells += [find(cfix, 'class CSoftConfig')]                          # CSoftConfig, resample_fold_csoft
cells += [find(dirn, "df_train['cluster_feat'] =")]                 # cluster_feat
cells += [find(dirn, 'class DirConfig')]                            # DirConfig, resample_fold_dir

cells += [md('---\n## 執行：三種模型共用抽樣，逐 fold 存驗證預測'), code(r"""
import lightgbm as lgb
import xgboost as xgb

""" + PARAMS + r"""

MORE_PRED_PATH = Path('../data/artifacts/ablation_author_gbdt3_more_oof.parquet')
SEEDS = range(1, 10)
C_BEST = dict(cluster_col='cluster_img', gamma=0.0, risk_frac=0.5, patient_cap=2.0)
MORE_RUN = [
    # §3.1
    SamplingConfig('C_img', cluster_col='cluster_img', gamma=0.5, risk_frac=1.0, patient_cap=2.0),
    # §3.7
    SamplingConfig('B_cap', risk_frac=1.0, patient_cap=2.0),
    SamplingConfig('B_tab', risk_frac=1.0, risk_col='risk_tab'),
    SamplingConfig('B_tab_cap', risk_frac=1.0, risk_col='risk_tab', patient_cap=2.0),
    SoftConfig('S_img_ipw', risk_col='risk', alpha=3.0, mix=0.5, ipw=True),
    SoftConfig('S_img_ipw_cap', risk_col='risk', alpha=3.0, mix=0.5, ipw=True, patient_cap=2.0),
    SoftConfig('S_tab_ipw_cap', risk_col='risk_tab', alpha=3.0, mix=0.5, ipw=True, patient_cap=2.0),
    # §3.8
    SamplingConfig('C_tab_best', cluster_col='cluster_img', gamma=0.0, risk_frac=0.5, patient_cap=2.0, risk_col='risk_tab', neg_ratio=sampling_ratio / 2),
    SamplingConfig('C_tab_b1', cluster_col='cluster_img', gamma=0.0, risk_frac=0.5, patient_cap=2.0, risk_col='risk_tab'),
    CSoftConfig('C_soft_b1'),
    CSoftConfig('C_soft_tab_best', risk_col='risk_tab', neg_ratio=sampling_ratio / 2),
    # 預算（top-model.author-budget.ipynb）
    SamplingConfig('random_b2', neg_ratio=sampling_ratio / 2),
    SamplingConfig('C_img_best_b1', **C_BEST),
    # §3.10 Dirichlet
    DirConfig('P_dir_a2', group_col='patient_id', conc=2.0),
    DirConfig('P_dir_a05', group_col='patient_id', conc=0.5),
    DirConfig('F_dir_a2', group_col='cluster_feat', conc=2.0),
    DirConfig('F_dir_a05', group_col='cluster_feat', conc=0.5),
    # 全部良性（訓練集最大，放最後）
    SamplingConfig('random_b4', neg_ratio=sampling_ratio / 4),
]


def resample_more(tr, cols, cfg, random_seed, fold_n):
    # 與各自原本的 CV 函式相同的抽樣（同 seed）；回傳 (x, y), 樣本權重（None = 不加權）
    s = random_seed * 100 + fold_n
    wts = None
    if isinstance(cfg, CSoftConfig):
        idx, _ = resample_fold_csoft(tr, cfg, seed=s)
    elif isinstance(cfg, SoftConfig):
        idx, wts, _ = resample_fold_soft(tr, cfg, seed=s)
    elif isinstance(cfg, DirConfig):
        idx, _ = resample_fold_dir(tr, cfg, seed=s)
    else:
        idx, _ = resample_fold(tr, cfg, seed=s)
    return (tr[cols].iloc[idx].reset_index(drop=True), tr['target'].iloc[idx].reset_index(drop=True)), wts


def run_more(cfg, mc=None):
    mc = ablation_model_config if mc is None else mc
    cols = [c for c in feature_cols if c not in columns_to_drop]
    out = []
    for random_seed in SEEDS:
        t0 = time.time()
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
        for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
            tr = df_train.iloc[train_index].reset_index(drop=True)
            va = df_train.iloc[val_index].reset_index(drop=True)
            (x, y), wts = resample_more(tr, cols, cfg, random_seed, fold_n)
            pred = {}
            clf = make_catboost(mc, random_seed)                      # 同原本的 CatBoost（Soft 設定帶權重）
            clf.fit(Pool(x, y.values, cat_features=cat_cols, weight=wts),
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
            pred['cb'] = clf.predict_proba(va[cols])[:, 1]
            m = lgb.LGBMClassifier(**LGB_PARAMS, random_state=random_seed).fit(x, y, sample_weight=wts)
            pred['lgb'] = m.predict_proba(va[cols])[:, 1]
            m = xgb.XGBClassifier(**XGB_PARAMS, random_state=random_seed).fit(x, y, sample_weight=wts)
            pred['xgb'] = m.predict_proba(va[cols])[:, 1]
            out.append(pd.DataFrame({'name': cfg.name, 'seed': random_seed, 'fold': fold_n, 'row': val_index,
                                     'target': va['target'].values, **{f'pred_{k}': v for k, v in pred.items()}}))
        _p = pd.concat(out[-5:])
        _m = {k: _p.groupby('fold').apply(lambda d: custom_metric_raw(d[f'pred_{k}'].values, d.target.values)).mean()
              for k in ('cb', 'lgb', 'xgb')}
        print(f'  [{cfg.name}] seed {random_seed}: ' + '  '.join(f'{k} {v:.4f}' for k, v in _m.items())
              + f'  ({time.time() - t0:.0f}s)', flush=True)
    return pd.concat(out, ignore_index=True)


P = pd.read_parquet(MORE_PRED_PATH) if MORE_PRED_PATH.exists() else pd.DataFrame()
for _cfg in MORE_RUN:
    if len(P) and (P['name'] == _cfg.name).any():
        print(f'[{_cfg.name}] cached'); continue
    P = pd.concat([P, run_more(_cfg)], ignore_index=True)
    P.to_parquet(MORE_PRED_PATH)
"""), code(r"""
# 核對：CatBoost 逐 fold pAUC vs 原本的結果（ablation csv；Dirichlet 用 ablation_author_dirichlet_per_fold.csv）
_fold = P.groupby(['name', 'seed', 'fold']).apply(lambda d: custom_metric_raw(d.pred_cb.values, d.target.values)).rename('pauc_new')
_abl = load_ablation_results().rename(columns={'random_seed': 'seed'})[['name', 'seed', 'fold', 'pauc']]
_dir = pd.read_csv('../data/artifacts/ablation_author_dirichlet_per_fold.csv')[['name', 'seed', 'fold', 'pauc']]
_ref = pd.concat([_abl, _dir[_dir.name.str.contains('_dir_')]]).set_index(['name', 'seed', 'fold'])['pauc']
_chk = _fold.to_frame().join(_ref, how='left')
_chk['d'] = (_chk.pauc_new - _chk.pauc).abs()
print(_chk.groupby('name').agg(n=('d', 'size'), n_missing=('pauc', lambda s: s.isna().sum()),
                               n_diff=('d', lambda s: (s > 1e-6).sum()), max_abs_diff=('d', 'max'),
                               new=('pauc_new', 'mean'), orig=('pauc', 'mean')).round(5).to_string())
"""), md('---\n## pAUC 摘要（完整指標見 `tools/gbdt3_metrics.py`）'), code(r"""
P['pred_ens'] = P.groupby(['name', 'seed', 'fold'])[['pred_cb', 'pred_lgb', 'pred_xgb']].rank(pct=True).mean(axis=1)
MODELS = ['cb', 'lgb', 'xgb', 'ens']
F = (P.groupby(['name', 'seed', 'fold'])
      .apply(lambda d: pd.Series({m: custom_metric_raw(d[f'pred_{m}'].values, d.target.values) for m in MODELS}))
      .reset_index())
display(F.groupby('name')[MODELS].mean().loc[[c.name for c in MORE_RUN]].round(4))
""")]

nb = {'cells': cells, 'metadata': fixes['metadata'], 'nbformat': fixes['nbformat'], 'nbformat_minor': fixes['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-gbdt3-more.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
