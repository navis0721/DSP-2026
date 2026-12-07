"""Build notebooks/top-model.author-pooled.ipynb: pooled-OOF pAUC vs per-fold mean pAUC (author 資料).

ablation csv 只存逐 fold 的 pAUC（每個 seed × fold 各算一次再平均）。這裡重跑 random / S_img / C_soft_best
（seed 1–9 × 5 fold，抽樣 seed、CatBoost 設定與原本相同），把每列的 OOF 預測存到 ablation_author_pooled_oof.parquet，
再和既有的 ablation_author_dirichlet_oof.parquet（baseline_imblearn、random、Dirichlet，seed 1–9）一起比較：
  fold_mean   : 逐 fold pAUC 的平均（現行做法）
  pooled      : 每個 seed 把 5 個 fold 的 OOF 合起來算一次 pAUC，再對 seed 平均
  pooled_rank : 同上，但先把每個 fold 的預測轉成 fold 內 percentile rank（去掉 fold 間的分數尺度差異）
  seed_ens    : 每列對 seed 平均預測後算一次 pAUC
逐 fold pAUC 會與 ablation_benign_sampling_author.csv 核對（應完全重現）；不寫入該 csv。

    python tools/build_author_pooled.py
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=dl --ExecutePreprocessor.timeout=-1 top-model.author-pooled.ipynb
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
# Pooled OOF pAUC vs 逐 fold 平均 pAUC（author 資料）

現行 CV 數字 = 每個 seed × fold 各算 pAUC 再平均（45 個值）。這裡另算 **pooled OOF**：同一個 seed 的 5 個 fold
OOF 預測合起來算一次 pAUC，再對 9 個 seed 平均。`pooled_rank` 先把每個 fold 的預測轉成 fold 內 rank 再合併，
用來看 pooled 與逐 fold 的差距是否只來自 fold 間的分數尺度（calibration）差異。

重跑 random、S_img（= Kaggle `wb360-bds-S`）、C_soft_best（= Kaggle `wb360-bds-Csoft`），seed 1–9 × 5 fold，
設定與 ablation csv 完全相同（逐 fold pAUC 會核對）；baseline_imblearn 與 Dirichlet 取自 ablation_author_dirichlet_oof.parquet。
""")]
cells += [clean(c) for c in fixes['cells'][1:29]]                  # setup … ablation helpers
cells += [find(abl, 'IMG_LATENT_PATH = ')]                    # image clusters -> cluster_img
cells += [find(fixes, 'class SoftConfig')]                          # SoftConfig, resample_fold_soft
cells += [find(cfix, 'class CSoftConfig')]                          # CSoftConfig, resample_fold_csoft

cells += [md('---\n## 執行：逐 fold 存 OOF 預測'), code(r"""
POOLED_PRED_PATH = Path('../data/artifacts/ablation_author_pooled_oof.parquet')
SEEDS = range(1, 10)
POOLED_RUN = [
    SamplingConfig('random'),
    SoftConfig('S_img', risk_col='risk', alpha=3.0, mix=0.5, ipw=False),
    CSoftConfig('C_soft_best', neg_ratio=sampling_ratio / 2),
]


def run_pooled(cfg, mc=None):
    mc = ablation_model_config if mc is None else mc
    cols = [c for c in feature_cols if c not in columns_to_drop]
    preds = []
    for random_seed in SEEDS:
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
        for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
            tr = df_train.iloc[train_index].reset_index(drop=True)
            va = df_train.iloc[val_index].reset_index(drop=True)
            wts = None
            if isinstance(cfg, CSoftConfig):
                idx, _ = resample_fold_csoft(tr, cfg, seed=random_seed * 100 + fold_n)
            elif isinstance(cfg, SoftConfig):
                idx, wts, _ = resample_fold_soft(tr, cfg, seed=random_seed * 100 + fold_n)
            else:
                idx, _ = resample_fold(tr, cfg, seed=random_seed * 100 + fold_n)
            x = tr[cols].iloc[idx].reset_index(drop=True); y = tr['target'].iloc[idx].reset_index(drop=True)
            clf = make_catboost(mc, random_seed)
            clf.fit(Pool(x, y.values, cat_features=cat_cols, weight=wts),
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
            preds.append(pd.DataFrame({'name': cfg.name, 'seed': random_seed, 'fold': fold_n, 'row': val_index,
                                       'target': va['target'].values, 'pred': clf.predict_proba(va[cols])[:, 1]}))
        _p = pd.concat(preds[-5:])
        print(f'  [{cfg.name}] seed {random_seed}: fold-mean pAUC '
              f'{_p.groupby("fold").apply(lambda d: custom_metric_raw(d.pred.values, d.target.values)).mean():.4f}', flush=True)
    return pd.concat(preds, ignore_index=True)


P = pd.read_parquet(POOLED_PRED_PATH) if POOLED_PRED_PATH.exists() else pd.DataFrame()
for _cfg in POOLED_RUN:
    if len(P) and (P['name'] == _cfg.name).any():
        print(f'[{_cfg.name}] cached'); continue
    P = pd.concat([P, run_pooled(_cfg)], ignore_index=True)
    P.to_parquet(POOLED_PRED_PATH)
"""), code(r"""
# 核對：逐 fold pAUC 應與 ablation_benign_sampling_author.csv 相同（同 seed / fold / 抽樣 seed / CatBoost seed）
_fold = P.groupby(['name', 'seed', 'fold']).apply(lambda d: custom_metric_raw(d.pred.values, d.target.values)).rename('pauc_new')
_abl = load_ablation_results().rename(columns={'random_seed': 'seed'}).set_index(['name', 'seed', 'fold'])['pauc']
_chk = _fold.to_frame().join(_abl, how='left')
print(_chk.assign(d=(_chk.pauc_new - _chk.pauc).abs()).groupby('name').agg(n=('d', 'size'), n_missing=('pauc', lambda s: s.isna().sum()),
                                                                           max_abs_diff=('d', 'max')).to_string())
"""), md('---\n## 結果：逐 fold 平均 vs pooled OOF'), code(r"""
def pauc_of(d, col='pred'):
    return custom_metric_raw(d[col].values, d['target'].values)

DIR = pd.read_parquet('../data/artifacts/ablation_author_dirichlet_oof.parquet')
ALL = pd.concat([P.assign(src='pooled_oof'), DIR[DIR.name != 'random'].assign(src='dirichlet_oof')], ignore_index=True)
assert ALL.groupby(['name', 'seed', 'row']).size().max() == 1
ALL['prank'] = ALL.groupby(['name', 'seed', 'fold'])['pred'].rank(pct=True)

per_fold = ALL.groupby(['name', 'seed', 'fold']).apply(pauc_of).rename('pauc').reset_index()
per_seed = pd.DataFrame({
    'fold_mean': per_fold.groupby(['name', 'seed']).pauc.mean(),
    'pooled': ALL.groupby(['name', 'seed']).apply(pauc_of),
    'pooled_rank': ALL.groupby(['name', 'seed']).apply(lambda d: pauc_of(d, 'prank')),
}).reset_index()
ens = ALL.groupby(['name', 'row']).agg(pred=('pred', 'mean'), target=('target', 'first')).groupby('name').apply(pauc_of)

REF = 'random'
ref = per_seed[per_seed.name == REF].set_index('seed')
ref_f = per_fold[per_fold.name == REF].set_index(['seed', 'fold']).pauc
rows = []
for name, g in per_seed.groupby('name'):
    g = g.set_index('seed')
    f = per_fold[per_fold.name == name].set_index(['seed', 'fold']).pauc
    d_pool = g.pooled - ref.pooled
    rows.append({'name': name, 'n_seeds': len(g),
                 'fold_mean': f.mean(), 'fold_std': f.std(),
                 'pooled_mean': g.pooled.mean(), 'pooled_std': g.pooled.std(),
                 'pooled_rank_mean': g.pooled_rank.mean(), 'seed_ens': ens[name],
                 'd_fold_vs_random': (f - ref_f).mean(),
                 'p_fold_vs_random': ttest_rel(f, ref_f).pvalue if name != REF else np.nan,
                 'd_pooled_vs_random': d_pool.mean(),
                 'p_pooled_vs_random': ttest_rel(g.pooled, ref.pooled).pvalue if name != REF else np.nan,
                 'pooled_win_seeds': int((d_pool > 0).sum())})
S = pd.DataFrame(rows).set_index('name').sort_values('fold_mean', ascending=False)
S['rank_fold'] = S.fold_mean.rank(ascending=False).astype(int)
S['rank_pooled'] = S.pooled_mean.rank(ascending=False).astype(int)
S.to_csv('../data/artifacts/ablation_author_pooled_pauc.csv')
per_seed.to_csv('../data/artifacts/ablation_author_pooled_pauc_per_seed.csv', index=False)
print('seed 1–9；d_* / p_* = 與 random 同 seed（pooled）或同 seed×fold（fold）配對')
display(S.round(4))
print('\n每個 seed 的 pooled pAUC')
display(per_seed.pivot(index='seed', columns='name', values='pooled')[S.index].round(4))
""")]

nb = {'cells': cells, 'metadata': fixes['metadata'], 'nbformat': fixes['nbformat'], 'nbformat_minor': fixes['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-pooled.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
