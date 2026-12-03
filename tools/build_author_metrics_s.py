"""Build notebooks/top-model.author-metrics-S.ipynb: 6 項指標 for S (= Kaggle wb360-bds-S).

S = SoftConfig('S_img', alpha=3.0, mix=0.5, ipw=False): 修法 2 機率抽樣，與 notebooks/kaggle/make_wb360_bds_fixes.py 的 'S' 相同。
Setup / SoftConfig / resample_fold_soft 沿用 top-model.author-fixes.ipynb；seed 1–5 × 5 fold（同 top-model.author-metrics.ipynb），
逐 fold 記錄 6 項指標到 ablation_author_metrics_S_per_fold.csv，和 baseline_imblearn 同 fold 成對比較。
不寫入 ablation_benign_sampling_author.csv（S_img 的 seed 1–9 pAUC 已在那裡，這裡只拿來核對 pAUC 是否重現）。
"""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / 'notebooks'
fixes = json.load(open(NB / 'top-model.author-fixes.ipynb'))


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n').splitlines(keepends=True)}


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(keepends=True)}


def clean(c):
    return dict(c, outputs=[], execution_count=None) if c['cell_type'] == 'code' else c


cells = [md(r"""
# S（Kaggle `wb360-bds-S`）的 6 項指標（author 資料）

S = 修法 2：機率抽樣 p ∝ (1−λ)/N + λ·rank(risk)^α，λ = 0.5、α = 3，不加 1/p 權重（`SoftConfig('S_img')`）。
指標與 `top-model.author-metrics.ipynb` 相同：pAUC、AUROC、Sens@0.5、Spec / NNT @ 80%·90% sensitivity、Patient top-15 sensitivity。
seed 1–5 × 5 fold，與 baseline_imblearn 同 fold 成對比較。
""")]
cells += [clean(c) for c in fixes['cells'][1:29]]          # setup … run_sampling_experiment
cells += [clean(c) for c in fixes['cells'][31:33]]         # SoftConfig, resample_fold_soft

cells += [md('---\n## 執行'), code(r"""
from sklearn.metrics import roc_curve

def at_sensitivity(y, p, s):
    fpr, tpr, _ = roc_curve(y, p)
    i = np.searchsorted(tpr, s, side='left')          # 第一個 TPR >= s 的門檻
    P, N = y.sum(), len(y) - y.sum()
    tp, fp = tpr[i] * P, fpr[i] * N
    return 1 - fpr[i], (tp + fp) / tp                  # specificity, NNT

def patient_topk_sens(y, p, pid, k=15):
    d = pd.DataFrame({'y': y, 'p': p, 'pid': pid})
    d['r'] = d.groupby('pid')['p'].rank(ascending=False, method='first')
    return d.loc[d.r <= k, 'y'].sum() / d['y'].sum()

def fold_metrics(y, p, pid):
    m = {'pAUC': custom_metric_raw(p, y), 'AUROC': roc_auc_score(y, p), 'Sens@0.5': (p[y == 1] >= 0.5).mean()}
    for s in (0.8, 0.9):
        m[f'Spec@{int(s*100)}'], m[f'NNT@{int(s*100)}'] = at_sensitivity(y, p, s)
    m['PatTop15'] = patient_topk_sens(y, p, pid)
    return m

METRICS_PATH = Path('../data/artifacts/ablation_author_metrics_S_per_fold.csv')
S_CFG = SoftConfig('S_img', risk_col='risk', alpha=3.0, mix=0.5, ipw=False)

def run_metrics_soft(cfg, seeds=range(1, 6), mc=None):
    mc = ablation_model_config if mc is None else mc
    cols = [c for c in feature_cols if c not in columns_to_drop]
    mrows = []
    for random_seed in seeds:
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
        for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
            tr = df_train.iloc[train_index].reset_index(drop=True)
            va = df_train.iloc[val_index].reset_index(drop=True)
            idx, wts, diag = resample_fold_soft(tr, cfg, seed=random_seed * 100 + fold_n)   # 同 run_soft_experiment
            x = tr[cols].iloc[idx].reset_index(drop=True); y = tr['target'].iloc[idx].reset_index(drop=True)
            clf = make_catboost(mc, random_seed)
            clf.fit(Pool(x, y.values, cat_features=cat_cols, weight=wts),
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
            pr = clf.predict_proba(va[cols])[:, 1]
            mrows.append({'name': cfg.name, 'seed': random_seed, 'fold': fold_n,
                          **fold_metrics(va['target'].values, pr, va[group_col].values)})
        print(f"  [{cfg.name}] seed {random_seed}: pAUC {np.mean([r['pAUC'] for r in mrows[-5:]]):.4f}", flush=True)
    M = pd.DataFrame(mrows)
    M.to_csv(METRICS_PATH, index=False)
    return M

MS = run_metrics_soft(S_CFG)
"""), md('---\n## 結果'), code(r"""
# pAUC 是否重現 run_soft_experiment 的結果（同 seed / fold / 抽樣 seed）
abl = load_ablation_results()
chk = abl[(abl.name == 'S_img') & abl.random_seed.between(1, 5)].set_index(['random_seed', 'fold']).pauc
cur = MS.set_index(['seed', 'fold'])['pAUC']; cur.index.names = ['random_seed', 'fold']
print(f'S_img pAUC 重現檢查：max |diff| = {(cur - chk).abs().max():.2e}（n={len(chk)}）')

# 與 §3.9 其他設定合併：reference 來自 top-model.author-metrics，C 系來自 top-model.author-cfixes（皆 seed 1–5）
METRICS = ['pAUC', 'AUROC', 'Sens@0.5', 'Spec@80', 'Spec@90', 'NNT@80', 'NNT@90', 'PatTop15']
Mref = pd.read_csv('../data/artifacts/ablation_author_metrics_per_fold.csv')
Mc = pd.read_csv('../data/artifacts/ablation_author_cfixes_metrics_per_fold.csv')
MM = pd.concat([Mref, Mc[Mc.seed <= 5], MS], ignore_index=True)
order = ['baseline_imblearn', 'random', 'S_img'] + [n for n in MM.name.unique() if n not in ('baseline_imblearn', 'random', 'S_img')]
print('\n=== 6 指標平均（seed 1–5 × 5 fold）===')
mean = MM.groupby('name')[METRICS].mean().loc[order]
display(mean.round(4))
ref = MM[MM.name == 'baseline_imblearn'].set_index(['seed', 'fold'])
out = {}
for n in order[1:]:
    c = MM[MM.name == n].set_index(['seed', 'fold']).loc[ref.index]
    for m in METRICS:
        out[(n, m)] = {'diff': (c[m] - ref[m]).mean(), 'p': ttest_rel(c[m], ref[m]).pvalue}
D = pd.DataFrame(out).T
print('=== vs baseline_imblearn：差值 ==='); display(D['diff'].unstack().loc[order[1:], METRICS].round(4))
print('=== vs baseline_imblearn：paired p ==='); display(D['p'].unstack().loc[order[1:], METRICS].round(3))
D.loc['S_img'].to_csv('../data/artifacts/ablation_author_metrics_S_vs_baseline.csv')
""")]

nb = {'cells': cells, 'metadata': fixes['metadata'], 'nbformat': fixes['nbformat'], 'nbformat_minor': fixes['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-metrics-S.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
