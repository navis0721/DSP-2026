"""Build notebooks/top-model.author-cfixes.ipynb: C（cluster 配額 + 病人上限）為底，只改群內挑選方法。

  C_tab_*  : 群內排序分數改成 tabular-only OOF（risk_tab，修法 1）
  C_soft_* : 群內改成依 risk 的機率抽樣（修法 2，同 S 的 p ∝ (1−λ)/n_c + λ·rank^α），不加 1/p 權重
Setup / risk_tab / SoftConfig 沿用 top-model.author-fixes.ipynb；結果寫入同一個 ablation_benign_sampling_author.csv，
另外逐 fold 算 6 個指標（同 top-model.author-metrics.ipynb）。
"""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / 'notebooks'
fixes = json.load(open(NB / 'top-model.author-fixes.ipynb'))
abl = json.load(open(NB / 'top-model.author-ablation.ipynb'))


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n').splitlines(keepends=True)}


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(keepends=True)}


def clean(c):
    return dict(c, outputs=[], execution_count=None) if c['cell_type'] == 'code' else c


cells = [md(r"""
# 以 C 為底的修法：群內改用 tabular 分數或機率抽樣（author 資料）

保留 C_img_best 的 **影像 cluster 配額（29 群、γ=0）＋ 病人上限 2×**，只換「每群配額內怎麼挑」：

| 設定 | 群內挑選 | 預算 |
|---|---|---|
| `C_tab_best` | 一半依 **risk_tab**（tabular-only OOF）取最高、一半隨機 | 2×（同 C_img_best） |
| `C_tab_b1` | 同上 | 1×（同 random） |
| `C_soft_best` | **機率抽樣**：p ∝ (1−λ)/n_c + λ·rank_c(risk)^α，λ=0.5、α=3（同 S_img，但在每群內、配額內） | 2× |
| `C_soft_b1` | 同上 | 1× |
| `C_soft_tab_best` | 機率抽樣，但用 risk_tab | 2× |

Reference（csv 中已有，seed 1–9 × 5 fold）：baseline_imblearn、random、C_img_best、S_img、B_tab。
""")]
cells += [clean(c) for c in fixes['cells'][1:29]]          # setup … run_sampling_experiment
cells += [clean(abl['cells'][29])]                          # image clusters -> cluster_img
cells += [clean(c) for c in fixes['cells'][29:33]]          # risk_tab, SoftConfig

cells += [md('---\n## C + 群內機率抽樣'), code(r"""
@dataclass(frozen=True)
class CSoftConfig:
    name: str
    strategy: str = 'csoft'
    cluster_col: str = 'cluster_img'
    gamma: float = 0.0
    risk_col: str = 'risk'
    alpha: float = 3.0
    mix: float = 0.5
    patient_cap: Optional[float] = 2.0
    pos_ratio: float = 0.003
    neg_ratio: float = sampling_ratio


def _clip_redistribute(p, target):
    # 把 >1 的機率壓到 1，多出來的按比例分給其餘列，總和維持 target
    p = p.copy()
    for _ in range(100):
        over = p > 1
        if not over.any():
            break
        p[over] = 1.0
        free = ~over
        if not free.any() or p[free].sum() == 0:
            break
        p[free] *= (target - over.sum()) / p[free].sum()
    return np.minimum(p, 1.0)


def csoft_probs(ben, cfg, n_budget):
    clusters = ben[cfg.cluster_col].to_numpy()
    _, cl_idx, sizes = np.unique(clusters, return_inverse=True, return_counts=True)
    quotas = allocate_quotas(sizes, n_budget, cfg.gamma)
    risk = ben[cfg.risk_col].to_numpy()
    p = np.zeros(len(ben))
    for c in range(len(sizes)):
        idx = np.where(cl_idx == c)[0]
        if quotas[c] >= len(idx):
            p[idx] = 1.0
            continue
        w = pd.Series(risk[idx]).rank(pct=True).to_numpy() ** cfg.alpha      # 群內 rank
        pc = quotas[c] * ((1 - cfg.mix) / len(idx) + cfg.mix * w / w.sum())
        p[idx] = _clip_redistribute(pc, quotas[c])
    if cfg.patient_cap is not None:                                          # 同 soft_probs 的病人上限
        pats = pd.factorize(ben['patient_id'])[0]
        cap = max(1.0, cfg.patient_cap * n_budget / (pats.max() + 1))
        for _ in range(50):
            s = np.bincount(pats, weights=p)
            over = s[pats] > cap * (1 + 1e-6)
            if not over.any():
                break
            p = np.where(over, p * cap / s[pats], p)
            free = ~over & (p < 1)
            p[free] *= (n_budget - p[~free].sum()) / p[free].sum()
            p = np.minimum(p, 1.0)
    return p, cl_idx


def resample_fold_csoft(tr, cfg, seed):
    y = tr['target'].to_numpy()
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos_os, n_budget = imblearn_counts(len(pos), len(neg), cfg.pos_ratio, cfg.neg_ratio)
    rng = np.random.default_rng(seed)
    extra_pos = rng.choice(pos, n_pos_os - len(pos), replace=True)
    ben = tr.iloc[neg]
    p, cl_idx = csoft_probs(ben, cfg, n_budget)
    take = rng.random(len(neg)) < p
    pat_cnt = pd.Series(ben['patient_id'].values[take]).value_counts()
    diag = {
        'n_benign_selected': int(take.sum()),
        'max_per_patient': int(pat_cnt.max()),
        'n_patients_used': int(len(pat_cnt)),
        'n_clusters_used': int(len(np.unique(cl_idx[take]))),
        'risk_selected_mean': float(ben['risk'].values[take].mean()),
        'risk_benign_mean': float(ben['risk'].mean()),
        'p_min_ratio': float(p.min() * len(neg) / n_budget),
    }
    return np.concatenate([pos, extra_pos, neg[take]]), diag
"""), md('---\n## 執行（pAUC 寫入 ablation csv，另存 6 個指標）'), code(r"""
from sklearn.metrics import roc_curve

def at_sensitivity(y, p, s):
    fpr, tpr, _ = roc_curve(y, p)
    i = np.searchsorted(tpr, s, side='left')
    P, N = y.sum(), len(y) - y.sum()
    tp, fp = tpr[i] * P, fpr[i] * N
    return 1 - fpr[i], (tp + fp) / tp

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

METRICS_PATH = Path('../data/artifacts/ablation_author_cfixes_metrics_per_fold.csv')

def run_cfix(cfg, n_rounds=10, mc=None):
    mc = ablation_model_config if mc is None else mc
    cols = [c for c in feature_cols if c not in columns_to_drop]
    cfg_json = json.dumps({**asdict(cfg), 'features': cols, 'model': mc.dict()}, sort_keys=True)
    old = load_ablation_results()
    old = old[old['name'] != cfg.name]                 # 每次重跑都覆寫同名結果
    rows, mrows = [], []
    for random_seed in range(1, n_rounds):
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
        for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
            t0 = time.time()
            tr = df_train.iloc[train_index].reset_index(drop=True)
            va = df_train.iloc[val_index].reset_index(drop=True)
            if isinstance(cfg, CSoftConfig):
                idx, diag = resample_fold_csoft(tr, cfg, seed=random_seed * 100 + fold_n)
            else:
                idx, diag = resample_fold(tr, cfg, seed=random_seed * 100 + fold_n)
            x = tr[cols].iloc[idx].reset_index(drop=True); y = tr['target'].iloc[idx].reset_index(drop=True)
            clf = make_catboost(mc, random_seed)
            clf.fit(Pool(x, y.values, cat_features=cat_cols),
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
            pr = clf.predict_proba(va[cols])[:, 1]
            m = fold_metrics(va['target'].values, pr, va[group_col].values)
            rows.append({'name': cfg.name, 'random_seed': random_seed, 'fold': fold_n, 'pauc': m['pAUC'],
                         'n_pos_train': int((y == 1).sum()), 'seconds': time.time() - t0, **diag, 'config': cfg_json})
            mrows.append({'name': cfg.name, 'seed': random_seed, 'fold': fold_n, **m})
        print(f"  [{cfg.name}] seed {random_seed}: pAUC {np.mean([r['pauc'] for r in rows[-5:]]):.4f}", flush=True)
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ABLATION_RESULTS_PATH, index=False)
    M = pd.read_csv(METRICS_PATH) if METRICS_PATH.exists() else pd.DataFrame()
    M = M[M['name'] != cfg.name] if len(M) else M
    pd.concat([M, pd.DataFrame(mrows)], ignore_index=True).to_csv(METRICS_PATH, index=False)
    print(f"[{cfg.name}] pAUC = {np.mean([r['pauc'] for r in rows]):.4f}")


CFIX_RUN = [
    SamplingConfig('C_tab_best', cluster_col='cluster_img', gamma=0.0, risk_frac=0.5, patient_cap=2.0, risk_col='risk_tab', neg_ratio=sampling_ratio / 2),
    SamplingConfig('C_tab_b1',   cluster_col='cluster_img', gamma=0.0, risk_frac=0.5, patient_cap=2.0, risk_col='risk_tab'),
    CSoftConfig('C_soft_best',     neg_ratio=sampling_ratio / 2),
    CSoftConfig('C_soft_b1'),
    CSoftConfig('C_soft_tab_best', risk_col='risk_tab', neg_ratio=sampling_ratio / 2),
]

# sanity check：一個 fold、不訓練
_tr_idx, _ = next(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(df_train, y=df_train.target, groups=df_train[group_col]))
_tr = df_train.iloc[_tr_idx].reset_index(drop=True)
_chk = {}
for _cfg in [SamplingConfig('random'), SamplingConfig('C_img_best', cluster_col='cluster_img', gamma=0.0, risk_frac=0.5, patient_cap=2.0, neg_ratio=sampling_ratio / 2)] + CFIX_RUN:
    _idx, _d = (resample_fold_csoft if isinstance(_cfg, CSoftConfig) else resample_fold)(_tr, _cfg, seed=0)
    _chk[_cfg.name] = _d
display(pd.DataFrame(_chk).T[['n_benign_selected', 'max_per_patient', 'n_patients_used', 'n_clusters_used', 'risk_selected_mean', 'p_min_ratio']].round(3))
"""), code(r"""
for _cfg in CFIX_RUN:
    run_cfix(_cfg)
"""), md('---\n## 結果'), code(r"""
NAMES = ['baseline_imblearn', 'random', 'C_img_best', 'S_img', 'B_tab'] + [c.name for c in CFIX_RUN]
for ref in ['random', 'C_img_best']:
    print(f'\n=== pAUC，seed 1–9 × 5 fold，paired vs {ref} ===')
    print(summarize_ablation(names=NAMES, reference=ref)[['pauc_mean', 'pauc_std', 'diff_vs_ref', 'win_rate', 'p_paired',
          'n_benign_selected', 'max_per_patient', 'risk_selected_mean']].round(4).to_string())

# 6 個指標：reference 來自 top-model.author-metrics（seed 1–5），新設定取同樣的 seed 1–5 做成對比較
METRICS = ['pAUC', 'AUROC', 'Spec@80', 'Spec@90', 'NNT@80', 'NNT@90', 'PatTop15', 'Sens@0.5']
Mref = pd.read_csv('../data/artifacts/ablation_author_metrics_per_fold.csv')
Mnew = pd.read_csv(METRICS_PATH)
MM = pd.concat([Mref, Mnew[Mnew.seed <= 5]], ignore_index=True)
order = ['baseline_imblearn', 'random', 'C_img_best'] + [c.name for c in CFIX_RUN]
print('\n=== 6 指標平均（seed 1–5 × 5 fold）===')
print(MM.groupby('name')[METRICS].mean().loc[order].round(4).to_string())
ref = MM[MM.name == 'baseline_imblearn'].set_index(['seed', 'fold'])
out = {}
for n in order[1:]:
    cur = MM[MM.name == n].set_index(['seed', 'fold'])
    for m in METRICS:
        out[(n, m)] = {'diff': (cur[m] - ref[m]).mean(), 'p': ttest_rel(cur[m], ref[m]).pvalue}
D = pd.DataFrame(out).T
print('\n=== vs baseline_imblearn：差值 ===');  print(D['diff'].unstack().loc[order[1:], METRICS].round(4).to_string())
print('\n=== vs baseline_imblearn：paired p ==='); print(D['p'].unstack().loc[order[1:], METRICS].round(3).to_string())
D.to_csv('../data/artifacts/ablation_author_cfixes_vs_baseline.csv')
""")]

nb = {'cells': cells, 'metadata': fixes['metadata'], 'nbformat': fixes['nbformat'], 'nbformat_minor': fixes['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-cfixes.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
