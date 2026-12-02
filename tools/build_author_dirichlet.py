"""Build notebooks/top-model.author-dirichlet.ipynb：不同 seed 抽不同良性子集（Dirichlet 權重）＋ 集成層級評估。

  P_dir_a*  : 每個病人一個權重 w ~ Gamma(a, 1)（= Dirichlet(a) 的比例），良性被抽中機率 ∝ w_patient
  F_dir_a*  : 在 GBDT 特徵空間做 KMeans（數值特徵 → 標準化 → PCA32 → KMeans 30），每群權重 w ~ Gamma(a)
  a 越小，各 seed 之間的子集差異越大；預算同 random（1×），Bernoulli 抽樣，權重每個 (seed, fold) 重抽。
評估：seed 1–9 × 5 fold，保存 OOF；比較「單一 seed」與「9-seed rank 平均集成」的 pAUC，
集成差異用病人層級 paired bootstrap 檢定。baseline / random 一起重跑（同一份 OOF 檔）。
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


FOLD_RANK_MD = r"""
---
## 5. 結果（主要）：fold 內 rank 集成

上一格是把整個 seed 的 OOF 一起轉 rank，5 個 fold 模型的分數尺度不同會互相干擾（例如 random 的單一 seed pooled pAUC 只有 0.1758）。
這裡改成**每個 (seed, fold) 的驗證預測各自轉 rank**，再對 9 個 seed 平均，較接近實際提交時同一批 test 上多模型平均的情況。
差異檢定：病人層級 paired bootstrap（300 次）。本格只讀 OOF 檔，可單獨執行。
"""

FOLD_RANK_CELL = r"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_curve, auc

def _pauc(y, p, min_tpr=0.8):          # 與 custom_metric_raw 相同的 pAUC（TPR ≥ 80%）
    v = np.abs(np.asarray(y) - 1); s = -np.asarray(p)
    fpr, tpr, _ = roc_curve(v, s); m = 1 - min_tpr
    i = np.searchsorted(fpr, m, 'right')
    tpr = np.append(tpr[:i], np.interp(m, fpr[i - 1:i + 1], tpr[i - 1:i + 1])); fpr = np.append(fpr[:i], m)
    return auc(fpr, tpr)

PRED_PATH = Path('../data/artifacts/ablation_author_dirichlet_oof.parquet')
NAMES_FR = ['baseline_imblearn', 'random', 'P_dir_a2', 'P_dir_a05', 'F_dir_a2', 'F_dir_a05']
PF = pd.read_parquet(PRED_PATH)
PF['rf'] = PF.groupby(['name', 'seed', 'fold'])['pred'].rank(pct=True)
y_fr = PF[PF.name == 'random'].groupby('row')['target'].first().sort_index()
# patient_id：OOF 的 row 是 df_train 的列位置（df_train 與 train-metadata.csv 列順序相同，下面再用 target 檢查）
if 'df_train' in globals():
    pid_fr = df_train['patient_id'].values[y_fr.index]
else:
    _meta = pd.read_csv('../data/original/train-metadata.csv', usecols=['patient_id', 'target'], low_memory=False)
    assert (_meta['target'].values[y_fr.index] == y_fr.values).all()
    pid_fr = _meta['patient_id'].values[y_fr.index]
yv = y_fr.values

ENS_FR, out = {}, []
for n in NAMES_FR:
    g = PF[PF.name == n]
    ENS_FR[n] = g.groupby('row')['rf'].mean().reindex(y_fr.index).values
    R = g.pivot_table(index='row', columns='seed', values='rf')
    C = np.corrcoef(R.values.T)
    out.append({'name': n,
                'single_seed': np.mean([_pauc(x['target'], x['rf']) for _, x in g.groupby('seed')]),
                'ens_9seed': _pauc(yv, ENS_FR[n]),
                'seed_corr': C[np.triu_indices_from(C, 1)].mean()})
RES_FR = pd.DataFrame(out).set_index('name')
RES_FR['ens_gain'] = RES_FR['ens_9seed'] - RES_FR['single_seed']

_, inv = np.unique(pid_fr, return_inverse=True)
rows_of = pd.Series(np.arange(len(pid_fr))).groupby(inv).apply(np.array).values
rng = np.random.default_rng(0)
boot = [np.concatenate(rows_of[rng.integers(0, len(rows_of), len(rows_of))]) for _ in range(300)]
for ref in ['baseline_imblearn', 'random']:
    for n in NAMES_FR:
        if n == ref:
            continue
        d = np.array([_pauc(yv[ix], ENS_FR[n][ix]) - _pauc(yv[ix], ENS_FR[ref][ix]) for ix in boot])
        RES_FR.loc[n, f'd_vs_{ref}'] = d.mean()
        RES_FR.loc[n, f'p_vs_{ref}'] = 2 * min((d <= 0).mean(), (d >= 0).mean())
display(RES_FR.round(4))
RES_FR.to_csv('../data/artifacts/ablation_author_dirichlet_summary_foldrank.csv')
"""


cells = [md(r"""
# 不同 seed 抽不同良性子集（Dirichlet 權重）— 集成層級評估（author 資料）

想法：最終提交是多個 seed 的集成。若每個 seed 刻意抽**不同區域**的良性，模型之間差異變大，集成可能比 random 更好。
為了避免整群丟掉造成盲點，不做硬性丟棄，而是每個 (seed, fold) 給各組一個隨機權重 $w_g \sim \text{Gamma}(a,1)$，
良性被抽中機率 $p_i \propto w_{g(i)}$（總和 = random 的預算，>1 的部分重新分配），Bernoulli 抽樣。

| 設定 | 分組 | a（越小差異越大） |
|---|---|---|
| `P_dir_a2` / `P_dir_a05` | 病人（patient_id） | 2 / 0.5 |
| `F_dir_a2` / `F_dir_a05` | GBDT 特徵空間 KMeans 30 群 | 2 / 0.5 |
| `baseline_imblearn`, `random` | 對照（重跑並保存 OOF） | — |

主要指標：**9-seed rank 平均集成的 pAUC**（OOF 合併計算），與 baseline 做病人層級 paired bootstrap。
""")]
cells += [clean(c) for c in fixes['cells'][1:29]]          # setup … resample_fold / make_catboost / summarize

cells += [md('---\n## 1. GBDT 特徵空間分群'), code(r"""
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

cols = [c for c in feature_cols if c not in columns_to_drop]
num_cols = [c for c in cols if c not in cat_cols and pd.api.types.is_numeric_dtype(df_train[c])]
_X = df_train[num_cols].astype('float32').replace([np.inf, -np.inf], np.nan)
_X = _X.fillna(_X.median())
_X = np.clip(StandardScaler().fit_transform(_X), -5, 5)
FEAT_Z = PCA(32, random_state=42).fit_transform(_X)
df_train['cluster_feat'] = MiniBatchKMeans(30, n_init=5, random_state=42, batch_size=8192).fit_predict(FEAT_Z)
print(len(num_cols), 'numeric features ->', FEAT_Z.shape)

_s = np.random.default_rng(0).choice(len(df_train), 20000, replace=False)
print('silhouette (feature clusters, 20k sample):', round(silhouette_score(FEAT_Z[_s], df_train['cluster_feat'].values[_s]), 3))
_g = df_train.groupby('cluster_feat')
display(pd.DataFrame({'n': _g.size(), 'n_patients': _g['patient_id'].nunique(), 'malig_rate‰': _g['target'].mean() * 1000,
                      'risk_mean': _g['risk'].mean()}).sort_values('risk_mean').round(3).T)
"""), md('---\n## 2. Dirichlet 權重抽樣'), code(r"""
@dataclass(frozen=True)
class DirConfig:
    name: str
    strategy: str = 'dirichlet'
    group_col: str = 'patient_id'
    conc: float = 1.0
    pos_ratio: float = 0.003
    neg_ratio: float = sampling_ratio


def _clip_redistribute(p, target):
    p = p.copy()
    for _ in range(100):
        over = p > 1
        if not over.any():
            break
        p[over] = 1.0
        free = ~over
        p[free] *= (target - over.sum()) / p[free].sum()
    return np.minimum(p, 1.0)


def resample_fold_dir(tr, cfg, seed):
    y = tr['target'].to_numpy()
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos_os, n_budget = imblearn_counts(len(pos), len(neg), cfg.pos_ratio, cfg.neg_ratio)
    rng = np.random.default_rng(seed)
    extra_pos = rng.choice(pos, n_pos_os - len(pos), replace=True)
    ben = tr.iloc[neg]
    g = pd.factorize(ben[cfg.group_col])[0]
    w = rng.gamma(cfg.conc, 1.0, g.max() + 1)[g]
    p = _clip_redistribute(n_budget * w / w.sum(), n_budget)
    take = rng.random(len(neg)) < p
    sel_share = np.bincount(g[take], minlength=g.max() + 1) / take.sum()
    all_share = np.bincount(g, minlength=g.max() + 1) / len(g)
    diag = {
        'n_benign_selected': int(take.sum()),
        'n_groups_used': int((sel_share > 0).sum()),
        'tv_dist_vs_all': float(0.5 * np.abs(sel_share - all_share).sum()),   # 和原始分佈的差距
        'risk_selected_mean': float(ben['risk'].values[take].mean()),
        'risk_benign_mean': float(ben['risk'].mean()),
    }
    return np.concatenate([pos, extra_pos, neg[take]]), diag


RUN = [
    SamplingConfig('baseline_imblearn', strategy='imblearn'),
    SamplingConfig('random'),
    DirConfig('P_dir_a2',  group_col='patient_id',   conc=2.0),
    DirConfig('P_dir_a05', group_col='patient_id',   conc=0.5),
    DirConfig('F_dir_a2',  group_col='cluster_feat', conc=2.0),
    DirConfig('F_dir_a05', group_col='cluster_feat', conc=0.5),
]

# sanity check：一個 fold、不訓練
_tr_idx, _ = next(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(df_train, y=df_train.target, groups=df_train[group_col]))
_tr = df_train.iloc[_tr_idx].reset_index(drop=True)
_chk = {}
for _cfg in RUN[1:]:
    _chk[_cfg.name] = (resample_fold_dir if isinstance(_cfg, DirConfig) else resample_fold)(_tr, _cfg, seed=0)[1]
display(pd.DataFrame(_chk).T.round(3))
"""), md('---\n## 3. 執行（seed 1–9 × 5 fold，保存 OOF）'), code(r"""
PRED_PATH = Path('../data/artifacts/ablation_author_dirichlet_oof.parquet')
FOLD_PATH = Path('../data/artifacts/ablation_author_dirichlet_per_fold.csv')
SEEDS = range(1, 10)
mc = ablation_model_config

rows, preds = [], []
for cfg in RUN:
    for random_seed in SEEDS:
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
        for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
            t0 = time.time()
            tr = df_train.iloc[train_index].reset_index(drop=True)
            va = df_train.iloc[val_index].reset_index(drop=True)
            diag = {}
            if cfg.strategy == 'imblearn':
                x, y = Pipeline([
                    ('sampler_1', RandomOverSampler(sampling_strategy=cfg.pos_ratio, random_state=random_seed)),
                    ('sampler_2', RandomUnderSampler(sampling_strategy=cfg.neg_ratio, random_state=random_seed)),
                ]).fit_resample(tr[cols], tr['target'])
            else:
                fn = resample_fold_dir if isinstance(cfg, DirConfig) else resample_fold
                idx, diag = fn(tr, cfg, seed=random_seed * 100 + fold_n)
                x = tr[cols].iloc[idx].reset_index(drop=True); y = tr['target'].iloc[idx].reset_index(drop=True)
            clf = make_catboost(mc, random_seed)
            clf.fit(Pool(x, y.values, cat_features=cat_cols),
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
            p = clf.predict_proba(va[cols])[:, 1]
            yv = va['target'].values
            rows.append({'name': cfg.name, 'seed': random_seed, 'fold': fold_n, 'pauc': custom_metric_raw(p, yv),
                         'seconds': time.time() - t0, **diag})
            preds.append(pd.DataFrame({'name': cfg.name, 'seed': random_seed, 'fold': fold_n,
                                       'row': val_index, 'target': yv, 'pred': p}))
        print(f"[{cfg.name}] seed {random_seed}: pAUC {np.mean([r['pauc'] for r in rows[-5:]]):.4f}", flush=True)
    pd.concat(preds).to_parquet(PRED_PATH)
    pd.DataFrame(rows).to_csv(FOLD_PATH, index=False)
"""), md('---\n## 4. 結果：單一 seed vs 集成'), code(r"""
P = pd.read_parquet(PRED_PATH)
P['r'] = P.groupby(['name', 'seed'])['pred'].rank(pct=True)     # 每個 seed 的 OOF 先轉 rank，再平均
pid = df_train[group_col].values
y_all = df_train['target'].values
NAMES = [c.name for c in RUN]

def ens_pred(name, seeds):
    g = P[(P.name == name) & P.seed.isin(seeds)]
    e = g.groupby('row')['r'].mean()
    return e.reindex(np.arange(len(df_train))).values

ENS = {n: ens_pred(n, SEEDS) for n in NAMES}
F = pd.read_csv(FOLD_PATH)
single = P.groupby(['name', 'seed']).apply(lambda g: custom_metric_raw(g['pred'].values, g['target'].values)).unstack()
ens5 = {n: custom_metric_raw(ens_pred(n, range(1, 6)), y_all) for n in NAMES}

# 病人層級 paired bootstrap：集成 pAUC 差異（vs baseline / random）
upat, pinv = np.unique(pid, return_inverse=True)
rows_of = pd.Series(np.arange(len(pid))).groupby(pinv).apply(np.array).values
rng = np.random.default_rng(0)
B = 300
boot_idx = [np.concatenate(rows_of[rng.integers(0, len(upat), len(upat))]) for _ in range(B)]
def boot_diff(a, b):
    d = np.array([custom_metric_raw(ENS[a][ix], y_all[ix]) - custom_metric_raw(ENS[b][ix], y_all[ix]) for ix in boot_idx])
    return d.mean(), np.mean(d <= 0) * 2 if d.mean() > 0 else np.mean(d >= 0) * 2

out = []
for n in NAMES:
    r = {'name': n, 'fold_mean_pAUC': F[F.name == n]['pauc'].mean(), 'single_seed_pooled': single.loc[n].mean(),
         'ens_5seed': ens5[n], 'ens_9seed': custom_metric_raw(ENS[n], y_all)}
    r['ens_gain'] = r['ens_9seed'] - r['single_seed_pooled']
    for ref in ['baseline_imblearn', 'random']:
        if n != ref:
            r[f'd_vs_{ref}'], r[f'p_vs_{ref}'] = boot_diff(n, ref)
    # 模型間多樣性：同一設定不同 seed 的 OOF rank 相關（越低越多樣）
    R = P[P.name == n].pivot_table(index='row', columns='seed', values='r')
    C = np.corrcoef(R.values.T); r['mean_seed_corr'] = C[np.triu_indices_from(C, 1)].mean()
    out.append(r)
RES = pd.DataFrame(out).set_index('name')
display(RES.round(4))
RES.to_csv('../data/artifacts/ablation_author_dirichlet_summary.csv')
display(F.groupby('name')[['n_benign_selected', 'n_groups_used', 'tv_dist_vs_all', 'risk_selected_mean']].mean().loc[NAMES].round(3))
"""), md(FOLD_RANK_MD), code(FOLD_RANK_CELL)]

nb = {'cells': cells, 'metadata': fixes['metadata'], 'nbformat': fixes['nbformat'], 'nbformat_minor': fixes['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-dirichlet.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
