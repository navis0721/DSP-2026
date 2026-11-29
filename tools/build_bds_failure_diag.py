"""Build notebooks/top-model.bds-failure-diagnostics.ipynb.

Setup cells (data, features, sampler) are copied from top-model.benign-diagnostics.ipynb so the
pipeline is identical to the ablation; the diagnostic cells below are new.
"""
import json
import sys
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / 'notebooks'
SRC = NB_DIR / 'top-model.benign-diagnostics.ipynb'
DST = NB_DIR / 'top-model.bds-failure-diagnostics.ipynb'

src = json.load(open(SRC))
KEEP = list(range(0, 26)) + [27, 28]          # setup + SamplingConfig/resample_fold + make_catboost


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': s.strip('\n').splitlines(keepends=True)}


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(keepends=True)}


cells = [md(r"""
# BDS 失敗原因診斷：為什麼「挑高風險良性」會讓 pAUC 變差

`B_risk_only`（每個 fold 挑 risk 最高的良性）CV pAUC 0.1727，random 0.1818。這本 notebook 檢查三個假設：

| # | 假設 | 檢查方式 |
|---|---|---|
| H1 | risk（EVA/EdgeNeXt OOF 平均）本身就是模型特徵 → 依它挑樣本等於截斷特徵分布，模型學到「影像分數高 ≠ 惡性」 | §2 逐樣本 pAUC 貢獻分解、§3 特徵重要度 / PDP、§6 拿掉影像特徵的對照實驗 |
| H2 | 高風險良性集中在少數病人 → 學到病人特質 | §4 病人集中度、`B_cap`（B + 病人上限）對照 |
| H3 | 高風險良性含較多標籤雜訊 / 不可分辨病例 | §5 iddx / lesion_id 組成、縮圖、待人工檢視清單 |

前半段（到 `make_catboost`）直接複製自 `top-model.benign-diagnostics.ipynb`，資料處理、特徵、sampler 與 ablation 完全相同；
影像 OOF 來源由 `OOF_SOURCE` 開關決定（預設 `author`）；fold 的切法與 benign 抽樣 seed（`random_seed*100+fold`）也相同，所以 `random` / `B_risk_only` 會重現 ablation 的結果，
差別只在這裡會把每個樣本的 OOF 預測、特徵重要度、PDP 存下來。
""")]
SOURCE_CELL = code(r"""
# ===== 影像模型 OOF 的資料來源開關 =====
# 'author': 作者釋出的 OOF / 外部資料預測（data/artifacts/author/），對應 ablation_benign_sampling_author.csv（預設）
# 'local' : 我們自己重訓的版本（data/artifacts/ 根目錄；注意 oof_forecasts_eva_base.parquet 在 2026-11-28 被覆寫過，
#           和 ablation_benign_sampling.csv 當時用的版本不同）
OOF_SOURCE = 'author'

_ART = Path('../data/artifacts')
OOF_PATHS = {
    'author': {'old_data': _ART / 'author/old_data_model_forecast.parquet',
               'eva':      _ART / 'author/oof_forecasts_eva.parquet',
               'edgenext': _ART / 'author/oof_forecasts_edgenext_base.parquet',
               'ablation': _ART / 'ablation_benign_sampling_author.csv'},
    'local':  {'old_data': _ART / 'old_data_model_forecast_large.parquet',
               'eva':      _ART / 'oof_forecasts_eva_base.parquet',
               'edgenext': _ART / 'oof_forecasts_edgenext_base.parquet',
               'ablation': _ART / 'ablation_benign_sampling.csv'},
}[OOF_SOURCE]
for _k, _p in OOF_PATHS.items():
    print(f'{_k:9s} {_p}  {"OK" if _p.exists() else "MISSING"}')
""")

PATCHES = {   # copied cell index -> (old, new) replacements
    15: [("old_data_path = '../data/artifacts/old_data_model_forecast_large.parquet'", "old_data_path = OOF_PATHS['old_data']")],
    16: [("pd.read_parquet('../data/artifacts/oof_forecasts_eva_base.parquet')", "pd.read_parquet(OOF_PATHS['eva'])")],
    17: [("pd.read_parquet('../data/artifacts/oof_forecasts_edgenext_base.parquet')", "pd.read_parquet(OOF_PATHS['edgenext'])")],
    28: [("ABLATION_RESULTS_PATH = Path('../data/artifacts/ablation_benign_sampling.csv')", "ABLATION_RESULTS_PATH = OOF_PATHS['ablation']")],
}
for i in KEEP:
    c = src['cells'][i]
    if c['cell_type'] == 'code':
        c = dict(c, outputs=[], execution_count=None)
        text = ''.join(c['source'])
        for a, b in PATCHES.get(i, []):
            assert a in text, (i, a)
            text = text.replace(a, b)
        c['source'] = text.splitlines(keepends=True)
    cells.append(c)
    if i == 4:
        cells.append(SOURCE_CELL)

cells += [md(r"""
---
## 1. 跑 CV 並保存 OOF 預測

每個 (config, seed) 存一個 pickle 到 `../data/artifacts/bds_failure_diag/`，config / 特徵 / 模型參數有變才會重跑。
每個 seed × 5 folds 約 1 分鐘 / config（CatBoost GPU）。
"""), code(r"""
import json, pickle, time
from dataclasses import asdict
from scipy.stats import spearmanr

DIAG_DIR = Path('../data/artifacts/bds_failure_diag') / OOF_SOURCE      # 快取依資料來源分開
DIAG_DIR.mkdir(parents=True, exist_ok=True)
DIAG_FIG_DIR = DIAG_DIR / 'figures'
DIAG_FIG_DIR.mkdir(exist_ok=True)
IMG_DIR = Path('../data/original/train-image/image')

DIAG_SEEDS = [1, 2, 3, 4]        # ablation 用 1–9；4 個 seed 已足夠看出方向，要更穩就加
PDP_FEATS = ['oof_eva_score', 'oof_edgenext_score']
PDP_N_ROWS = 3000
RUN_MECHANISM_TEST = True        # §6：拿掉影像衍生特徵再比一次 random vs B（多 2 個 config）

assert 'isic_id' in df_train.columns
# 原始 metadata 裡的診斷欄位（不進模型，只用來檢查）
_meta_cols = [c for c in ['iddx_full', 'iddx_1', 'iddx_2', 'iddx_3', 'lesion_id', 'attribution']
              if c in train_df_raw.columns and c not in df_train.columns]
df_train = df_train.merge(train_df_raw[['isic_id'] + _meta_cols], on='isic_id', how='left')
# polars 讀 CSV 會把缺值讀成空字串 -> 轉回 NaN，否則 notna() 會全部是 True
for _c in ['iddx_full', 'iddx_1', 'iddx_2', 'iddx_3', 'lesion_id']:
    if _c in df_train.columns:
        df_train[_c] = df_train[_c].replace('', np.nan)

cols_all = [c for c in feature_cols if c not in columns_to_drop]
IMG_DERIVED = [c for c in cols_all if 'oof_eva' in c or 'oof_edgenext' in c]   # risk 的來源及其衍生特徵
cols_noimg = [c for c in cols_all if c not in IMG_DERIVED]
print(f'{len(cols_all)} features, of which {len(IMG_DERIVED)} derived from the risk source:')
print(IMG_DERIVED)

# risk 和各影像特徵的相關（benign）
_ben = df_train[df_train.target == 0]
print(pd.Series({c: spearmanr(_ben['risk'], _ben[c], nan_policy='omit').statistic for c in IMG_DERIVED},
                name='spearman(risk, feature) | benign').round(3).to_string())
"""), code(r"""
DIAG_RUNS = {   # run name -> (SamplingConfig, feature list)
    'random':      (SamplingConfig('random'), cols_all),
    'B_risk_only': (SamplingConfig('B_risk_only', risk_frac=1.0), cols_all),
    'B_cap':       (SamplingConfig('B_cap', risk_frac=1.0, patient_cap=2.0), cols_all),   # H2：只加病人上限
}
if RUN_MECHANISM_TEST:
    DIAG_RUNS |= {
        'random_noimg':      (SamplingConfig('random'), cols_noimg),
        'B_risk_only_noimg': (SamplingConfig('B_risk_only', risk_frac=1.0), cols_noimg),
    }


def _pdp(clf, X, feat, grid):
    out = []
    for g in grid:
        Xg = X.copy()
        Xg[feat] = g
        out.append(clf.predict(Xg, prediction_type='RawFormulaVal').mean())    # 平均 logit
    return np.array(out)


PDP_GRID = {f: np.unique(np.nanquantile(df_train[f], [.05, .25, .5, .75, .9, .95, .98, .99, .995, .999]))
            for f in PDP_FEATS}


def run_with_oof(run_name, cfg, cols, seeds=DIAG_SEEDS, mc=None):
    mc = ablation_model_config if mc is None else mc
    sig = json.dumps({**asdict(cfg), 'features': cols, 'model': mc.dict()}, sort_keys=True)
    out = []
    for random_seed in seeds:
        path = DIAG_DIR / f'{run_name}__s{random_seed}.pkl'
        if path.exists():
            res = pickle.load(open(path, 'rb'))
            if res['sig'] == sig:
                out.append(res)
                continue
        t0 = time.time()
        res = {'sig': sig, 'seed': random_seed, 'oof': [], 'imp': [], 'pdp': [], 'sel': [], 'diag': []}
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
        for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
            tr = df_train.iloc[train_index].reset_index(drop=True)
            va = df_train.iloc[val_index].reset_index(drop=True)
            idx, diag = resample_fold(tr, cfg, seed=random_seed * 100 + fold_n)     # 與 ablation 相同的 seed
            x, y = tr[cols].iloc[idx].reset_index(drop=True), tr['target'].iloc[idx].reset_index(drop=True)
            cats = [c for c in cat_cols if c in cols]
            clf = make_catboost(mc, random_seed)
            clf.fit(Pool(x, y.values, cat_features=cats),
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cats), verbose=False)
            pred = clf.predict_proba(va[cols])[:, 1]

            res['oof'].append(pd.DataFrame({'isic_id': va['isic_id'], 'patient_id': va['patient_id'],
                                            'target': va['target'], 'risk': va['risk'], 'pred': pred,
                                            'random_seed': random_seed, 'fold': fold_n}))
            res['imp'].append(pd.Series(clf.get_feature_importance(), index=cols, name=(random_seed, fold_n)))
            res['diag'].append({**diag, 'random_seed': random_seed, 'fold': fold_n})
            sel_ben = tr.iloc[np.unique(idx)]
            sel_ben = sel_ben[sel_ben.target == 0]
            res['sel'].append(pd.DataFrame({'isic_id': sel_ben['isic_id'].values, 'patient_id': sel_ben['patient_id'].values,
                                            'random_seed': random_seed, 'fold': fold_n}))
            Xp = va[cols].sample(min(PDP_N_ROWS, len(va)), random_state=fold_n)
            for f in PDP_FEATS:
                if f in cols:
                    res['pdp'].append(pd.DataFrame({'feat': f, 'x': PDP_GRID[f], 'logit': _pdp(clf, Xp, f, PDP_GRID[f]),
                                                    'random_seed': random_seed, 'fold': fold_n}))
        for k in ('oof', 'sel', 'pdp'):
            res[k] = pd.concat(res[k], ignore_index=True) if res[k] else pd.DataFrame()
        res['imp'] = pd.concat(res['imp'], axis=1)
        res['diag'] = pd.DataFrame(res['diag'])
        pickle.dump(res, open(path, 'wb'))
        print(f'[{run_name}] seed {random_seed}: {time.time() - t0:.0f}s')
        out.append(res)
    merged = {k: pd.concat([r[k] for r in out], ignore_index=(k != 'imp'), axis=(1 if k == 'imp' else 0))
              for k in ('oof', 'imp', 'pdp', 'sel', 'diag')}
    merged['oof']['run'] = run_name
    return merged


R = {name: run_with_oof(name, cfg, cols) for name, (cfg, cols) in DIAG_RUNS.items()}
"""), code(r"""
# pAUC per (seed, fold) 從保存的預測重算；和 ablation csv 對得上代表重現成功
pauc = pd.DataFrame({name: r['oof'].groupby(['random_seed', 'fold']).apply(
    lambda d: custom_metric_raw(d['pred'].values, d['target'].values)) for name, r in R.items()})


def paired_table(pauc, ref):
    rows = {}
    for c in pauc.columns:
        d = pauc[c] - pauc[ref]
        rows[c] = {'pauc': pauc[c].mean(), 'std': pauc[c].std(), f'diff_vs_{ref}': d.mean(),
                   'win_rate': (d > 0).mean(), 'p_paired': ttest_rel(pauc[c], pauc[ref]).pvalue if c != ref else np.nan}
    return pd.DataFrame(rows).T


print(paired_table(pauc[[c for c in pauc.columns if not c.endswith('_noimg')]], 'random').round(4).to_string())
_abl = load_ablation_results()
if len(_abl):
    _abl = _abl[_abl.name.isin(['random', 'B_risk_only']) & _abl.random_seed.isin(DIAG_SEEDS)]
    print(f'\nablation csv ({ABLATION_RESULTS_PATH.name}), same seeds:\n', _abl.groupby('name').pauc.mean().round(4).to_string())
"""), md(r"""
---
## 2. pAUC 的損失從哪裡來（逐樣本分解）

`custom_metric_raw` 等於「把惡性依預測由低到高排序，最難的 20% 惡性，每一個貢獻 (1 − FPRᵢ) / n_pos」，
FPRᵢ = 同一 fold 內預測 ≥ 它的良性比例。所以 pAUC 只取決於兩件事：

- **惡性端**：最難的 20% 惡性是誰、它們前面壓了多少良性
- **良性端**：每個良性壓在多少個「最難的 20% 惡性」上面（= 它造成的損失）

把這兩邊依 risk 分層加總，就能看出 B 的損失來自哪一段 risk。H1 預測：
B 讓**高 risk 惡性**的 FPR 變大（模型不再相信影像分數），和 / 或讓**低 risk 良性**排名上升（訓練時幾乎沒看過）。
"""), code(r"""
def fold_contrib(d, max_fpr=0.2):
    # per-sample contribution to the (unscaled) partial AUC of one (seed, fold)
    d = d.copy()
    pos, neg = d[d.target == 1], d[d.target == 0]
    neg_sorted = np.sort(neg['pred'].values)
    n_pos, n_neg = len(pos), len(neg)
    # FPR_i: fraction of benign with pred >= pred_i
    fpr = 1 - np.searchsorted(neg_sorted, pos['pred'].values, side='left') / n_neg
    order = np.argsort(pos['pred'].values, kind='stable')
    pos_rank = np.empty(n_pos); pos_rank[order] = np.arange(n_pos)           # 0 = hardest malignant
    k = max_fpr * n_pos
    w = np.clip(k - pos_rank, 0, 1)                                           # 1 inside the hardest 20%, fractional at the edge
    d.loc[pos.index, 'fpr'] = fpr
    d.loc[pos.index, 'in_region'] = (w > 0).astype(float)
    d.loc[pos.index, 'contrib'] = w * (1 - fpr) / n_pos
    # benign damage: number of region-weighted malignants it outranks / (n_pos * n_neg)
    reg_pred = np.sort(pos['pred'].values)
    reg_w = np.clip(k - np.arange(n_pos), 0, 1)
    cum_w = np.concatenate([[0], np.cumsum(reg_w)])
    below = np.searchsorted(reg_pred, neg['pred'].values, side='right')
    d.loc[neg.index, 'damage'] = cum_w[below] / (n_pos * n_neg)
    d['pct'] = d['pred'].rank(pct=True)                                       # within-fold percentile rank
    return d


C = {name: r['oof'].groupby(['random_seed', 'fold'], group_keys=False).apply(fold_contrib) for name, r in R.items()}

# 檢查：contrib 加總 ≈ custom_metric_raw（差異只來自 ties）
_chk = C['random'].groupby(['random_seed', 'fold']).contrib.sum()
print('max |sum(contrib) - pAUC| =', float((_chk - pauc['random']).abs().max()))

# risk 分層：用全部 benign 的 risk 分位數切，惡性和良性用同一組切點
RISK_EDGES = np.nanquantile(df_train.loc[df_train.target == 0, 'risk'], [0, .5, .8, .9, .95, .99, 1])
RISK_EDGES[0], RISK_EDGES[-1] = -np.inf, np.inf
RISK_LABELS = ['<p50', 'p50-80', 'p80-90', 'p90-95', 'p95-99', '>p99']
for c in C.values():
    c['risk_bin'] = pd.cut(c['risk'], RISK_EDGES, labels=RISK_LABELS)
print(df_train.assign(risk_bin=pd.cut(df_train['risk'], RISK_EDGES, labels=RISK_LABELS))
      .groupby('risk_bin', observed=False).target.agg(['size', 'sum']).rename(columns={'sum': 'n_malignant'}).T.to_string())
"""), code(r"""
def decompose(name, ref='random'):
    n_runs = C[name].groupby(['random_seed', 'fold']).ngroups
    g = lambda c, col, mask: c[mask(c)].groupby('risk_bin', observed=False)[col].sum() / n_runs
    pos_m, neg_m = (lambda c: c.target == 1), (lambda c: c.target == 0)
    return pd.DataFrame({
        'malignant contrib (higher=better)': g(C[name], 'contrib', pos_m) - g(C[ref], 'contrib', pos_m),
        'benign damage (higher=worse)': g(C[name], 'damage', neg_m) - g(C[ref], 'damage', neg_m),
    })


for name in ['B_risk_only', 'B_cap']:
    dec = decompose(name)
    print(f'\n{name} − random, by risk bin (unscaled pAUC units; total diff = {pauc[name].mean() - pauc["random"].mean():+.4f})')
    print(dec.round(5).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, col in zip(axes, ['malignant contrib (higher=better)', 'benign damage (higher=worse)']):
    pd.DataFrame({n: decompose(n)[col] for n in ['B_risk_only', 'B_cap']}).plot.bar(ax=ax, rot=0)
    ax.axhline(0, color='k', lw=0.8); ax.set_title(f'Δ vs random: {col}'); ax.set_xlabel('risk bin (benign quantiles)')
plt.tight_layout(); plt.savefig(DIAG_FIG_DIR / 'pauc_decomposition.png', dpi=120); plt.show()
"""), code(r"""
# 同一個惡性在 random vs B 下的 FPR（跨 seed 平均），x = risk 百分位
def per_sample(name):
    return C[name].groupby('isic_id').agg(target=('target', 'first'), risk=('risk', 'first'),
                                          pct=('pct', 'mean'), fpr=('fpr', 'mean'), damage=('damage', 'mean'),
                                          in_region=('in_region', 'mean'))


S = {n: per_sample(n) for n in ['random', 'B_risk_only', 'B_cap']}
pos_cmp = S['random'][S['random'].target == 1][['risk', 'fpr', 'in_region']].join(
    S['B_risk_only'][['fpr', 'in_region']], rsuffix='_B')
pos_cmp['risk_pct_all'] = pos_cmp['risk'].map(lambda v: (df_train['risk'] < v).mean())
pos_cmp['d_fpr'] = pos_cmp['fpr_B'] - pos_cmp['fpr']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
ax = axes[0]
sc = ax.scatter(pos_cmp['fpr'] + 1e-4, pos_cmp['fpr_B'] + 1e-4, c=pos_cmp['risk_pct_all'], cmap='viridis', s=12)
ax.plot([1e-4, 1], [1e-4, 1], 'k--', lw=0.8); ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('FPR_i under random'); ax.set_ylabel('FPR_i under B_risk_only'); ax.set_title('malignant: benign ranked above it')
plt.colorbar(sc, ax=ax, label='risk percentile (all)')

ax = axes[1]
_b = pd.cut(pos_cmp['risk_pct_all'], [0, .5, .8, .9, .95, .99, 1])
pos_cmp.groupby(_b, observed=False)[['fpr', 'fpr_B']].median().plot.bar(ax=ax, rot=30, logy=True)
ax.set_title('median FPR_i of malignant by risk percentile'); ax.set_xlabel('')

ax = axes[2]   # 良性：B 下的排名百分位 − random 下的排名百分位
ben_cmp = S['random'][S['random'].target == 0][['risk', 'pct']].join(S['B_risk_only'][['pct']], rsuffix='_B')
ben_cmp['risk_bin'] = pd.cut(ben_cmp['risk'], RISK_EDGES, labels=RISK_LABELS)
ben_cmp.assign(d_pct=ben_cmp['pct_B'] - ben_cmp['pct']).boxplot('d_pct', by='risk_bin', ax=ax, showfliers=False)
ax.axhline(0, color='r', lw=0.8); ax.set_title('benign: Δ percentile rank (B − random); >0 = 被排得更可疑'); ax.set_xlabel('')
plt.suptitle(''); plt.tight_layout(); plt.savefig(DIAG_FIG_DIR / 'per_sample_rank.png', dpi=120); plt.show()

print('risk 和 ΔFPR 的 Spearman（惡性）:', round(spearmanr(pos_cmp['risk'], pos_cmp['d_fpr']).statistic, 3))
"""), code(r"""
# 各 risk 層內的 AUC：B 是不是在高 risk 區分得更細，但丟了全域排序？
from sklearn.metrics import roc_auc_score as _auc

def strat_auc(c):
    out = {}
    for b, d in c.groupby('risk_bin', observed=False):
        out[b] = _auc(d.target, d.pct) if d.target.nunique() == 2 and d.target.sum() >= 5 else np.nan
    out['ALL'] = _auc(c.target, c.pct)
    return pd.Series(out)

print('AUC within risk bin (pooled over seeds/folds, within-fold percentile ranks)')
print(pd.DataFrame({n: strat_auc(C[n]) for n in ['random', 'B_risk_only', 'B_cap']}).round(4).to_string())

# 訓練時看過的 benign risk 分布 vs 實際要排序的 benign
_sel_risk = lambda n: R[n]['sel'][R[n]['sel'].random_seed == DIAG_SEEDS[0]].merge(df_train[['isic_id', 'risk']], on='isic_id')['risk']
fig, ax = plt.subplots(figsize=(9, 4))
_bins = np.linspace(*np.nanquantile(df_train['risk'], [.001, .999]), 60)
ax.hist(df_train.loc[df_train.target == 0, 'risk'], _bins, density=True, alpha=.4, label='all benign (test-like)')
ax.hist(_sel_risk('B_risk_only'), _bins, density=True, alpha=.4, label='benign seen by B_risk_only')
ax.hist(df_train.loc[df_train.target == 1, 'risk'], _bins, density=True, histtype='step', lw=2, color='r', label='malignant')
ax.set_yscale('log'); ax.set_xlabel('risk'); ax.legend(); ax.set_title('train-time benign vs deployment benign')
plt.tight_layout(); plt.savefig(DIAG_FIG_DIR / 'risk_hist_selected.png', dpi=120); plt.show()
print(f'B 訓練集中 benign 最低 risk = {_sel_risk("B_risk_only").min():.4f}；'
      f'全部 benign 中低於它的比例 = {(df_train.loc[df_train.target == 0, "risk"] < _sel_risk("B_risk_only").min()).mean():.1%}')
"""), md(r"""
---
## 3. 模型怎麼看影像分數：特徵重要度與 PDP

H1 預測：B 下影像衍生特徵的重要度下降，且 PDP 在高分區被壓平甚至反轉。
（PDP 只改 `oof_*_score` 本身、其他衍生特徵如 `_mean_tmp` 不動，所以是條件式的局部效應，看形狀比看絕對值重要。）
"""), code(r"""
imp = pd.DataFrame({n: (R[n]['imp'] / R[n]['imp'].sum()).mean(axis=1) for n in ['random', 'B_risk_only', 'B_cap']})
print('importance share of risk-derived features:')
print(imp.loc[IMG_DERIVED].sum().round(3).to_string())
print()
print(imp.loc[IMG_DERIVED].round(4).to_string())

top = imp.assign(d=imp['B_risk_only'] - imp['random']).reindex(
    imp['random'].nlargest(25).index.union(imp['B_risk_only'].nlargest(25).index))
fig, ax = plt.subplots(figsize=(8, 10))
top.sort_values('random')[['random', 'B_risk_only']].plot.barh(ax=ax)
for lbl in ax.get_yticklabels():
    if lbl.get_text() in IMG_DERIVED:
        lbl.set_color('crimson'); lbl.set_fontweight('bold')
ax.set_title('feature importance share (red = risk-derived)')
plt.tight_layout(); plt.savefig(DIAG_FIG_DIR / 'importance.png', dpi=120); plt.show()

fig, axes = plt.subplots(1, len(PDP_FEATS), figsize=(7 * len(PDP_FEATS), 4.5))
for ax, f in zip(np.atleast_1d(axes), PDP_FEATS):
    for n in ['random', 'B_risk_only', 'B_cap']:
        p = R[n]['pdp']; p = p[p.feat == f].groupby('x').logit.agg(['mean', 'std'])
        ax.errorbar(p.index, p['mean'] - p['mean'].iloc[0], yerr=p['std'], marker='o', capsize=3, label=n)
    if PDP_GRID[f].min() > 0: ax.set_xscale('log')     # author 的 OOF 是標準化分數（可為負）→ 用線性軸
    ax.set_xlabel(f'{f} (grid = p5 … p99.9)'); ax.set_ylabel('Δ mean logit vs grid start')
    ax.set_title(f'PDP: {f}'); ax.legend()
plt.tight_layout(); plt.savefig(DIAG_FIG_DIR / 'pdp.png', dpi=120); plt.show()
"""), md(r"""
---
## 4. H2：病人集中度

`B_cap` 和 `B_risk_only` 唯一的差別是每個病人最多 2×(預算/病人數) 張良性。
"""), code(r"""
def patient_conc(sel):
    rows = []
    for (s, f), d in sel.groupby(['random_seed', 'fold']):
        cnt = d['patient_id'].value_counts().values
        cs = np.cumsum(cnt) / cnt.sum()
        rows.append({'n_patients': len(cnt), 'top10_share': cs[min(9, len(cs) - 1)],
                     'n_pat_for_50pct': int(np.searchsorted(cs, .5) + 1), 'max_per_patient': cnt[0]})
    return pd.DataFrame(rows).mean()

print(pd.DataFrame({n: patient_conc(R[n]['sel']) for n in ['random', 'B_risk_only', 'B_cap']}).round(3).to_string())

fig, ax = plt.subplots(figsize=(6, 5))
for n in ['random', 'B_risk_only', 'B_cap']:
    d = R[n]['sel']; d = d[(d.random_seed == DIAG_SEEDS[0]) & (d.fold == 0)]
    cnt = np.sort(d['patient_id'].value_counts().values)[::-1]
    ax.plot(np.arange(1, len(cnt) + 1) / len(cnt), np.cumsum(cnt) / cnt.sum(), label=n)
ax.plot([0, 1], [0, 1], 'k:', lw=.8); ax.set_xlabel('fraction of patients (most selected first)')
ax.set_ylabel('fraction of selected benign'); ax.legend(); ax.set_title('patient concentration (seed 1, fold 0)')
plt.tight_layout(); plt.savefig(DIAG_FIG_DIR / 'patient_lorenz.png', dpi=120); plt.show()

# 被 B 大量選中的病人：在驗證時，B 對這些病人的「新」良性是否反而排得太低（學到病人 → 良性）？
_heavy = R['B_risk_only']['sel'].groupby('patient_id').size().nlargest(30).index
_v = C['B_risk_only'].merge(C['random'][['isic_id', 'random_seed', 'pct']], on=['isic_id', 'random_seed'], suffixes=('_B', '_rand'))
_v['heavy_patient'] = _v.patient_id.isin(_heavy)
print('\nmean percentile rank in validation (heavy = 30 patients B picked the most benign from)')
print(_v.groupby(['heavy_patient', 'target'])[['pct_rand', 'pct_B']].mean().round(3).to_string())
"""), md(r"""
---
## 5. H3：高風險良性長什麼樣、是否像標籤雜訊

ISIC 2024 大多數良性沒有病理確認；`iddx_full == 'Benign'`（沒有更細的診斷）大致代表未切片，
`iddx_2` 有值通常表示有切片 / 更細的診斷，`Indeterminate ...` 是病理上無法確定的病灶。
"""), code(r"""
ben = df_train[df_train.target == 0]
mal = df_train[df_train.target == 1]
q99 = ben['risk'].quantile(.99)
groups = {
    'benign top1% risk': ben[ben.risk >= q99],
    'benign p95-99':     ben[(ben.risk >= ben.risk.quantile(.95)) & (ben.risk < q99)],
    'benign random':     ben.sample(min(20000, len(ben)), random_state=0),
    'malignant':         mal,
}

def describe(d):
    return pd.Series({
        'n': len(d),
        'n_patients': d.patient_id.nunique(),
        'top10_patient_share': d.patient_id.value_counts().head(10).sum() / len(d),
        'iddx_full == Benign (no detail)': (d.iddx_full == 'Benign').mean(),
        'has iddx_2': d.iddx_2.notna().mean(),
        'Indeterminate (iddx_2)': d.iddx_2.fillna('').str.startswith('Indeterminate').mean(),
        'has lesion_id': d.lesion_id.notna().mean(),
        'median dnn_lesion_conf': d.tbp_lv_dnn_lesion_confidence.median(),
        'median nevi_conf': d['tbp_lv_nevi_confidence'].median() if 'tbp_lv_nevi_confidence' in d else np.nan,
        'median diam_mm': d.clin_size_long_diam_mm.median(),
        'median age': d.age_approx.median(),
    })

print(pd.DataFrame({k: describe(v) for k, v in groups.items()}).round(3).to_string())
print('\niddx_2 / iddx_3 among top-1% risk benign:')
print(groups['benign top1% risk'][['iddx_2', 'iddx_3']].fillna('-').value_counts().head(15).to_string())
print('\nattribution share:')
print(pd.DataFrame({k: v.attribution.value_counts(normalize=True) for k, v in groups.items()}).round(3).fillna(0).to_string())
print('\nanatomical site share:')
print(pd.DataFrame({k: v.anatom_site_general.value_counts(normalize=True) for k, v in groups.items()
                    if 'anatom_site_general' in v.columns}).round(3).fillna(0).to_string())
"""), code(r"""
# 「連 random 訓練的 GBDT 都給很高分」的高風險良性 = 最可能是不可分辨 / 標錯的病例 → 輸出清單人工檢視
mal_med = S['random'].loc[S['random'].target == 1, 'pct'].median()
suspect = (S['random'][(S['random'].target == 0) & (S['random'].pct >= mal_med)]
           .join(df_train.set_index('isic_id')[['patient_id', 'iddx_full', 'iddx_2', 'lesion_id', 'attribution',
                                                 'clin_size_long_diam_mm', 'age_approx']])
           .sort_values('pct', ascending=False))
print(f'benign scored above the median malignant by random-GBDT: {len(suspect)} '
      f'({len(suspect) / (df_train.target == 0).sum():.3%} of benign); '
      f'{(suspect.risk >= q99).mean():.1%} of them are top-1% risk')
print(describe(df_train.set_index('isic_id').loc[suspect.index].reset_index()).round(3).to_string())
suspect.to_csv(DIAG_DIR / 'suspect_benign_for_review.csv')
print('saved ->', DIAG_DIR / 'suspect_benign_for_review.csv')
"""), code(r"""
# 縮圖：每列 12 張
def show_grid(rows, n=12, fname=None):
    fig, axes = plt.subplots(len(rows), n, figsize=(n * 1.25, len(rows) * 1.5))
    for r, (title, ids) in enumerate(rows.items()):
        ids = list(ids)[:n]
        for k in range(n):
            ax = axes[r, k]; ax.axis('off')
            if k < len(ids) and (IMG_DIR / f'{ids[k]}.jpg').exists():
                ax.imshow(Image.open(IMG_DIR / f'{ids[k]}.jpg'))
        axes[r, 0].set_title(title, loc='left', fontsize=9, pad=2)
    plt.tight_layout()
    if fname: plt.savefig(DIAG_FIG_DIR / fname, dpi=110)
    plt.show()

demoted = pos_cmp[pos_cmp.in_region_B > 0].sort_values('d_fpr', ascending=False)
promoted_ben = ben_cmp.assign(d=ben_cmp.pct_B - ben_cmp.pct).sort_values('d', ascending=False)
show_grid({
    'benign, top risk': groups['benign top1% risk'].nlargest(12, 'risk').isic_id,
    'benign, suspect (random-GBDT also high)': suspect.index,
    'benign, random': groups['benign random'].isic_id,
    'malignant, random': mal.sample(12, random_state=0).isic_id,
    'malignant, most hurt by B (ΔFPR)': demoted.index,
    'benign, most promoted by B': promoted_ben.index,
}, fname='thumbnails.png')
print(demoted.head(12)[['risk', 'risk_pct_all', 'fpr', 'fpr_B']].round(4).to_string())
"""), md(r"""
---
## 6. 機制對照：拿掉影像衍生特徵後，B 還會輸 random 嗎？

如果 H1 是主因，模型看不到 `oof_*` 特徵時「依 risk 截斷」就不再直接扭曲某個輸入特徵，
B 與 random 的差距應該**明顯縮小**（不會完全消失，因為 risk 和其他 tabular 特徵也相關）。
若差距幾乎不變，主因就比較可能是 H2 / H3 或「訓練集良性分布偏移」本身。
"""), code(r"""
if RUN_MECHANISM_TEST:
    gap = pd.DataFrame({
        'with image feats': pauc['B_risk_only'] - pauc['random'],
        'without image feats': pauc['B_risk_only_noimg'] - pauc['random_noimg'],
    })
    print(pauc[['random', 'B_risk_only', 'random_noimg', 'B_risk_only_noimg']].mean().round(4).to_string())
    print('\nB − random gap:')
    print(gap.agg(['mean', 'std']).round(4).to_string())
    print('paired t-test of the two gaps: p =', round(ttest_rel(gap.iloc[:, 0], gap.iloc[:, 1]).pvalue, 4))
    print('shrink ratio =', round(1 - gap.iloc[:, 1].mean() / gap.iloc[:, 0].mean(), 3))
"""), md(r"""
---
## 7. 摘要
"""), code(r"""
summary = {
    'pAUC random / B / B_cap': ' / '.join(f'{pauc[n].mean():.4f}' for n in ['random', 'B_risk_only', 'B_cap']),
    '[H1] importance share of risk-derived feats (random → B)':
        f"{imp.loc[IMG_DERIVED, 'random'].sum():.3f} → {imp.loc[IMG_DERIVED, 'B_risk_only'].sum():.3f}",
    '[H1] Spearman(risk, ΔFPR) over malignant (>0 = 高 risk 惡性被 B 壓低)':
        round(spearmanr(pos_cmp['risk'], pos_cmp['d_fpr']).statistic, 3),
    '[H1] Δbenign damage from benign < p80 risk':
        round(decompose('B_risk_only')['benign damage (higher=worse)'].iloc[:2].sum(), 5),
    '[H2] pAUC recovered by patient cap (B_cap − B)': round(pauc['B_cap'].mean() - pauc['B_risk_only'].mean(), 4),
    '[H3] top1% risk benign: indeterminate share vs random benign':
        f"{describe(groups['benign top1% risk'])['Indeterminate (iddx_2)']:.3f} vs {describe(groups['benign random'])['Indeterminate (iddx_2)']:.3f}",
}
if RUN_MECHANISM_TEST:
    summary['[H1] gap shrink when image feats removed'] = round(1 - gap.iloc[:, 1].mean() / gap.iloc[:, 0].mean(), 3)
pd.Series(summary).to_frame('value')
"""), md(r"""
### 怎麼讀
- **H1 成立的樣子**：影像特徵重要度下降、PDP 在高分區變平；分解圖中損失集中在「高 risk 惡性 contrib 下降」和 / 或「低 risk 良性 damage 上升」；§6 拿掉影像特徵後差距明顯縮小。
- **H2 成立的樣子**：`B_cap` 收回大部分差距；被 B 大量選中的病人，在驗證時良性排名異常偏低。
- **H3 成立的樣子**：top-1% risk 良性中 Indeterminate / 有切片比例遠高於一般良性，縮圖肉眼難以和惡性區分。

可能的修正方向（依診斷結果選）：H1 → 改用不在特徵集裡的分數排序，或改成依 risk 機率抽樣並用 1/p 當 sample weight 校正；
H2 → 保留病人上限；H3 → 排除 / 降權可疑良性而不是集中挑它們。
""")]

nb = {'cells': cells, 'metadata': src['metadata'], 'nbformat': src['nbformat'], 'nbformat_minor': src['nbformat_minor']}
if DST.exists() and '--force' not in sys.argv:
    sys.exit(f'{DST} exists; pass --force to overwrite')
json.dump(nb, open(DST, 'w'), ensure_ascii=False, indent=1)
print('wrote', DST, len(cells), 'cells')
