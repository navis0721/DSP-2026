"""Build notebooks/top-model.author-milk10k.ipynb: MILK10k EVA02 multi-class image features (author data).

Features come from notebooks/train_milk10k.py (EVA02-small trained only on MILK10k, 11 classes; ISIC 2024 is never
seen, so no OOF is needed). Two versions are compared: `both` (clinical close-up + dermoscopic images) and `clin`
(clinical close-up only). Same validation as top-model.author-external.ipynb (cv: seed 1-9 x 5 folds;
loho: seed 1-3 x 7 hospitals); the setup / ablation / summary cells are reused from that notebook, so it must exist.

    python tools/build_author_milk10k.py
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=dl --ExecutePreprocessor.timeout=-1 top-model.author-milk10k.ipynb
"""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / 'notebooks'
ext = json.load(open(NB / 'top-model.author-external.ipynb'))
src = lambda i: ''.join(ext['cells'][i]['source'])


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n').splitlines(keepends=True)}


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(keepends=True)}


def clean(c):
    return dict(c, outputs=[], execution_count=None) if c['cell_type'] == 'code' else c


def sub(s, pairs):
    for a, b in pairs:
        assert a in s, a
        s = s.replace(a, b)
    return s


cells = [md(r"""
# MILK10k 影像模型的多類機率特徵（author 資料）

`notebooks/train_milk10k.py`：EVA02-small 只用 MILK10k（ISIC 2025 challenge，5,240 病灶）訓練 11 類分類器，
加上模擬 3D TBP 的低解析度增強，再對 ISIC 2024 全部影像推論（5 fold 模型平均）。模型沒看過 ISIC 2024，所以不需要 OOF。

| 版本 | 訓練影像 |
|---|---|
| `both` | 臨床近拍＋皮膚鏡（每個病灶兩張，當獨立樣本） |
| `clin` | 只用臨床近拍（與 TBP 裁切圖的 domain 較接近） |

| 特徵（`mk_{版本}__*`） | 說明 |
|---|---|
| `g_mel`、`g_bcc`、`g_scc`、`g_benign` | 合併組機率：MEL / BCC / SCCKA+AKIEC / 6 個良性類（MAL_OTH 只有 9 個訓練病例，不單獨用） |
| `malig` | MEL+BCC+SCCKA+MAL_OTH |
| `*_pz` | 病人內 z-score（病灶相對同一病人其他病灶；單一病灶的病人 = 0） |
| `c_*` | 11 類原始機率 |

模型 / 抽樣 / folds 與 `top-model.author-external.ipynb` 完全相同，只加特徵。
""")]
cells += [clean(c) for c in ext['cells'][1:29]]          # setup … run_sampling_experiment

cells += [md('---\n## 0. MILK10k 模型本身（MILK10k 5-fold CV）'), code(r"""
MK_FILE = {'both': 'both', 'clin': 'clinical'}   # 特徵前綴 -> train_milk10k.py 的輸出 tag
for tag in ['both', 'clin']:
    s = pd.read_csv(f'../data/artifacts/milk10k_eva_{MK_FILE[tag]}_cv_summary.csv')
    keep = [c for c in s.columns if c.endswith(('macro_auc', 'malig_auc', 'mel_auc', 'bal_acc'))]
    print(f'[{tag}] 5-fold 平均（clean = 原圖；tbp = 先縮到 128px；clin_ = 只看臨床近拍）')
    display(s[keep].mean().to_frame(tag).T.round(4))
""")]

cells += [md('---\n## 1. 建立 MILK10k 特徵'), code(r"""
import sys
sys.path.insert(0, '../tools')
from external_features import REGISTRY_MAP

MK_TAGS = ['both', 'clin']
MK_GRP = ['g_mel', 'g_bcc', 'g_scc', 'g_benign', 'malig']
MK_PZ = ['malig', 'g_mel', 'g_bcc', 'g_scc']
MK_CLS = ['akiec', 'bcc', 'ben_oth', 'bkl', 'df', 'inf', 'mal_oth', 'mel', 'nv', 'sccka', 'vasc']

for tag in MK_TAGS:
    f = pd.read_parquet(f'../data/artifacts/milk10k_eva_{MK_FILE[tag]}_isic2024.parquet')
    f = f.rename(columns={c: f'mk_{tag}__' + c[len('milk_'):] for c in f.columns if c.startswith('milk_')})
    f = f.rename(columns={f'mk_{tag}__{c}': f'mk_{tag}__c_{c}' for c in MK_CLS})
    n0 = len(df_train)
    df_train = df_train.merge(f, how='left', on='isic_id')
    assert len(df_train) == n0
    mk_cols = [c for c in f.columns if c.startswith('mk_')]
    assert df_train[mk_cols].notna().all().all(), f'{tag}: 有影像沒有 MILK10k 特徵'
    for c in MK_PZ:
        col = f'mk_{tag}__{c}'
        g = df_train.groupby('patient_id')[col]
        df_train[f'{col}_pz'] = ((df_train[col] - g.transform('mean')) / g.transform('std')).replace([np.inf, -np.inf], np.nan).fillna(0)

df_train['hosp'] = df_train['attribution'].astype(str).map({k: v[0] for k, v in REGISTRY_MAP.items()})
assert df_train['hosp'].notna().all()

MK = {}
for tag in MK_TAGS:
    raw = [f'mk_{tag}__{c}' for c in MK_GRP]
    pz = [f'mk_{tag}__{c}_pz' for c in MK_PZ]
    MK[f'{tag}_raw'] = raw
    MK[tag] = raw + pz
    MK[f'{tag}_11'] = [f'mk_{tag}__c_{c}' for c in MK_CLS] + [f'mk_{tag}__malig', f'mk_{tag}__malig_pz']

# 安慰劑：把 `both` 主特徵整塊在病灶之間隨機打亂（保留分布與欄位間相關，去掉與病灶的對應）
_perm = np.random.default_rng(2024).permutation(len(df_train))
for c in MK['both']:
    df_train[f'placebo_{c}'] = df_train[c].to_numpy()[_perm]
MK['placebo'] = [f'placebo_{c}' for c in MK['both']]
display(df_train[MK['both'] + MK['clin']].describe().T.round(4))
""")]

cells += [md(r"""
## 2. 描述性分析
單變量 AUC：整體、**院內**（各醫院 AUC 以陽性數加權）、各惡性類型 vs 全部良性；與既有影像分數（`oof_eva_score`、`oof_edgenext_score`，ISIC 2024 OOF）比較，
並看和既有分數的 Spearman 相關（越低代表越可能帶來新資訊）。
"""), code(r"""
from scipy.stats import spearmanr

def auc_(y, x):
    x = np.asarray(x, float); m = ~np.isnan(x)
    return roc_auc_score(y[m], x[m]) if len(np.unique(y[m])) == 2 else np.nan

def within_auc(df, col, y='target'):
    r = [(auc_(g[y].to_numpy(), g[col]), g[y].sum()) for _, g in df.groupby('hosp')]
    r = [(a, w) for a, w in r if not np.isnan(a)]
    return np.average([a for a, _ in r], weights=[w for _, w in r])

dx = df_train['iddx_3'].astype(str)
sub_mel = df_train[(df_train.target == 0) | dx.str.contains('elanoma')]
sub_bcc = df_train[(df_train.target == 0) | dx.str.contains('Basal')]
sub_scc = df_train[(df_train.target == 0) | dx.str.contains('Squamous')]
print(f'陽性：全部 {df_train.target.sum()}，melanoma {sub_mel.target.sum()}，BCC {sub_bcc.target.sum()}，SCC {sub_scc.target.sum()}')
rows = []
desc_cols = ['oof_eva_score', 'oof_edgenext_score'] + [f'mk_{t}__{c}' for t in MK_TAGS for c in MK_GRP + ['malig_pz']]
for c in desc_cols:
    rows.append({'feature': c, 'AUC_all': auc_(df_train.target.to_numpy(), df_train[c]), 'AUC_within_hosp': within_auc(df_train, c),
                 'AUC_melanoma': auc_(sub_mel.target.to_numpy(), sub_mel[c]), 'AUC_bcc': auc_(sub_bcc.target.to_numpy(), sub_bcc[c]),
                 'AUC_scc': auc_(sub_scc.target.to_numpy(), sub_scc[c]),
                 'pAUC_all': custom_metric_raw(df_train[c].to_numpy(), df_train.target.to_numpy()),
                 'spearman_vs_eva': spearmanr(df_train[c], df_train['oof_eva_score'])[0]})
desc = pd.DataFrame(rows).set_index('feature')
display(desc.round(3))
desc.to_csv('../data/artifacts/ablation_author_milk10k_desc.csv')
""")]

run = sub(src(35), [
    ("Path('../data/artifacts/ablation_author_external.csv')", "Path('../data/artifacts/ablation_author_milk10k.csv')"),
    ("""FEATSETS = {
    'base': [],
    '+inc_rate': EXT['inc_rate'],
    '+inc_registry': EXT['inc_registry'],
    '+ita': EXT['ita'],
    '+inc_rate+ita': EXT['inc_rate'] + EXT['ita'],
}""", """FEATSETS = {
    'base': [],
    'base_rerun': [],                      # 同 base、在本 notebook 重跑：檢查沿用的 base 快取是否可重現
    '+both_raw': MK['both_raw'],           # 合併組機率＋malig
    '+clin_raw': MK['clin_raw'],
    '+both': MK['both'],                   # ＋病人內 z-score（主比較）
    '+clin': MK['clin'],
    '+both_11': MK['both_11'],             # 11 類原始機率＋malig（含病人內 z）
    '+clin_11': MK['clin_11'],
    '+both+clin': MK['both'] + MK['clin'],
    'placebo': MK['placebo'],              # 安慰劑：+both 的特徵整塊在病灶間打亂
}

# base 與 author-external 的 base 設定相同 -> 先帶入已跑過的列（設定不同時 run_ext 會自動丟掉重跑）
_prev = Path('../data/artifacts/ablation_author_external.csv')
if not EXT_RESULTS_PATH.exists() and _prev.exists():
    _p = pd.read_csv(_prev)
    _p[_p.name == 'base'].to_csv(EXT_RESULTS_PATH, index=False)"""),
])
cells += [md('---\n## 3. 模型 ablation（同 author-external）'), code(run),
          md('### 3a. 標準 CV（seed 1–9 × 5）'), code(src(37)),
          md('### 3b. Leave-one-hospital-out（seed 1–3 × 7 家）'), code(src(39))]

cells += [md('---\n## 4. 結果'),
          code(src(41)),
          code(sub(src(42), [('ablation_author_external_summary.csv', 'ablation_author_milk10k_summary.csv'),
                             ('ablation_author_external_loho_per_hospital.csv', 'ablation_author_milk10k_loho_per_hospital.csv')])),
          code(r"""
# both vs clin 直接配對比較（同 seed / fold）
for scheme, sel in [('cv', R.scheme == 'cv'), ('loho pooled', (R.scheme == 'loho') & (R.fold == 'pooled'))]:
    piv = R[sel].pivot_table(index=['random_seed', 'fold'], columns='name', values='pauc')
    for a, b in [('+clin', '+both'), ('+clin_raw', '+both_raw'), ('+clin_11', '+both_11')]:
        d = piv[a] - piv[b]
        print(f'{scheme:12s} {a:10s} − {b:10s}: Δ = {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}（p = {ttest_rel(piv[a], piv[b]).pvalue:.3g}，n = {len(d)}）')
"""),
          code(r"""
# 特徵重要度（seed 1 fold 0）
tr_idx, va_idx = next(iter(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(df_train, y=df_train.target, groups=df_train[group_col])))
tr, va = df_train.iloc[tr_idx], df_train.iloc[va_idx]
for FS in ['+both', '+clin']:
    cols = BASE_COLS + FEATSETS[FS]
    x, y = Pipeline([('s1', RandomOverSampler(sampling_strategy=0.003, random_state=1)),
                     ('s2', RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=1))]).fit_resample(tr[cols], tr['target'])
    clf = make_catboost(ablation_model_config, 1)
    clf.fit(Pool(x, y.values, cat_features=cat_cols), eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
    imp = pd.Series(clf.get_feature_importance(), index=cols).sort_values(ascending=False)
    show = FEATSETS[FS] + [c for c in ['oof_eva_score', 'oof_edgenext_score', 'oof_edgenext_score_m', 'oof_eva_score_mean_tmp'] if c in cols]
    print(f'[{FS}] 共 {len(cols)} 個特徵')
    display(pd.DataFrame({'importance': imp, 'rank': imp.rank(ascending=False)}).loc[show].round(3))
""")]

nb = {'cells': cells, 'metadata': ext['metadata'], 'nbformat': ext['nbformat'], 'nbformat_minor': ext['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-milk10k.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
