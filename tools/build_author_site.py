"""Build notebooks/top-model.author-site.ipynb: body-site melanoma priors (author data).

Features from tools/site_features.py (CI5-XII detailed sub-site rates, UTHSC 2024 relative tumour density,
patient's own lesion layout). Same validation as top-model.author-external.ipynb (cv: seed 1-9 x 5 folds;
loho: seed 1-3 x 7 hospitals); the ablation / summary code cells are reused from that notebook, so it must exist.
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
# 部位別黑色素瘤先驗特徵（author 資料）

| 特徵 | 來源 | 說明 |
|---|---|---|
| `mel_rtd_fine` | UTHSC 2024（Skin Health Dis, doi:10.1002/ski2.463）Table 1 病例數＋Table 4 %BSA | 性別 × 細部位（`tbp_lv_location`，去掉左右）的相對腫瘤密度 RTD =（該部位病例 %）/（該部位體表面積 %）；與醫院無關 |
| `mel_rtd_ci5` | CI5-XII detailed（C43.0–C43.7）＋同上 %BSA | 登記處 × 性別 × 年齡內，四大部位的病例占比 / %BSA；只保留部位效應 |
| `mel_site_inc` | 同上 | log10（部位別發生率 / %BSA）：含登記處與年齡的絕對水準（對照組，類似先前的 `inc_rate`） |
| `kc_rtd_bcc`, `kc_rtd_scc` | Subramaniam 2017（JAMA Dermatol 153:175, QSkin Queensland）Table 1 | BCC / SCC 的 RTD × 細部位（`tbp_lv_location`）；Lund–Browder %BSA；與醫院無關 |
| `kc_rtd_*_sex` | 同上補充資料 eTable 2 | 性別 × 細部位的 BCC / SCC RTD（性別缺失用整體值）|
| `kc_rtd_*_age` | 同上 Table 2 | 40–54 / 55–69 歲兩組 RTD，依年齡在 47–62 歲間線性內插（範圍外取端點） |
| `mel_rr_lesion`, `pat_site_share` | CI5 部位占比＋病人自己的病灶分布 | log2（族群部位占比 / 病人在該部位的病灶占比）：用病人自己的病灶分布取代族群體表面積表 |

C43.8（重疊）與 C43.9（未指明）依各部位比例分攤。CI5 的 BCC/SCC（C44）不能用（NY、Queensland、NSW/ACT、Austria 沒登錄角質細胞癌，Basel 只有 SCC），所以 BCC/SCC 改用 Subramaniam 2017 的部位分布。
模型 / 抽樣 / folds 與 `top-model.author-external.ipynb` 完全相同。
""")]
cells += [clean(c) for c in ext['cells'][1:29]]          # setup … run_sampling_experiment

cells += [md('---\n## 1. 建立部位特徵'), code(r"""
import sys
sys.path.insert(0, '../tools')
from external_features import REGISTRY_MAP
from site_features import site_features, rtd_fine_table, kc_rtd_table, SITE_FEATSETS, SITE_RATES_PATH

df_train = pd.concat([df_train, site_features(df_train)], axis=1)
df_train['hosp'] = df_train['attribution'].astype(str).map({k: v[0] for k, v in REGISTRY_MAP.items()})
assert df_train['hosp'].notna().all()
SITE_COLS = sorted(set(sum(SITE_FEATSETS.values(), [])))

# 安慰劑特徵（固定 seed）
_rng = np.random.default_rng(2024)
df_train['placebo_noise'] = _rng.random(len(df_train))
_key = df_train['sex'].astype(str) + '|' + df_train['tbp_lv_location'].astype(str).str.replace(r'^(Left|Right) ', '', regex=True)
_lev = sorted(_key.unique())
df_train['placebo_site'] = _key.map(dict(zip(_lev, _rng.lognormal(0, 1, len(_lev))))).to_numpy()
display(rtd_fine_table().unstack(0).round(2))
display(kc_rtd_table().round(2))
display(df_train[SITE_COLS].describe().T.round(3))
"""), md(r"""
## 2. 描述性分析
單變量 AUC：整體、**院內**（各醫院 AUC 以陽性數加權）、各惡性類型 vs 良性（外部先驗是否和 ISIC 的部位分布一致）。
"""), code(r"""
def auc_(y, x):
    x = np.asarray(x, float); m = ~np.isnan(x)
    return roc_auc_score(y[m], x[m]) if len(np.unique(y[m])) == 2 else np.nan

def within_auc(df, col, y='target'):
    r = [(auc_(g[y].to_numpy(), g[col]), g[y].sum()) for _, g in df.groupby('hosp')]
    r = [(a, w) for a, w in r if not np.isnan(a)]
    return np.average([a for a, _ in r], weights=[w for _, w in r])

dx = df_train['iddx_3'].astype(str)
mel = df_train[(df_train.target == 0) | dx.str.contains('elanoma')]
bcc = df_train[(df_train.target == 0) | dx.str.contains('Basal')]
scc = df_train[(df_train.target == 0) | dx.str.contains('Squamous')]
rows = []
for c in SITE_COLS + ['age_approx']:
    rows.append({'feature': c, 'AUC_all': auc_(df_train.target.to_numpy(), df_train[c]), 'AUC_within_hosp': within_auc(df_train, c),
                 'AUC_melanoma': auc_(mel.target.to_numpy(), mel[c]), 'AUC_bcc': auc_(bcc.target.to_numpy(), bcc[c]),
                 'AUC_scc': auc_(scc.target.to_numpy(), scc[c])})
display(pd.DataFrame(rows).set_index('feature').round(3))
""")]

run = sub(src(35), [
    ("Path('../data/artifacts/ablation_author_external.csv')", "Path('../data/artifacts/ablation_author_site.csv')"),
    ("""FEATSETS = {
    'base': [],
    '+inc_rate': EXT['inc_rate'],
    '+inc_registry': EXT['inc_registry'],
    '+ita': EXT['ita'],
    '+inc_rate+ita': EXT['inc_rate'] + EXT['ita'],
}""", """FEATSETS = {'base': [], **SITE_FEATSETS, '+rtd_fine+rr_lesion': SITE_FEATSETS['+rtd_fine'] + SITE_FEATSETS['+rr_lesion'],
            '+rtd_all': SITE_FEATSETS['+rtd_fine'] + SITE_FEATSETS['+rtd_kc_sex'],
            'base_rerun': [],   # 同 base 設定、在本 notebook 重跑：檢查沿用的 base 快取是否可重現
            'placebo_noise': ['placebo_noise'],   # 安慰劑：純隨機數
            'placebo_site': ['placebo_site']}     # 安慰劑：每個（性別 × 細部位）一個隨機常數，結構同 mel_rtd_fine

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
          code(sub(src(42), [('ablation_author_external_summary.csv', 'ablation_author_site_summary.csv'),
                             ('ablation_author_external_loho_per_hospital.csv', 'ablation_author_site_loho_per_hospital.csv')])),
          code(r"""
# 特徵重要度（+rtd_all，seed 1 fold 0）
FS = '+rtd_all'
cols = BASE_COLS + FEATSETS[FS]
tr_idx, va_idx = next(iter(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(df_train, y=df_train.target, groups=df_train[group_col])))
tr, va = df_train.iloc[tr_idx], df_train.iloc[va_idx]
x, y = Pipeline([('s1', RandomOverSampler(sampling_strategy=0.003, random_state=1)),
                 ('s2', RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=1))]).fit_resample(tr[cols], tr['target'])
clf = make_catboost(ablation_model_config, 1)
clf.fit(Pool(x, y.values, cat_features=cat_cols), eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
imp = pd.Series(clf.get_feature_importance(), index=cols).sort_values(ascending=False)
print(f'共 {len(cols)} 個特徵')
display(pd.DataFrame({'importance': imp, 'rank': imp.rank(ascending=False)}).loc[FEATSETS[FS] + ['anatom_site_general', 'tbp_lv_location', 'age_approx']].round(3))
""")]

nb = {'cells': cells, 'metadata': ext['metadata'], 'nbformat': ext['nbformat'], 'nbformat_minor': ext['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-site.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
