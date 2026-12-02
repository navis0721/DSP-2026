"""Build notebooks/top-model.author-external.ipynb: external-knowledge features (author data).

  inc_rate      : CI5-XII melanoma incidence for (registry matched to hospital, sex, age)
  inc_registry  : registry age-standardised rate (hospital-level constant, for contrast)
  ita           : ITA skin tone of the lesion surroundings (+ patient median, within-hospital rank, deviation)

Two validation schemes:
  cv   : the author ablation folds (StratifiedGroupKFold by patient, seed 1-9 x 5 folds) -> comparable to csv
  loho : leave-one-hospital-out (7 folds, seed 1-3); the held-out hospital's one-hot is never seen in training
Setup cells are copied from top-model.author-fixes.ipynb (up to run_sampling_experiment).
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
# 外部資料特徵：族群發生率（CI5-XII）與膚色 ITA（author 資料）

| 特徵 | 來源 | 說明 |
|---|---|---|
| `inc_rate` | IARC CI5-XII（2013–2017）| 醫院對應癌症登記處 × 性別 × 年齡的黑色素瘤發生率（log10，每 10 萬人年；年齡在兩個 5 歲組間內插） |
| `inc_registry` | 同上 | 登記處的年齡標準化發生率（世界標準人口）→ 每家醫院一個常數，當作「醫院層級外部特徵」對照組 |
| `ita_*` | Chardon 1991 公式 | ITA = arctan((Lext−50)/Bext)：病灶周圍皮膚；病人中位數、病人在**院內**的百分位、病灶相對病人中位數的偏差 |

醫院 → 登記處：MSK → New York State；Barcelona → Girona+Tarragona；Basel → Basel；Frazer → Queensland；
ACEMID MIA → NSW/ACT；ViDIR → Austria；Athens → **代理值**（CI5-XII 沒有希臘：Cyprus + 南義大利登記處）。

驗證：`cv`（作者 ablation 的 folds，seed 1–9 × 5）與 `loho`（leave-one-hospital-out，seed 1–3 × 7 家）。
模型 / 抽樣與 `baseline_imblearn` 完全相同，只加特徵。

資料來源：Bray F, et al. (eds). *Cancer Incidence in Five Continents, Vol. XII*. IARC 2023. https://ci5.iarc.who.int/ci5-xii/download
""")]
cells += [clean(c) for c in fixes['cells'][1:29]]          # setup … run_sampling_experiment

cells += [md('---\n## 1. 建立外部特徵'), code(r"""
import sys
sys.path.insert(0, '../tools')
from external_features import add_external_features, load_rates, asr_world, REGISTRY_MAP

df_train = add_external_features(df_train)
df_train['hosp'] = df_train['attribution'].astype(str).map({k: v[0] for k, v in REGISTRY_MAP.items()})
assert df_train['hosp'].notna().all()

rates = load_rates()
display(asr_world(rates).pivot(index='registry', columns='sex', values='asr_world').round(1))

EXT = {
    'inc_rate': ['inc_rate'],
    'inc_registry': ['inc_registry'],
    'ita': ['ita_ext', 'ita_patient_med', 'ita_patient_hrank', 'ita_patient_dev'],
}
display(df_train[sum(EXT.values(), [])].describe().T.round(3))
""")]

cells += [md(r"""
## 2. 描述性分析

- 單變量 AUC：整體 vs **院內**（各醫院 AUC 以陽性數加權平均）。整體 AUC 會混入「醫院間陽性率差異」，院內 AUC 才是同一家醫院內真正的區辨力。
- 病人層級：病人是否有任何惡性病灶。
"""), code(r"""
from scipy.stats import spearmanr

def auc_(y, x):
    x = np.asarray(x, float); m = ~np.isnan(x)
    return roc_auc_score(y[m], x[m]) if len(np.unique(y[m])) == 2 else np.nan

def within_auc(df, col, y='target'):
    r = [(auc_(g[y].to_numpy(), g[col]), g[y].sum()) for _, g in df.groupby('hosp')]
    r = [(a, w) for a, w in r if not np.isnan(a)]
    return np.average([a for a, _ in r], weights=[w for _, w in r])

rows = []
for c in ['age_approx', 'inc_rate', 'inc_registry', 'ita_ext', 'ita_patient_med', 'ita_patient_hrank', 'ita_patient_dev', 'tbp_lv_Lext']:
    rows.append({'feature': c, 'AUC_all': auc_(df_train.target.to_numpy(), df_train[c]), 'AUC_within_hosp': within_auc(df_train, c)})
lesion_auc = pd.DataFrame(rows).set_index('feature')

pat = df_train.groupby('patient_id').agg(target=('target', 'max'), hosp=('hosp', 'first'), age_approx=('age_approx', 'median'),
                                         inc_rate=('inc_rate', 'median'), inc_registry=('inc_registry', 'first'),
                                         ita_patient_med=('ita_patient_med', 'first'), ita_patient_hrank=('ita_patient_hrank', 'first'),
                                         n_lesions=('target', 'size'))
rows = []
for c in ['age_approx', 'inc_rate', 'inc_registry', 'ita_patient_med', 'ita_patient_hrank', 'n_lesions']:
    rows.append({'feature': c, 'AUC_all': auc_(pat.target.to_numpy(), pat[c]), 'AUC_within_hosp': within_auc(pat, c)})
patient_auc = pd.DataFrame(rows).set_index('feature')
print(f'lesion-level（{len(df_train)} lesions, {df_train.target.sum()} malignant）'); display(lesion_auc.round(3))
print(f'patient-level（{len(pat)} patients, {pat.target.sum()} with ≥1 malignant）'); display(patient_auc.round(3))

print('院內 Spearman(inc_rate, age):')
display(df_train.groupby('hosp')[['inc_rate', 'age_approx']].corr(method='spearman').xs('age_approx', level=1)['inc_rate'].round(3))
"""), code(r"""
hosp = df_train.groupby('hosp').agg(n=('target', 'size'), lesion_rate=('target', 'mean'), asr=('inc_registry', lambda s: 10 ** s.iloc[0]),
                                    ita_q25=('ita_ext', lambda s: s.quantile(.25)), ita_med=('ita_ext', 'median'),
                                    ita_q75=('ita_ext', lambda s: s.quantile(.75)))
hosp['patient_rate'] = pat.groupby('hosp').target.mean()
hosp['lesions_per_patient'] = df_train.groupby('hosp').size() / pat.groupby('hosp').size()
display(hosp.sort_values('asr').round(4))
print('7 家醫院：Spearman(ASR, lesion_rate) = %.2f, Spearman(ASR, patient_rate) = %.2f'
      % (spearmanr(hosp.asr, hosp.lesion_rate)[0], spearmanr(hosp.asr, hosp.patient_rate)[0]))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for h, g in df_train.groupby('hosp'):
    ax[0].hist(g['ita_ext'], bins=80, range=(-60, 60), density=True, histtype='step', label=h)
ax[0].set_xlabel('ITA of surrounding skin (°)'); ax[0].set_title('ITA by hospital (Vectra, not calibrated)'); ax[0].legend(fontsize=7)
r = rates[rates.age_lo.between(20, 85)]
for (reg, s), g in r.groupby(['registry', 'sex']):
    ax[1].plot(g.age_lo + 2.5, g.rate_per_100k, ls='-' if s == 'male' else '--', label=f'{reg} {s[0]}')
ax[1].set_yscale('log'); ax[1].set_xlabel('age'); ax[1].set_ylabel('melanoma / 100k py'); ax[1].set_title('CI5-XII age-specific incidence')
ax[1].legend(fontsize=6, ncol=2)
plt.tight_layout(); plt.savefig('../data/artifacts/author_external_desc.png', dpi=120); plt.show()
""")]

cells += [md(r"""
---
## 3. 模型 ablation

`baseline_imblearn` 的特徵（`feature_cols` 扣掉 `columns_to_drop`）＋外部特徵；抽樣（RandomOver 0.003 → RandomUnder 0.01）、
CatBoost 參數、early stopping 方式全部沿用 author ablation。結果寫入 `ablation_author_external.csv`，同設定已跑過的 seed 會直接沿用。

LOHO：留出一家醫院當 validation；每個 seed 另外把 7 家的預測串起來算一次 **pooled** pAUC（需要跨醫院分數可比，較接近真實 hidden test）。
"""), code(r"""
EXT_RESULTS_PATH = Path('../data/artifacts/ablation_author_external.csv')
BASE_COLS = [c for c in feature_cols if c not in columns_to_drop]
FEATSETS = {
    'base': [],
    '+inc_rate': EXT['inc_rate'],
    '+inc_registry': EXT['inc_registry'],
    '+ita': EXT['ita'],
    '+inc_rate+ita': EXT['inc_rate'] + EXT['ita'],
}
HOSPITALS = sorted(df_train['hosp'].unique())


def ext_splits(scheme, seed):
    if scheme == 'cv':
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        yield from ((k, tr, va, f'fold{k}') for k, (tr, va) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])))
    else:
        h = df_train['hosp'].to_numpy()
        for k, name in enumerate(HOSPITALS):
            yield k, np.where(h != name)[0], np.where(h == name)[0], name


def run_ext(name, scheme, seeds, mc=None):
    mc = ablation_model_config if mc is None else mc
    cols = BASE_COLS + FEATSETS[name]
    cfg_json = json.dumps({'cols': cols, 'scheme': scheme, 'model': mc.dict()}, sort_keys=True)
    old = pd.read_csv(EXT_RESULTS_PATH) if EXT_RESULTS_PATH.exists() else pd.DataFrame(columns=['name', 'scheme', 'random_seed', 'config'])
    same = (old['name'] == name) & (old['scheme'] == scheme)
    stale = same & (old['config'] != cfg_json)
    old = old[~stale]
    done = set(old.loc[same[~stale], 'random_seed'])
    todo = [s for s in seeds if s not in done]
    print(f'[{name} / {scheme}] seeds to run: {todo or "none (cached)"}')
    y_all, pid_all = df_train['target'].to_numpy(), df_train['patient_id'].to_numpy()
    for seed in todo:
        rows, pooled = [], np.full(len(df_train), np.nan)
        for k, tr_idx, va_idx, label in ext_splits(scheme, seed):
            t0 = time.time()
            tr, va = df_train.iloc[tr_idx], df_train.iloc[va_idx]
            x, y = Pipeline([
                ('sampler_1', RandomOverSampler(sampling_strategy=0.003, random_state=seed)),
                ('sampler_2', RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=seed)),
            ]).fit_resample(tr[cols], tr['target'])
            clf = make_catboost(mc, seed)
            clf.fit(Pool(x, y.values, cat_features=cat_cols),
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
            p = clf.predict_proba(va[cols])[:, 1]
            pooled[va_idx] = p
            yv = va['target'].to_numpy()
            rows.append({'name': name, 'scheme': scheme, 'random_seed': seed, 'fold': label, 'n_pos_val': int(yv.sum()),
                         'pauc': custom_metric_raw(p, yv), 'auroc': roc_auc_score(yv, p),
                         'pat_top15': patient_topk_sens(yv, p, va['patient_id'].to_numpy()),
                         'seconds': time.time() - t0, 'config': cfg_json})
        if scheme == 'loho':
            rows.append({'name': name, 'scheme': scheme, 'random_seed': seed, 'fold': 'pooled', 'n_pos_val': int(y_all.sum()),
                         'pauc': custom_metric_raw(pooled, y_all), 'auroc': roc_auc_score(y_all, pooled),
                         'pat_top15': patient_topk_sens(y_all, pooled, pid_all), 'seconds': np.nan, 'config': cfg_json})
        print(f'  seed {seed}: ' + '  '.join(f"{r['fold'][:12]}={r['pauc']:.4f}" for r in rows))
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        old.to_csv(EXT_RESULTS_PATH, index=False)
    return old[(old['name'] == name) & (old['scheme'] == scheme)]


def patient_topk_sens(y, p, pid, k=15):
    d = pd.DataFrame({'y': y, 'p': p, 'pid': pid})
    d['r'] = d.groupby('pid')['p'].rank(ascending=False, method='first')
    return d.loc[d.r <= k, 'y'].sum() / max(d['y'].sum(), 1)
"""), md('### 3a. 標準 CV（author folds，seed 1–9 × 5）'), code(r"""
for name in FEATSETS:
    run_ext(name, 'cv', range(1, 10))
"""), md('### 3b. Leave-one-hospital-out（seed 1–3 × 7 家）'), code(r"""
for name in FEATSETS:
    run_ext(name, 'loho', range(1, 4))
""")]

cells += [md('---\n## 4. 結果'), code(r"""
R = pd.read_csv(EXT_RESULTS_PATH)

def paired(df, ref='base', metric='pauc'):
    piv = df.pivot_table(index=['random_seed', 'fold'], columns='name', values=metric)
    out = []
    for n in FEATSETS:
        d = piv[n] - piv[ref]
        out.append({'name': n, metric: piv[n].mean(), f'd_vs_{ref}': d.mean(), 'se': d.std() / np.sqrt(d.notna().sum()),
                    'win_rate': (d > 0).mean() if n != ref else np.nan,
                    'p_paired': ttest_rel(piv[n], piv[ref]).pvalue if n != ref else np.nan})
    return pd.DataFrame(out).set_index('name')

cv = R[R.scheme == 'cv']
cv_sum = paired(cv).join(paired(cv, metric='auroc')[['auroc', 'd_vs_base']].rename(columns={'d_vs_base': 'd_auroc'}))
print('標準 CV（45 folds）'); display(cv_sum.round(4))

# 對照：同 seed/fold 的 baseline_imblearn（原 ablation csv）是否重現
abl = pd.read_csv('../data/artifacts/ablation_benign_sampling_author.csv')
b0 = abl[abl.name == 'baseline_imblearn'].pauc.mean()
print(f'baseline_imblearn（原 csv）pAUC = {b0:.4f}；這裡 base = {cv[cv.name == "base"].pauc.mean():.4f}')
"""), code(r"""
lo = R[R.scheme == 'loho']
per_h = lo.pivot_table(index='fold', columns='name', values='pauc', aggfunc='mean')[list(FEATSETS)]
per_h.insert(0, 'n_pos', lo.groupby('fold').n_pos_val.first())
for n in list(FEATSETS)[1:]:
    per_h[f'Δ{n}'] = per_h[n] - per_h['base']
order = HOSPITALS + ['pooled']
print('LOHO pAUC（3 seeds 平均）；pooled = 7 家預測串起來算'); display(per_h.loc[order].round(4))

hosp_only = lo[lo.fold != 'pooled']
w = hosp_only.groupby('fold').n_pos_val.first()
wmean = hosp_only.groupby(['name', 'fold']).pauc.mean().unstack().mul(w, axis=1).sum(1) / w.sum()
lo_sum = paired(lo[lo.fold == 'pooled'])[['pauc', 'd_vs_base', 'se']].rename(columns={'pauc': 'pooled_pauc', 'd_vs_base': 'd_pooled', 'se': 'se_pooled'})
lo_sum['per_hosp_wmean'] = wmean
lo_sum['d_per_hosp_wmean'] = wmean - wmean['base']
display(lo_sum.round(4))

summary = cv_sum[['pauc', 'd_vs_base', 'se', 'win_rate', 'p_paired']].add_prefix('cv_').join(lo_sum.add_prefix('loho_'))
summary.to_csv('../data/artifacts/ablation_author_external_summary.csv')
per_h.to_csv('../data/artifacts/ablation_author_external_loho_per_hospital.csv')
"""), code(r"""
# 特徵重要度（最後一次 cv 設定 +inc_rate+ita，seed 1 fold 0）
cols = BASE_COLS + FEATSETS['+inc_rate+ita']
tr_idx, va_idx = next(iter(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(df_train, y=df_train.target, groups=df_train[group_col])))
tr, va = df_train.iloc[tr_idx], df_train.iloc[va_idx]
x, y = Pipeline([('s1', RandomOverSampler(sampling_strategy=0.003, random_state=1)),
                 ('s2', RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=1))]).fit_resample(tr[cols], tr['target'])
clf = make_catboost(ablation_model_config, 1)
clf.fit(Pool(x, y.values, cat_features=cat_cols), eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
imp = pd.Series(clf.get_feature_importance(), index=cols).sort_values(ascending=False)
imp_rank = imp.rank(ascending=False)
print(f'共 {len(cols)} 個特徵'); display(pd.DataFrame({'importance': imp, 'rank': imp_rank}).loc[FEATSETS['+inc_rate+ita'] + ['age_approx']].round(3))
""")]

nb = {'cells': cells, 'metadata': fixes['metadata'], 'nbformat': fixes['nbformat'], 'nbformat_minor': fixes['nbformat_minor']}
json.dump(nb, open(NB / 'top-model.author-external.ipynb', 'w'), ensure_ascii=False, indent=1)
print('wrote', len(cells), 'cells')
