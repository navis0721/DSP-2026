"""Build notebooks/top-model.author-fixes.ipynb: three fixes for risk-based benign sampling (author OOF data).

Setup cells (data, features, sampler, CV runner) are copied from top-model.author-ablation.ipynb, so folds,
model and the results file (ablation_benign_sampling_author.csv) are shared with the author ablation.
"""
import json
import sys
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / 'notebooks'
SRC = NB_DIR / 'top-model.author-ablation.ipynb'
DST = NB_DIR / 'top-model.author-fixes.ipynb'
KEEP = list(range(0, 26)) + [27, 28]

src = json.load(open(SRC))


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': s.strip('\n').splitlines(keepends=True)}


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(keepends=True)}


cells = [md(r"""
# 修正 risk-based 良性抽樣：三種修法（author 資料）

`top-model.bds-failure-diagnostics.ipynb` 發現 `B_risk_only`（挑 risk 最高的良性）比 random 差約 0.009，原因約一半是
**排序分數本身是模型特徵**（H1），另一半是**低 risk 良性完全沒被涵蓋**（H1′），病人集中度（H2）再放大損失。這裡測三種修法：

| 修法 | 對應 | 設定 |
|---|---|---|
| 1. 用 tabular-only OOF 分數排序 | H1 | `B_tab`、`B_tab_cap` |
| 2. 依 risk 機率抽樣（保證每個良性都有機率被抽到），可選 1/p 加權 | H1′ | `S_img`（不加權）、`S_img_ipw` |
| 3. 病人上限 | H2 | `B_cap`、`S_img_ipw_cap` |
| 組合 | | `S_tab_ipw_cap` |

Reference（已在 csv 中）：`random` 0.1824、`B_risk_only` 0.1726。folds / 模型 / 預算全部與 author ablation 相同（seed 1–9 × 5 folds）。

前半段直接複製自 `top-model.author-ablation.ipynb`（到 `run_sampling_experiment` 為止）。
""")]
cells += [dict(src['cells'][i], outputs=[], execution_count=None) if src['cells'][i]['cell_type'] == 'code'
          else src['cells'][i] for i in KEEP]

cells += [md(r"""
---
## 1. Tabular-only OOF 風險分數

用**不含任何影像模型輸出**的特徵（去掉 `oof_*`、`old_set_*` 及其衍生的 `_m` / `_mean_tmp` / `__cluster`）訓練 CatBoost，
以 patient-grouped 5-fold 產生 OOF 預測當作 `risk_tab`。

- 為了不用驗證集做 early stopping，這裡固定 1000 iterations、不給 eval_set。
- 和影像 OOF 一樣是「全資料一次 OOF」：某列的分數來自沒看過它的模型，但那個模型可能看過 ablation 驗證 fold 的標籤；
  分數只用來**挑訓練用的良性**，不進模型，所以影響很小（影像 risk 也是同樣做法）。
- 注意：`risk_tab` 雖然不是單一輸入特徵，但仍是模型所見 tabular 特徵的函數，所以依它挑樣本**仍可能截斷 tabular 特徵空間**。
  這組實驗正好能區分「問題出在影像特徵本身」還是「出在依任何模型可見資訊挑樣本」。
"""), code(r"""
import pickle
from scipy.stats import spearmanr

FIX_DIR = Path('../data/artifacts/author_fixes')
FIX_DIR.mkdir(parents=True, exist_ok=True)
TAB_RISK_PATH = FIX_DIR / 'risk_tab_oof.parquet'

cols_all = [c for c in feature_cols if c not in columns_to_drop]
IMG_MODEL_COLS = [c for c in cols_all if 'oof_' in c or 'old_set' in c]
TAB_ONLY_COLS = [c for c in cols_all if c not in IMG_MODEL_COLS]
print(f'{len(cols_all)} features -> {len(TAB_ONLY_COLS)} tabular-only (dropped {len(IMG_MODEL_COLS)}: {IMG_MODEL_COLS})')

if TAB_RISK_PATH.exists():
    risk_tab = pd.read_parquet(TAB_RISK_PATH)     # 刪掉這個檔就會重算
else:
    t0 = time.time()
    oof = np.full(len(df_train), np.nan)
    tsp = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    cats = [c for c in cat_cols if c in TAB_ONLY_COLS]
    for fold_n, (tr_idx, va_idx) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
        x, y = Pipeline([
            ('sampler_1', RandomOverSampler(sampling_strategy=0.003, random_state=fold_n)),
            ('sampler_2', RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=fold_n)),
        ]).fit_resample(df_train.iloc[tr_idx][TAB_ONLY_COLS], df_train.iloc[tr_idx]['target'])
        mc = ModelConfigCB(**{**model_config_cb.dict(), 'iterations': 1000})
        clf = make_catboost(mc, fold_n)
        clf.fit(Pool(x, y.values, cat_features=cats), verbose=False)
        oof[va_idx] = clf.predict(df_train.iloc[va_idx][TAB_ONLY_COLS], prediction_type='RawFormulaVal')
        print(f'  tab-OOF fold {fold_n}: pAUC={custom_metric_raw(oof[va_idx], df_train.target.values[va_idx]):.4f}')
    risk_tab = pd.DataFrame({'isic_id': df_train['isic_id'].values, 'risk_tab': oof})
    risk_tab.to_parquet(TAB_RISK_PATH)
    print(f'tab-OOF done in {time.time() - t0:.0f}s -> {TAB_RISK_PATH}')

df_train = df_train.drop(columns=['risk_tab'], errors='ignore').merge(risk_tab, on='isic_id', how='left')
assert df_train['risk_tab'].notna().all()

_ben = df_train.target == 0
print(pd.Series({
    'pAUC risk (image)':  custom_metric_raw(df_train['risk'].values, df_train.target.values),
    'pAUC risk_tab':      custom_metric_raw(df_train['risk_tab'].values, df_train.target.values),
    'AUC risk (image)':   roc_auc_score(df_train.target, df_train['risk']),
    'AUC risk_tab':       roc_auc_score(df_train.target, df_train['risk_tab']),
    'spearman(risk, risk_tab) | benign': spearmanr(df_train.loc[_ben, 'risk'], df_train.loc[_ben, 'risk_tab']).statistic,
    'top-1% benign overlap (image vs tab)': (lambda a, b: len(a & b) / len(a))(
        set(df_train.loc[_ben].nlargest(int(_ben.sum() * .01), 'risk').isic_id),
        set(df_train.loc[_ben].nlargest(int(_ben.sum() * .01), 'risk_tab').isic_id)),
}).round(4).to_string())
"""), md(r"""
---
## 2. 機率抽樣 + 1/p 加權（soft sampling）

每個良性被抽中的機率：

$$p_i = n_\text{budget}\Big(\tfrac{1-\lambda}{N} + \lambda\,\tfrac{w_i}{\sum_j w_j}\Big),\quad w_i = \text{rank}_\%(\text{risk}_i)^{\alpha}$$

- λ（`mix`）< 1 保證每個良性至少有 (1−λ)× 隨機抽樣的機率 → **涵蓋整個良性分布**（針對 H1′），1/p 權重最多是平均的 1/(1−λ) 倍。
- α 控制往高 risk 傾斜的程度；rank 讓分數尺度無關（image / tab 分數可直接互換）。
- 以獨立 Bernoulli(p_i) 抽（Poisson sampling），抽到的數量期望值 = 預算。
- `ipw=True`：被抽到的良性給權重 ∝ 1/p_i（正規化成平均 1，類別比例不變），使加權後的良性分布 = 全部良性分布。
- `patient_cap`：先把每個病人的 Σp 壓到上限再重新分配預算（迭代），所以 1/p 權重仍然正確。
"""), code(r"""
@dataclass(frozen=True)
class SoftConfig:
    name: str
    strategy: str = 'soft'
    risk_col: str = 'risk'
    alpha: float = 3.0
    mix: float = 0.5
    ipw: bool = False
    patient_cap: Optional[float] = None
    pos_ratio: float = 0.003
    neg_ratio: float = sampling_ratio


def soft_probs(ben, cfg, n_budget):
    n = len(ben)
    w = ben[cfg.risk_col].rank(pct=True).to_numpy() ** cfg.alpha
    p = n_budget * ((1 - cfg.mix) / n + cfg.mix * w / w.sum())
    if cfg.patient_cap is not None:
        pats = pd.factorize(ben['patient_id'])[0]
        cap = max(1.0, cfg.patient_cap * n_budget / (pats.max() + 1))
        for _ in range(50):
            s = np.bincount(pats, weights=p)
            over = s[pats] > cap * (1 + 1e-6)
            if not over.any():
                break
            p = np.where(over, p * cap / s[pats], p)
            free = ~over
            p[free] *= (n_budget - p[over].sum()) / p[free].sum()
    return np.minimum(p, 1.0)


def resample_fold_soft(tr, cfg, seed):
    y = tr['target'].to_numpy()
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos_os, n_budget = imblearn_counts(len(pos), len(neg), cfg.pos_ratio, cfg.neg_ratio)
    rng = np.random.default_rng(seed)
    extra_pos = rng.choice(pos, n_pos_os - len(pos), replace=True)
    ben = tr.iloc[neg]
    p = soft_probs(ben, cfg, n_budget)
    take = rng.random(len(neg)) < p
    sel = neg[take]
    w_ben = (1.0 / p[take]) if cfg.ipw else np.ones(take.sum())
    w_ben = w_ben / w_ben.mean()
    idx = np.concatenate([pos, extra_pos, sel])
    weights = np.concatenate([np.ones(len(pos) + len(extra_pos)), w_ben])
    pat_cnt = ben['patient_id'].values[take]
    diag = {
        'n_benign_selected': int(take.sum()),
        'max_per_patient': int(pd.Series(pat_cnt).value_counts().max()),
        'n_patients_used': int(pd.Series(pat_cnt).nunique()),
        'risk_selected_mean': float(ben[cfg.risk_col].values[take].mean()),
        'risk_benign_mean': float(ben[cfg.risk_col].mean()),
        'p_min_ratio': float(p.min() * len(neg) / n_budget),       # p_min / uniform p
        'w_max': float(w_ben.max()),
        'ess_frac': float(w_ben.sum() ** 2 / (w_ben ** 2).sum() / len(w_ben)),   # Kish effective sample size / n
    }
    return idx, weights, diag


def run_soft_experiment(cfg, n_rounds=10, mc=None):
    # same caching / output format as run_sampling_experiment (cell above), plus sample weights
    mc = ablation_model_config if mc is None else mc
    cols = [c for c in feature_cols if c not in columns_to_drop]
    cfg_json = json.dumps({**asdict(cfg), 'features': cols, 'model': mc.dict()}, sort_keys=True)
    old = load_ablation_results()
    if len(old):
        same = (old['name'] == cfg.name) & (old['config'] == cfg_json)
        if (old['name'] == cfg.name).sum() != same.sum():
            old = old[old['name'] != cfg.name]
            same = pd.Series(False, index=old.index)
        done_seeds = set(old.loc[same, 'random_seed'])
    else:
        done_seeds = set()
    todo = [s for s in range(1, n_rounds) if s not in done_seeds]
    print(f"[{cfg.name}] seeds to run: {todo or 'none (cached)'}")
    rows = []
    for random_seed in todo:
        tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
        for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
            t0 = time.time()
            tr = df_train.iloc[train_index].reset_index(drop=True)
            va = df_train.iloc[val_index].reset_index(drop=True)
            idx, wts, diag = resample_fold_soft(tr, cfg, seed=random_seed * 100 + fold_n)
            x = tr[cols].iloc[idx].reset_index(drop=True)
            y = tr['target'].iloc[idx].reset_index(drop=True)
            clf = make_catboost(mc, random_seed)
            clf.fit(Pool(x, y.values, cat_features=cat_cols, weight=wts),
                    eval_set=Pool(va[cols], va['target'].values, cat_features=cat_cols), verbose=False)
            pauc = custom_metric_raw(clf.predict_proba(va[cols])[:, 1], va['target'].values)
            rows.append({'name': cfg.name, 'random_seed': random_seed, 'fold': fold_n, 'pauc': pauc,
                         'n_pos_train': int((y == 1).sum()), 'seconds': time.time() - t0, **diag, 'config': cfg_json})
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        rows = []
        old.to_csv(ABLATION_RESULTS_PATH, index=False)
        print(f'  seed {random_seed} done')
    res = load_ablation_results()
    res = res[(res['name'] == cfg.name) & res['random_seed'].between(1, n_rounds - 1)]
    print(f"[{cfg.name}] pAUC = {res.pauc.mean():.4f} ± {res.pauc.std():.4f}  (n={len(res)})")
    return res
"""), md(r"""
---
## 3. 實驗清單與執行

先在一個 fold 上檢查各設定實際抽到什麼（不訓練），再跑 CV。每個設定 45 folds ≈ 9–10 分鐘。
"""), code(r"""
FIX_RUN = [
    # 修法 1：換排序分數
    SamplingConfig('B_tab',     risk_frac=1.0, risk_col='risk_tab'),
    SamplingConfig('B_tab_cap', risk_frac=1.0, risk_col='risk_tab', patient_cap=2.0),
    # 修法 3（單獨）：病人上限
    SamplingConfig('B_cap',     risk_frac=1.0, patient_cap=2.0),
    # 修法 2：機率抽樣（不加權 / 加權）
    SoftConfig('S_img',         risk_col='risk', alpha=3.0, mix=0.5, ipw=False),
    SoftConfig('S_img_ipw',     risk_col='risk', alpha=3.0, mix=0.5, ipw=True),
    # 修法 2 + 3
    SoftConfig('S_img_ipw_cap', risk_col='risk', alpha=3.0, mix=0.5, ipw=True, patient_cap=2.0),
    # 三者組合
    SoftConfig('S_tab_ipw_cap', risk_col='risk_tab', alpha=3.0, mix=0.5, ipw=True, patient_cap=2.0),
]
REFS = ['random', 'B_risk_only', 'baseline_imblearn']

# --- sanity check on one fold (no training) ---
_tsp = StratifiedGroupKFold(5, shuffle=True, random_state=1)
_tr_idx, _ = next(_tsp.split(df_train, y=df_train.target, groups=df_train[group_col]))
_tr = df_train.iloc[_tr_idx].reset_index(drop=True)
_chk = {}
for _cfg in [SamplingConfig('random'), SamplingConfig('B_risk_only', risk_frac=1.0)] + FIX_RUN:
    if isinstance(_cfg, SoftConfig):
        _idx, _w, _d = resample_fold_soft(_tr, _cfg, seed=0)
    else:
        _idx, _d = resample_fold(_tr, _cfg, seed=0)
    _sel = _tr.iloc[_idx]; _sel = _sel[_sel.target == 0]
    _ben = _tr[_tr.target == 0]
    _d['frac_benign_below_min_selected_risk'] = float((_ben['risk'] < _sel['risk'].min()).mean())
    _d['risk_SMD'] = float((_sel['risk'].mean() - _ben['risk'].mean()) / _ben['risk'].std())
    _chk[_cfg.name] = _d
pd.DataFrame(_chk).T[['n_benign_selected', 'max_per_patient', 'n_patients_used', 'risk_SMD',
                      'frac_benign_below_min_selected_risk', 'p_min_ratio', 'w_max', 'ess_frac']].round(3)
"""), code(r"""
for _cfg in FIX_RUN:
    if isinstance(_cfg, SoftConfig):
        run_soft_experiment(_cfg, n_rounds=10)
    else:
        run_sampling_experiment(_cfg, n_rounds=10)
"""), md(r"""
---
## 4. 結果
"""), code(r"""
NAMES = REFS + [c.name for c in FIX_RUN]
for ref in ['random', 'B_risk_only']:
    print(f'\n=== paired vs {ref} ===')
    print(summarize_ablation(names=NAMES, reference=ref)[['pauc_mean', 'pauc_std', 'n_folds', 'diff_vs_ref', 'win_rate', 'p_paired']]
          .round(5).to_string())

# 損失收回比例：(cfg − B) / (random − B)
_res = load_ablation_results()
_piv = _res[_res.name.isin(NAMES)].pivot_table(index=['random_seed', 'fold'], columns='name', values='pauc')
_gap = _piv['random'] - _piv['B_risk_only']
print('\nshare of the B→random gap recovered:')
print(((_piv[[c.name for c in FIX_RUN]].sub(_piv['B_risk_only'], axis=0)).mean() / _gap.mean()).round(3).to_string())

fig, ax = plt.subplots(figsize=(10, 4.5))
_order = _piv[NAMES].mean().sort_values().index
_d = _piv[_order].sub(_piv['random'], axis=0)
ax.boxplot([_d[c] for c in _order], labels=_order, vert=False)
ax.axvline(0, color='r', lw=0.8); ax.set_xlabel('pAUC − random (paired, 45 folds)')
plt.tight_layout(); plt.savefig(FIX_DIR / 'fixes_vs_random.png', dpi=120); plt.show()
""")]

nb = {'cells': cells, 'metadata': src['metadata'], 'nbformat': src['nbformat'], 'nbformat_minor': src['nbformat_minor']}
if DST.exists() and '--force' not in sys.argv:
    sys.exit(f'{DST} exists; pass --force to overwrite')
json.dump(nb, open(DST, 'w'), ensure_ascii=False, indent=1)
print('wrote', DST, len(cells), 'cells')
