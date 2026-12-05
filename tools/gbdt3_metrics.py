"""§3.9 的多指標 + Sens@Spec 90/95，CatBoost / LightGBM / XGBoost / 三模型集成，seed 1–9 × 5 fold。
OOF 來源：
  ablation_author_gbdt3_oof.parquet       主要 7 組（top-model.author-gbdt3.ipynb）
  ablation_author_gbdt3_more_oof.parquet  其餘 18 組 author 抽樣設定（top-model.author-gbdt3-more.ipynb）
  ablation_author_ext_soft_oof.parquet    S_img + 外部特徵（top-model.author-ext-soft.ipynb）：只算 pAUC

指標定義與 top-model.author-metrics.ipynb 相同（fold_metrics）：pAUC、AUROC、Sens@0.5、Spec / NNT @ 80%·90% sensitivity、
Patient top-15 sensitivity；另加 Sens@Spec90 / 95（特異度 ≥ X 的門檻中最高的敏感度）。逐 (seed, fold) 計算再平均，
與 baseline_imblearn / random / S_img 同 fold 成對 t-test。
集成 = 同一 fold 內三個模型的預測各轉 percentile rank 後平均（同 Kaggle），排序類指標都用它；rank 沒有 0.5 門檻的意義，
所以集成的 Sens@0.5 改用三個模型機率的平均（≥ 0.5）。
OOF 的 row = df_train 列位置 = train-metadata.csv 列順序（以 target 與 ablation_author_metrics_per_fold.csv 的 PatTop15 核對）。

    cd /mnt/nas/users/lyx/isic-2024 && python tools/gbdt3_metrics.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'data' / 'artifacts'
MODELS = ['cb', 'lgb', 'xgb', 'ens']
ORDER = ['baseline_imblearn', 'random', 'A_img_k10', 'B_risk_only', 'C_img_best', 'S_img', 'C_soft_best']
MORE_ORDER = ['C_img', 'B_cap', 'B_tab', 'B_tab_cap', 'S_img_ipw', 'S_img_ipw_cap', 'S_tab_ipw_cap',
              'C_tab_best', 'C_tab_b1', 'C_soft_b1', 'C_soft_tab_best', 'random_b2', 'random_b4', 'C_img_best_b1',
              'P_dir_a2', 'P_dir_a05', 'F_dir_a2', 'F_dir_a05']
EXT_ORDER = ['S_img+inc_rate', 'S_img+ita', 'S_img+inc_rate+ita']   # top-model.author-ext-soft.ipynb：只算 pAUC
REFS = ('baseline_imblearn', 'random', 'S_img')
METRICS = ['pAUC', 'AUROC', 'Sens@0.5', 'Spec@80', 'Spec@90', 'NNT@80', 'NNT@90', 'PatTop15', 'Sens@Spec90', 'Sens@Spec95']


def custom_metric_raw(y_hat, y_true, min_tpr=0.80):          # 競賽 pAUC（同 notebook）
    m = 1 - min_tpr
    s = roc_auc_score(np.abs(y_true - 1), 1.0 - y_hat, max_fpr=m)
    return 0.5 * m ** 2 + (m - 0.5 * m ** 2) / 0.5 * (s - 0.5)


def at_sensitivity(y, p, s):                                   # 同 top-model.author-metrics.ipynb
    fpr, tpr, _ = roc_curve(y, p)
    i = np.searchsorted(tpr, s, side='left')
    P, N = y.sum(), len(y) - y.sum()
    tp, fp = tpr[i] * P, fpr[i] * N
    return 1 - fpr[i], (tp + fp) / tp


def patient_topk_sens(y, p, pid, k=15):
    d = pd.DataFrame({'y': y, 'p': p, 'pid': pid})
    d['r'] = d.groupby('pid')['p'].rank(ascending=False, method='first')
    return d.loc[d.r <= k, 'y'].sum() / d['y'].sum()


def sens_at_spec(y, p, spec):
    fpr, tpr, _ = roc_curve(y, p)
    return tpr[fpr <= 1 - spec + 1e-12].max()


def fold_metrics(y, p, pid, p_prob, pauc_only=False):
    """p = 排序用的分數（集成時是 rank 平均）；p_prob = 算 Sens@0.5 用的機率（集成時是三模型機率平均）。"""
    if pauc_only:
        return {'pAUC': custom_metric_raw(p, y)}
    m = {'pAUC': custom_metric_raw(p, y), 'AUROC': roc_auc_score(y, p), 'Sens@0.5': (p_prob[y == 1] >= 0.5).mean()}
    for s in (0.8, 0.9):
        m[f'Spec@{int(s * 100)}'], m[f'NNT@{int(s * 100)}'] = at_sensitivity(y, p, s)
    m['PatTop15'] = patient_topk_sens(y, p, pid)
    for s in (0.90, 0.95):
        m[f'Sens@Spec{int(s * 100)}'] = sens_at_spec(y, p, s)
    return m


def main():
    P = pd.read_parquet(ART / 'ablation_author_gbdt3_oof.parquet')
    for f, keep in (('ablation_author_gbdt3_more_oof.parquet', MORE_ORDER), ('ablation_author_ext_soft_oof.parquet', EXT_ORDER)):
        if (ART / f).exists():
            E = pd.read_parquet(ART / f)
            P = pd.concat([P, E[E['name'].isin(keep)]], ignore_index=True)
    have = set(P['name'])
    order = ORDER + [n for n in MORE_ORDER + EXT_ORDER if n in have]
    meta = pd.read_csv(ROOT / 'data' / 'original' / 'train-metadata.csv', usecols=['patient_id', 'target'], low_memory=False)
    assert (meta['target'].to_numpy()[P['row'].to_numpy()] == P['target'].to_numpy()).all(), 'row 與 train-metadata 順序不同'
    P['pid'] = meta['patient_id'].to_numpy()[P['row'].to_numpy()]
    P['pred_ens'] = P.groupby(['name', 'seed', 'fold'])[['pred_cb', 'pred_lgb', 'pred_xgb']].rank(pct=True).mean(axis=1)
    P['prob_ens'] = P[['pred_cb', 'pred_lgb', 'pred_xgb']].mean(axis=1)

    rows = []
    for (name, seed, fold), d in P.groupby(['name', 'seed', 'fold']):
        y, pid = d['target'].to_numpy(), d['pid'].to_numpy()
        for m in MODELS:
            prob = d['prob_ens' if m == 'ens' else f'pred_{m}'].to_numpy()
            rows.append({'name': name, 'seed': seed, 'fold': fold, 'model': m,
                         **fold_metrics(y, d[f'pred_{m}'].to_numpy(), pid, prob, pauc_only=name in EXT_ORDER)})
    F = pd.DataFrame(rows)
    F.to_csv(ART / 'ablation_author_gbdt3_metrics_per_fold.csv', index=False)

    # 核對：baseline / B（CatBoost 可重現）seed 1–5 與 top-model.author-metrics.ipynb 的逐 fold 結果
    ref = pd.read_csv(ART / 'ablation_author_metrics_per_fold.csv')
    chk = (F[(F.model == 'cb') & F.name.isin(['baseline_imblearn', 'B_risk_only']) & (F.seed <= 5)]
           .merge(ref, on=['name', 'seed', 'fold'], suffixes=('', '_ref')))
    print('核對 vs ablation_author_metrics_per_fold.csv（CatBoost，seed 1–5）：n =', len(chk))
    print('  max |diff|: ' + '  '.join(f'{m} {(chk[m] - chk[m + "_ref"]).abs().max():.1e}' for m in METRICS[:8]))

    out = []
    for m in MODELS:
        G = F[F.model == m]
        for metric in METRICS:
            piv = G.pivot_table(index=['seed', 'fold'], columns='name', values=metric, dropna=False).reindex(columns=order)
            for name in order:
                if name in EXT_ORDER and metric != 'pAUC':      # 外部特徵實驗只存 pAUC
                    continue
                r = {'model': m, 'metric': metric, 'name': name, 'mean': piv[name].mean()}
                for refn in REFS:
                    if name != refn and piv[name].notna().all():
                        d = piv[name] - piv[refn]
                        r[f'diff_vs_{refn}'] = d.mean()
                        r[f'p_vs_{refn}'] = ttest_rel(piv[name], piv[refn]).pvalue
                        r[f'win_vs_{refn}'] = (d < 0 if metric.startswith('NNT') else d > 0).mean()
                out.append(r)
    S = pd.DataFrame(out)
    S.to_csv(ART / 'ablation_author_gbdt3_metrics_summary.csv', index=False)

    pd.set_option('display.width', 250)
    for m in MODELS:
        T = S[S.model == m]
        mean = T.pivot(index='name', columns='metric', values='mean').reindex(index=order, columns=METRICS)
        star = T.pivot(index='name', columns='metric', values='p_vs_baseline_imblearn').reindex(index=order, columns=METRICS) < 0.05
        fmt = mean.apply(lambda c: c.map(lambda v: '—' if pd.isna(v) else (f'{v:.1f}' if c.name.startswith('NNT') else f'{v:.4f}')))
        print(f'\n=== {m}（seed 1–9 × 5 fold 平均；* = vs baseline_imblearn p < 0.05）===')
        print((fmt + np.where(star, '*', '')).to_string())


if __name__ == '__main__':
    main()
