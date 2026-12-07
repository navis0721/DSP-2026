"""
真實 vs 重建 WB360 特徵下，每位病人風險前 15 名（PatTop15）的惡性病灶比對。

兩組 OOF 都來自 tools/build_phone_m3.py（同一套特徵欄位、模型、split、random 抽樣，只差 25 個 WB360 欄位的值）：
  real_subset  25 個無尺度 WB360 欄位用真實值                data/artifacts/phone_m3/oof_real_subset_random.parquet
  pred_wb360   同 25 欄改用 Stage-1 edgenext_spatial_v4 的 OOF  data/artifacts/phone_m3/oof_pred_wb360_random.parquet

    cd /mnt/nas/users/lyx/isic-2024
    /mnt/nas/users/lyx/miniconda3/envs/DL/bin/python tools/phone_top15_drop.py [--attr]

--attr：改讀保留醫院欄位的 OOF（data/artifacts/phone_m3_attr/，build_phone_m3.py --keep-attribution），輸出到 phone_top15_attr/。

分數：每個 seed 的三模型集成 = cb / lgb / xgb OOF 各自全資料 pct-rank 後平均（同一病人的病灶在每個模型都落在同一 fold，
病人內排序不受 fold 間尺度影響）。每個 seed 在病人內排序取前 15 名。惡性病灶在 9 個 seed 中進入前 15 的比例 f：
  stable_in  f_real ≥ 5/9 且 f_pred ≥ 5/9      dropped  f_real ≥ 5/9 且 f_pred ≤ 4/9
  gained     f_real ≤ 4/9 且 f_pred ≥ 5/9      stable_out 兩者都 ≤ 4/9
重建誤差：e = (pred − true) / SD(true，全部病灶)；另算病人內百分位的變化 Δpct = pct_pred − pct_true
（模型用 *_patient_norm 與 LOF，病灶在自己病人中的相對位置比絕對值重要）。

輸出（data/artifacts/phone_top15/）：
  lesion_top15.csv           全部惡性病灶：分類、f_real、f_pred、平均病人內名次、部位、大小、診斷、醫院、影像分數百分位、25 欄誤差
  dropped_malignant.csv      掉出名單（含每個病灶誤差最大的 3 個特征）
  feature_error_compare.csv  25 個特徵：dropped vs stable_in 的 |e|、Δpct 平均與 Mann–Whitney p；全體 R²
  patTop15_per_seed.csv      每個 seed 的 PatTop15（cb / ens × real / pred）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from build_wb360_feature_importance import PRED_TARGETS  # noqa: E402

ART = ROOT / 'data/artifacts'
OUT = ART / 'phone_top15'
WB_OOF = ROOT / 'data/external/wb360-reg-models-v4/oof_pred_wb360.parquet'
K = 15
SEEDS = range(1, 10)
MODELS = ('cb', 'lgb', 'xgb')


def scores(oof, model):
    if model == 'ens':
        return {s: np.mean([oof[f'{m}_s{s}'].rank(pct=True).to_numpy() for m in MODELS], axis=0) for s in SEEDS}
    return {s: oof[f'{model}_s{s}'].to_numpy() for s in SEEDS}


def patient_rank(pid, score):
    return pd.DataFrame({'pid': pid, 'p': score}).groupby('pid')['p'].rank(ascending=False, method='first').to_numpy()


def main():
    global OUT
    SRC = 'phone_m3'
    if '--attr' in sys.argv:                      # 保留醫院欄位的版本
        SRC, OUT = 'phone_m3_attr', ART / 'phone_top15_attr'
    print('SRC =', SRC, '| OUT =', OUT.relative_to(ROOT))
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.read_parquet(ART / f'{SRC}/oof_real_subset_random.parquet')
    P = pd.read_parquet(ART / f'{SRC}/oof_pred_wb360_random.parquet')
    meta = pd.read_csv(ROOT / 'data/original/train-metadata.csv', low_memory=False)
    assert (R.isic_id.astype(str).to_numpy() == P.isic_id.astype(str).to_numpy()).all()
    assert (R.isic_id.astype(str).to_numpy() == meta.isic_id.to_numpy()).all(), 'OOF 列順序與 train-metadata 不同'
    y, pid = meta.target.to_numpy(), meta.patient_id.to_numpy()

    # ---------------- PatTop15 per seed（整體病人內排序，與 fold 平均版本並列）
    rows, ranks = [], {}
    for model in ('cb', 'ens'):
        for name, oof in (('real', R), ('pred', P)):
            sc = scores(oof, model)
            rk = np.stack([patient_rank(pid, sc[s]) for s in SEEDS], axis=1)       # (n, 9)
            ranks[(model, name)] = rk
            for j, s in enumerate(SEEDS):
                rows.append(dict(model=model, features=name, seed=s, PatTop15=(y[rk[:, j] <= K] == 1).sum() / y.sum()))
    pt = pd.DataFrame(rows)
    pt.to_csv(OUT / 'patTop15_per_seed.csv', index=False)
    piv = pt.pivot_table(index='model', columns='features', values='PatTop15', aggfunc='mean')
    cvm = pd.read_csv(ART / f'{SRC}/cv_fold_metrics.csv')
    cvm = cvm[cvm.sampler == 'random'].groupby(['model', 'mode'])['PatTop15'].mean().unstack()
    print('PatTop15（整體病人內排序，9 seed 平均）\n', piv.round(4))
    print('PatTop15（逐 fold 平均，cv_fold_metrics.csv）\n', cvm.loc[['cb', 'ens'], ['real_subset', 'pred_wb360']].round(4))

    # ---------------- 惡性病灶分類（集成）
    pos = np.where(y == 1)[0]
    rr, rp = ranks[('ens', 'real')][pos], ranks[('ens', 'pred')][pos]
    f_real, f_pred = (rr <= K).mean(1), (rp <= K).mean(1)
    cat = np.select([(f_real >= 5 / 9) & (f_pred >= 5 / 9), (f_real >= 5 / 9) & (f_pred < 5 / 9),
                     (f_real < 5 / 9) & (f_pred >= 5 / 9)], ['stable_in', 'dropped', 'gained'], 'stable_out')
    L = meta.iloc[pos][['isic_id', 'patient_id', 'attribution', 'age_approx', 'sex', 'anatom_site_general',
                        'tbp_lv_location_simple', 'tbp_lv_location', 'clin_size_long_diam_mm', 'tbp_lv_areaMM2',
                        'iddx_3']].reset_index(drop=True)
    L['hospital'] = L.attribution.str.split(',').str[0].str.slice(0, 40)
    L['dx'] = L.iddx_3.fillna('').map(lambda s: 'MEL' if 'Melanoma' in s else 'BCC' if 'Basal' in s
                                      else 'SCC' if 'Squamous' in s else 'other')
    L['n_lesions_patient'] = pd.Series(pid).map(pd.Series(pid).value_counts()).to_numpy()[pos]
    L['category'], L['f_real'], L['f_pred'] = cat, f_real, f_pred
    L['rank_real'], L['rank_pred'] = rr.mean(1), rp.mean(1)
    L['f_real_cb'] = (ranks[('cb', 'real')][pos] <= K).mean(1)
    L['f_pred_cb'] = (ranks[('cb', 'pred')][pos] <= K).mean(1)
    # 影像分數在病人內的百分位（兩組相同，作為「影像本身是否已看出來」的參考）
    img = pd.concat([pd.read_parquet(ART / f'author/{n}.parquet').set_index('isic_id')['tmp_predictions_all__pr']
                     for n in ('oof_forecasts_eva', 'oof_forecasts_edgenext_base')], axis=1).mean(axis=1)
    img_pct = pd.DataFrame({'pid': pid, 'v': img.reindex(meta.isic_id).to_numpy()}).groupby('pid')['v'].rank(pct=True)
    L['img_pct_in_patient'] = img_pct.to_numpy()[pos]

    # ---------------- 重建誤差
    wb = pd.read_parquet(WB_OOF)
    wb.columns = ['isic_id'] + [c.replace('pred_', '', 1) for c in wb.columns[1:]]
    wb = wb.set_index('isic_id').reindex(meta.isic_id)
    assert wb[PRED_TARGETS].notna().all().all()
    true, pred = meta[PRED_TARGETS].to_numpy(float), wb[PRED_TARGETS].to_numpy(float)
    sd = true.std(0)
    E = (pred - true) / sd
    g = pd.Series(pid)
    pct_t = pd.DataFrame(true).groupby(g).rank(pct=True).to_numpy()
    pct_p = pd.DataFrame(pred).groupby(g).rank(pct=True).to_numpy()
    D = pct_p - pct_t
    r2_all = 1 - ((pred - true) ** 2).mean(0) / true.var(0)
    r2_pos = 1 - ((pred[pos] - true[pos]) ** 2).mean(0) / true[pos].var(0)
    for j, c in enumerate(PRED_TARGETS):
        L[f'e_{c}'], L[f'dpct_{c}'] = E[pos, j], D[pos, j]
    L.to_csv(OUT / 'lesion_top15.csv', index=False)

    drop, keep = L.category == 'dropped', L.category == 'stable_in'
    fr = []
    for j, c in enumerate(PRED_TARGETS):
        a, b = L.loc[drop, f'e_{c}'].abs(), L.loc[keep, f'e_{c}'].abs()
        da, db = L.loc[drop, f'dpct_{c}'], L.loc[keep, f'dpct_{c}']
        fr.append(dict(feature=c, R2_all=r2_all[j], R2_malignant=r2_pos[j],
                       absE_dropped=a.mean(), absE_stable_in=b.mean(), absE_ratio=a.mean() / b.mean(),
                       p_absE=mannwhitneyu(a, b).pvalue,
                       signedE_dropped=L.loc[drop, f'e_{c}'].mean(), signedE_stable_in=L.loc[keep, f'e_{c}'].mean(),
                       dpct_dropped=da.mean(), dpct_stable_in=db.mean(), p_dpct=mannwhitneyu(da, db).pvalue,
                       absdpct_dropped=da.abs().mean(), absdpct_stable_in=db.abs().mean()))
    F = pd.DataFrame(fr).sort_values('absE_ratio', ascending=False)
    F.to_csv(OUT / 'feature_error_compare.csv', index=False)

    ecols = [f'e_{c}' for c in PRED_TARGETS]
    top3 = L[ecols].abs().apply(lambda r: ', '.join(f'{c[7:] if c.startswith("e_tbp_lv_") else c[2:]} {L.at[r.name, c]:+.1f}'
                                                    for c in r.nlargest(3).index), axis=1)
    L['top3_error'] = top3
    keepcols = ['isic_id', 'patient_id', 'hospital', 'dx', 'iddx_3', 'anatom_site_general', 'tbp_lv_location',
                'clin_size_long_diam_mm', 'n_lesions_patient', 'f_real', 'f_pred', 'f_real_cb', 'f_pred_cb',
                'rank_real', 'rank_pred', 'img_pct_in_patient', 'top3_error']
    Dl = L.loc[drop, keepcols].sort_values(['f_pred', 'rank_pred'], ascending=[True, False])
    Dl.to_csv(OUT / 'dropped_malignant.csv', index=False)

    # ---------------- 印出摘要
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print('\n惡性病灶分類（集成，9 seed）：', L.category.value_counts().to_dict(), f'n = {len(L)}')
    net = L.f_real.sum() - L.f_pred.sum()          # 每個 seed 平均少抓的惡性數
    print(f'平均每個 seed 少抓 {net:.1f} 個惡性（{net / len(L):.1%}）')
    print('\n=== 掉出名單（dropped）===')
    print(Dl.round(2).to_string(index=False))

    def tab(col):
        t = pd.crosstab(L[col], L.category)[['stable_in', 'dropped', 'gained', 'stable_out']]
        t['drop_rate'] = t.dropped / (t.dropped + t.stable_in)
        return t
    for col in ('anatom_site_general', 'tbp_lv_location_simple', 'dx', 'hospital'):
        t = tab(col)
        print(f'\n--- {col}（drop_rate = dropped / (dropped + stable_in)）'); print(t.round(2).to_string())
    print('\n--- 連續變數（中位數）')
    num = ['clin_size_long_diam_mm', 'tbp_lv_areaMM2', 'age_approx', 'n_lesions_patient', 'img_pct_in_patient', 'rank_real']
    print(L.groupby('category')[num].median().round(2).to_string())
    for c in num:
        print(f'  {c:24s} dropped vs stable_in Mann–Whitney p = {mannwhitneyu(L.loc[drop, c], L.loc[keep, c]).pvalue:.3g}')
    small = L.clin_size_long_diam_mm < L.loc[keep | drop, 'clin_size_long_diam_mm'].median()
    t = pd.crosstab(small[keep | drop], drop[keep | drop])
    print(f'  小於中位數尺寸的 dropped 比例 {t.loc[True, True] / t.loc[True].sum():.2f} vs 大的 {t.loc[False, True] / t.loc[False].sum():.2f}'
          f'（Fisher p = {fisher_exact(t.to_numpy())[1]:.3g}）')
    print('\n=== 25 個特徵的重建誤差：dropped vs stable_in（依 |e| 比值排序）===')
    print(F.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
