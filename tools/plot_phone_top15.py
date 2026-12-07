"""
tools/phone_top15_drop.py 結果的簡報用圖（給同學看；圖上文字為英文）。

    cd /mnt/nas/users/lyx/isic-2024
    /mnt/nas/users/lyx/miniconda3/envs/DL/bin/python tools/plot_phone_top15.py [--attr]

--attr：保留醫院欄位的版本（讀寫 data/artifacts/phone_top15_attr/）。

輸出 data/artifacts/phone_top15/：
  fig1_rank_shift.png      每個惡性病灶在病人內的名次：真實特徵 vs 重建特徵（9 seed 平均）
  fig2_drop_rate.png       哪些惡性病灶容易掉出前 15：部位、診斷、大小、病人病灶數
  fig3_feature_error.png   25 個重建特徵：惡性病灶的 R²，以及掉出 vs 留下病灶的平均絕對誤差
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[1]
TAG, NOTE = '', ''
D = ROOT / 'data/artifacts/phone_top15'
BLUE, ORANGE, GRAY, LGRAY = '#257de0', '#f47230', '#9c9c9c', '#d4d4d4'
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
SHAPE = ['tbp_lv_eccentricity', 'tbp_lv_area_perim_ratio', 'tbp_lv_norm_border', 'tbp_lv_symm_2axis']
SITE = {'anterior torso': 'Anterior torso', 'upper extremity': 'Upper extremity', 'head/neck': 'Head/neck',
        'posterior torso': 'Posterior torso', 'lower extremity': 'Lower extremity'}


def fmt_p(p):
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


def style(ax, grid_axis='both'):
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)


def fig1(L, pt):
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=200)
    lim = (0.8, max(L.rank_real.max(), L.rank_pred.max()) * 1.3)
    ax.axvspan(lim[0], 15.5, color='#f4f8fd', zorder=0)
    ax.plot(lim, lim, color=LGRAY, linewidth=1, zorder=1)
    ax.axvline(15.5, color=INK2, linewidth=1, zorder=1)
    ax.axhline(15.5, color=INK2, linewidth=1, zorder=1)
    style_map = [('stable_in', GRAY, 'In top 15 with both'), ('stable_out', LGRAY, 'Out of top 15 with both'),
                 ('gained', BLUE, 'Enters top 15 with reconstructed'), ('dropped', ORANGE, 'Drops out with reconstructed')]
    for cat, col, lab in style_map:
        d = L[L.category == cat]
        ax.scatter(d.rank_real, d.rank_pred, s=26 if cat in ('dropped', 'gained') else 14, color=col,
                   edgecolor='white', linewidth=0.8, zorder=3 if cat in ('dropped', 'gained') else 2,
                   label=f'{lab} ({len(d)})')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(lim); ax.set_ylim(lim)
    t = [1, 5, 15, 50, 200, 1000]
    ax.set_xticks(t); ax.set_xticklabels(t); ax.set_yticks(t); ax.set_yticklabels(t)
    ax.set_xlabel('Within-patient rank with true features (mean of 9 seeds; lower = higher risk)', fontsize=9, color=INK2)
    ax.set_ylabel('Within-patient rank with reconstructed features', fontsize=9, color=INK2)
    ax.set_title(f'How does the within-patient rank of {len(L)} malignant lesions change?\nTrue vs reconstructed WB360 features{TAG}',
                 fontsize=10.5, color=INK, loc='left')
    ax.text(1.0, 600, 'Upper left: top 15 with true,\ndropped with reconstructed', fontsize=8.5, color=ORANGE, va='center')
    ax.text(30, 1.2, 'Lower right: enters top 15 only with reconstructed', fontsize=8.5, color=BLUE, va='center')
    # 標兩個「名次掉最多」的例子（掉出名單中 rank_pred / rank_real 最大）
    ex = L[L.category == 'dropped'].assign(r=lambda d: d.rank_pred / d.rank_real).nlargest(2, 'r')
    ex = ex.sort_values('rank_pred', ascending=False)
    for (_, r), xy in zip(ex.iterrows(), ((22, 560), (22, 240))):   # 右上空白區，上面的標籤接名次較差的點，線不交叉
        dxn = 'SCC in situ' if 'situ' in str(r.iddx_3) and r.dx == 'SCC' else r.dx if r.dx != 'MEL' else 'Melanoma'
        txt = (f'{dxn}, {SITE.get(r.anatom_site_general, r.anatom_site_general).lower()}, {r.clin_size_long_diam_mm:.1f} mm\n'
               f'rank {r.rank_real:.0f} → {r.rank_pred:.0f}')
        ax.annotate(txt, (r.rank_real, r.rank_pred), xytext=xy, textcoords='data', fontsize=8, color=INK, va='center', ha='left',
                    arrowprops=dict(arrowstyle='-', color=INK2, linewidth=0.8, shrinkB=4))
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.06), fontsize=8, frameon=False, labelcolor=INK)
    style(ax)
    fig.text(0.01, 0.01, 'True vs reconstructed: same models (CatBoost + LightGBM + XGBoost ensemble) and splits; only the values '
             'of the 25 WB360 columns differ.\nDropped = in the top 15 in ≥ 5 of 9 seeds with true features and ≤ 4 with reconstructed. '
             f'PatTop15: true {pt["real"]:.1%} → reconstructed {pt["pred"]:.1%}.{NOTE}',
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(D / 'fig1_rank_shift.png')


def fig2(L):
    S = L[L.category.isin(['stable_in', 'dropped'])].copy()
    S['site'] = S.anatom_site_general.map(SITE)
    S['dx2'] = S.dx.map({'SCC': 'SCC', 'BCC': 'BCC', 'MEL': 'Melanoma'})
    S['size'] = pd.cut(S.clin_size_long_diam_mm, [0, 3, 6, 100], labels=['< 3 mm', '3–6 mm', '≥ 6 mm'], right=False)
    S['nles'] = pd.cut(S.n_lesions_patient, [0, 300, 1000, 1e6], labels=['< 300', '300–999', '≥ 1000'], right=False)
    panels = [('site', 'Body site', ['Anterior torso', 'Upper extremity', 'Head/neck', 'Posterior torso', 'Lower extremity']),
              ('dx2', 'Diagnosis', ['SCC', 'BCC', 'Melanoma']),
              ('size', 'Longest diameter', ['< 3 mm', '3–6 mm', '≥ 6 mm']),
              ('nles', 'Lesions per patient', ['< 300', '300–999', '≥ 1000'])]
    overall = (S.category == 'dropped').mean()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6), dpi=200)
    for ax, (col, title, order) in zip(axes.ravel(), panels):
        g = S.groupby(col, observed=True).category.agg(n='size', k=lambda c: (c == 'dropped').sum()).reindex(order)
        rate = g.k / g.n
        y = np.arange(len(order))[::-1]
        ax.barh(y, rate, height=0.6, color=[ORANGE if r > overall * 1.4 else LGRAY for r in rate], zorder=2)
        for yi, r, k, n in zip(y, rate, g.k, g.n):
            ax.text(r + 0.005, yi, f'{r:.0%} ({k}/{n})', va='center', fontsize=8, color=INK, zorder=4,
                    bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none'))
        ax.axvline(overall, color=INK2, linewidth=1, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8.5, color=INK)
        ax.set_xlim(0, 0.27)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, fontsize=9.5, color=INK, loc='left')
        style(ax, 'x')
    axes[0, 0].text(overall + 0.004, 4.55, f'Overall {overall:.0%}', fontsize=7.5, color=INK2)
    fig.suptitle(f'Which malignant lesions drop out of the top 15?{TAG}\nDrop rate = dropped ÷ (dropped + kept)',
                 fontsize=10.5, color=INK, x=0.01, ha='left')
    nk, nd = (S.category == 'stable_in').sum(), (S.category == 'dropped').sum()
    pz = mannwhitneyu(S.loc[S.category == 'dropped', 'clin_size_long_diam_mm'], S.loc[S.category == 'stable_in', 'clin_size_long_diam_mm']).pvalue
    pn = mannwhitneyu(S.loc[S.category == 'dropped', 'n_lesions_patient'], S.loc[S.category == 'stable_in', 'n_lesions_patient']).pvalue
    fig.text(0.01, 0.01, f'Only the {nk + nd} malignant lesions in the top 15 with true features ({nk} kept, {nd} dropped). '
             'Orange = drop rate well above overall.\n'
             f'Size and lesion count, dropped vs kept: Mann–Whitney p = {fmt_p(pz)} and {fmt_p(pn)}.', fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(D / 'fig2_drop_rate.png')


def fig3(F, L):
    F = F.sort_values('R2_malignant').reset_index(drop=True)
    lab = [f[7:] for f in F.feature]
    shape = F.feature.isin(SHAPE).to_numpy()
    y = np.arange(len(F))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 7.0), dpi=200, sharey=True, gridspec_kw={'width_ratios': [1, 1.2]})
    a1.barh(y, F.R2_malignant, height=0.62, color=np.where(shape, ORANGE, LGRAY), zorder=2)
    for yi, v in zip(y, F.R2_malignant):
        a1.text(v + 0.01, yi, f'{v:.2f}', va='center', fontsize=7.5, color=INK)
    a1.set_xlim(0, 1.08)
    a1.set_title('A. Reconstruction accuracy\n(R² on malignant lesions; lower = worse)', fontsize=9.5, color=INK, loc='left')
    a1.set_yticks(y); a1.set_yticklabels(lab, fontsize=8)
    for t, s in zip(a1.get_yticklabels(), shape):
        t.set_color(ORANGE if s else INK)
        t.set_fontweight('bold' if s else 'normal')
    style(a1, 'x')

    for yi, a, b, s in zip(y, F.absE_stable_in, F.absE_dropped, shape):
        a2.plot([a, b], [yi, yi], color=ORANGE if s else LGRAY, linewidth=2, zorder=2)
    a2.scatter(F.absE_stable_in, y, s=34, color=GRAY, edgecolor='white', linewidth=1, zorder=3,
               label=f'Malignant, kept in top 15 ({(L.category == "stable_in").sum()})')
    a2.scatter(F.absE_dropped, y, s=34, color=ORANGE, edgecolor='white', linewidth=1, zorder=3,
               label=f'Malignant, dropped out ({(L.category == "dropped").sum()})')
    for yi, b, p in zip(y, F.absE_dropped, F.p_absE):
        if p < 0.05:
            a2.text(1.13, yi, f'p {fmt_p(p)}' if p < 0.001 else f'p = {p:.3f}', va='center', ha='right', fontsize=7, color=INK2)
    a2.set_title('B. Mean reconstruction error |predicted − true|\n(SD units; p < 0.05 shown at right)', fontsize=9.5, color=INK, loc='left')
    a2.legend(loc='lower right', fontsize=8, frameon=False, labelcolor=INK)
    a2.set_xlim(0, 1.15)
    style(a2, 'x')
    Fs = F[F.feature.isin(SHAPE)]
    sig = F[F.p_absE < 0.05 / len(F)].feature.tolist()
    sig_txt = ('significant: ' + ', '.join(f[7:] for f in sig)) if sig else 'no feature is significant'
    e = F.set_index('feature').loc['tbp_lv_eccentricity']
    fig.suptitle(f'The 4 shape features are the hardest to reconstruct{TAG}\n'
                 f'Dropped lesions have {Fs.absE_ratio.min():.1f}–{Fs.absE_ratio.max():.1f}× the error of kept ones on them',
                 fontsize=10.5, color=INK, x=0.01, ha='left')
    fig.text(0.01, 0.01, f'Orange = shape features. Mean signed error for eccentricity: dropped {e.signedE_dropped:+.2f} vs kept '
             f'{e.signedE_stable_in:+.2f} SD (positive = overestimated).'
             f'\n{(L.category == "dropped").sum()} vs {(L.category == "stable_in").sum()} lesions, {len(F)} features; '
             f'after Bonferroni correction (p < {0.05 / len(F):.3f}), {sig_txt}.', fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(D / 'fig3_feature_error.png')


def main():
    global D, TAG, NOTE
    if '--attr' in sys.argv:                      # 保留醫院欄位的版本
        D = ROOT / 'data/artifacts/phone_top15_attr'
        TAG, NOTE = ' (hospital column kept)', '\nThe models also use the hospital column (attribution one-hot).'
    L = pd.read_csv(D / 'lesion_top15.csv')
    F = pd.read_csv(D / 'feature_error_compare.csv')
    pt = pd.read_csv(D / 'patTop15_per_seed.csv').query('model == "ens"').groupby('features').PatTop15.mean()
    fig1(L, pt); fig2(L); fig3(F, L)
    print('wrote', *(p.name for p in sorted(D.glob('fig*.png'))))


if __name__ == '__main__':
    main()
