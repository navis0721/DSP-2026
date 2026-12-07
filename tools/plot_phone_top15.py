"""
tools/phone_top15_drop.py 結果的簡報用圖（給同學看）。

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

plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[1]
TAG, NOTE = '', ''
D = ROOT / 'data/artifacts/phone_top15'
BLUE, ORANGE, GRAY, LGRAY = '#257de0', '#f47230', '#9c9c9c', '#d4d4d4'
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
SHAPE = ['tbp_lv_eccentricity', 'tbp_lv_area_perim_ratio', 'tbp_lv_norm_border', 'tbp_lv_symm_2axis']
ZH = {'tbp_lv_eccentricity': '偏心率', 'tbp_lv_area_perim_ratio': '面積周長比', 'tbp_lv_norm_border': '邊界不規則',
      'tbp_lv_symm_2axis': '雙軸對稱性', 'tbp_lv_norm_color': '顏色變異', 'tbp_lv_radial_color_std_max': '徑向顏色標準差',
      'tbp_lv_color_std_mean': '顏色不均', 'tbp_lv_nevi_confidence': '痣信心分數', 'tbp_lv_stdLExt': '周圍亮度標準差'}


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
    style_map = [('stable_in', GRAY, '兩者都在前 15'), ('stable_out', LGRAY, '兩者都不在前 15'),
                 ('gained', BLUE, '重建後才進前 15'), ('dropped', ORANGE, '重建後掉出前 15')]
    for cat, col, lab in style_map:
        d = L[L.category == cat]
        ax.scatter(d.rank_real, d.rank_pred, s=26 if cat in ('dropped', 'gained') else 14, color=col,
                   edgecolor='white', linewidth=0.8, zorder=3 if cat in ('dropped', 'gained') else 2,
                   label=f'{lab}（{len(d)}）')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(lim); ax.set_ylim(lim)
    t = [1, 5, 15, 50, 200, 1000]
    ax.set_xticks(t); ax.set_xticklabels(t); ax.set_yticks(t); ax.set_yticklabels(t)
    ax.set_xlabel('真實特徵下的病人內名次（9 seed 平均，越小越前面）', fontsize=9, color=INK2)
    ax.set_ylabel('重建特徵下的病人內名次', fontsize=9, color=INK2)
    ax.set_title(f'{len(L)} 個惡性病灶：換成重建特徵後，名次怎麼變？{TAG}', fontsize=11, color=INK, loc='left')
    ax.text(1.0, 600, '左上：原本在前 15，重建後掉出', fontsize=8.5, color=ORANGE, va='center')
    ax.text(30, 1.2, '右下：重建後才擠進前 15', fontsize=8.5, color=BLUE, va='center')
    # 標兩個「名次掉最多」的例子（掉出名單中 rank_pred / rank_real 最大）
    ex = L[L.category == 'dropped'].assign(r=lambda d: d.rank_pred / d.rank_real).nlargest(2, 'r')
    ex = ex.sort_values('rank_pred', ascending=False)
    site_zh = {'anterior torso': '前胸腹', 'upper extremity': '上肢', 'head/neck': '頭頸', 'posterior torso': '背部',
               'lower extremity': '下肢'}
    for (_, r), xy in zip(ex.iterrows(), ((22, 560), (22, 240))):   # 右上空白區，上面的標籤接名次較差的點，線不交叉
        dxn = 'SCC in situ' if 'situ' in str(r.iddx_3) and r.dx == 'SCC' else r.dx if r.dx != 'MEL' else '黑色素瘤'
        txt = (f'{dxn}，{site_zh.get(r.anatom_site_general, r.anatom_site_general)}，{r.clin_size_long_diam_mm:.1f} mm\n'
               f'第 {r.rank_real:.0f} 名 → 第 {r.rank_pred:.0f} 名')
        ax.annotate(txt, (r.rank_real, r.rank_pred), xytext=xy, textcoords='data', fontsize=8, color=INK, va='center', ha='left',
                    arrowprops=dict(arrowstyle='-', color=INK2, linewidth=0.8, shrinkB=4))
    ax.legend(loc='lower right', fontsize=8, frameon=False, labelcolor=INK)
    style(ax)
    fig.text(0.01, 0.01, '真實 / 重建特徵：同一套模型（CatBoost + LightGBM + XGBoost 集成）、同一個 split，只差 25 個 WB360 欄位的值。'
             f'\n掉出 = 9 個 seed 中真實特徵 ≥ 5 次在前 15、重建特徵 ≤ 4 次。PatTop15：真實 {pt["real"]:.1%} → 重建 {pt["pred"]:.1%}。{NOTE}',
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(D / 'fig1_rank_shift.png')


def fig2(L):
    S = L[L.category.isin(['stable_in', 'dropped'])].copy()
    site_zh = {'anterior torso': '前胸腹', 'upper extremity': '上肢', 'head/neck': '頭頸', 'posterior torso': '背部',
               'lower extremity': '下肢'}
    S['site'] = S.anatom_site_general.map(site_zh)
    S['dx2'] = S.dx.map({'SCC': 'SCC 鱗狀細胞癌', 'BCC': 'BCC 基底細胞癌', 'MEL': '黑色素瘤'})
    S['size'] = pd.cut(S.clin_size_long_diam_mm, [0, 3, 6, 100], labels=['< 3 mm', '3–6 mm', '≥ 6 mm'], right=False)
    S['nles'] = pd.cut(S.n_lesions_patient, [0, 300, 1000, 1e6], labels=['< 300 個', '300–999 個', '≥ 1000 個'], right=False)
    panels = [('site', '身體部位', ['前胸腹', '上肢', '頭頸', '背部', '下肢']),
              ('dx2', '診斷', ['SCC 鱗狀細胞癌', 'BCC 基底細胞癌', '黑色素瘤']),
              ('size', '病灶最長徑', ['< 3 mm', '3–6 mm', '≥ 6 mm']),
              ('nles', '該病人的病灶總數', ['< 300 個', '300–999 個', '≥ 1000 個'])]
    overall = (S.category == 'dropped').mean()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6), dpi=200)
    for ax, (col, title, order) in zip(axes.ravel(), panels):
        g = S.groupby(col, observed=True).category.agg(n='size', k=lambda c: (c == 'dropped').sum()).reindex(order)
        rate = g.k / g.n
        y = np.arange(len(order))[::-1]
        ax.barh(y, rate, height=0.6, color=[ORANGE if r > overall * 1.4 else LGRAY for r in rate], zorder=2)
        for yi, r, k, n in zip(y, rate, g.k, g.n):
            ax.text(r + 0.005, yi, f'{r:.0%}（{k}/{n}）', va='center', fontsize=8, color=INK, zorder=4,
                    bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none'))
        ax.axvline(overall, color=INK2, linewidth=1, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8.5, color=INK)
        ax.set_xlim(0, 0.27)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, fontsize=9.5, color=INK, loc='left')
        style(ax, 'x')
    axes[0, 0].text(overall + 0.004, 4.55, f'整體 {overall:.0%}', fontsize=7.5, color=INK2)
    fig.suptitle(f'哪些惡性病灶比較容易掉出前 15？（掉出率 = 掉出 ÷（掉出 + 留下））{TAG}', fontsize=11, color=INK, x=0.01, ha='left')
    nk, nd = (S.category == 'stable_in').sum(), (S.category == 'dropped').sum()
    pz = mannwhitneyu(S.loc[S.category == 'dropped', 'clin_size_long_diam_mm'], S.loc[S.category == 'stable_in', 'clin_size_long_diam_mm']).pvalue
    pn = mannwhitneyu(S.loc[S.category == 'dropped', 'n_lesions_patient'], S.loc[S.category == 'stable_in', 'n_lesions_patient']).pvalue
    fig.text(0.01, 0.01, f'只看真實特徵下原本在前 15 的 {nk + nd} 個惡性病灶（留下 {nk}、掉出 {nd}）。橘色 = 掉出率明顯高於整體。'
             f'大小與病灶數（掉出 vs 留下）：Mann–Whitney p = {fmt_p(pz)}、{fmt_p(pn)}。', fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(D / 'fig2_drop_rate.png')


def fig3(F, L):
    F = F.sort_values('R2_malignant').reset_index(drop=True)
    lab = [f"{ZH[f]}（{f[7:]}）" if f in ZH else f[7:] for f in F.feature]
    shape = F.feature.isin(SHAPE).to_numpy()
    y = np.arange(len(F))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 7.0), dpi=200, sharey=True, gridspec_kw={'width_ratios': [1, 1.2]})
    a1.barh(y, F.R2_malignant, height=0.62, color=np.where(shape, ORANGE, LGRAY), zorder=2)
    for yi, v in zip(y, F.R2_malignant):
        a1.text(v + 0.01, yi, f'{v:.2f}', va='center', fontsize=7.5, color=INK)
    a1.set_xlim(0, 1.08)
    a1.set_title('A. 重建準確度（惡性病灶的 R²，越低越差）', fontsize=9.5, color=INK, loc='left')
    a1.set_yticks(y); a1.set_yticklabels(lab, fontsize=8)
    for t, s in zip(a1.get_yticklabels(), shape):
        t.set_color(ORANGE if s else INK)
        t.set_fontweight('bold' if s else 'normal')
    style(a1, 'x')

    for yi, a, b, s in zip(y, F.absE_stable_in, F.absE_dropped, shape):
        a2.plot([a, b], [yi, yi], color=ORANGE if s else LGRAY, linewidth=2, zorder=2)
    a2.scatter(F.absE_stable_in, y, s=34, color=GRAY, edgecolor='white', linewidth=1, zorder=3, label=f'留在前 15 的惡性（{(L.category == "stable_in").sum()}）')
    a2.scatter(F.absE_dropped, y, s=34, color=ORANGE, edgecolor='white', linewidth=1, zorder=3,
               label=f'掉出前 15 的惡性（{(L.category == "dropped").sum()}）')
    for yi, b, p in zip(y, F.absE_dropped, F.p_absE):
        if p < 0.05:
            a2.text(1.13, yi, f'p {fmt_p(p)}' if p < 0.001 else f'p = {p:.3f}', va='center', ha='right', fontsize=7, color=INK2)
    a2.set_title('B. 平均重建誤差 |預測 − 真實|（標準差單位；p < 0.05 標在右側）', fontsize=9.5, color=INK, loc='left')
    a2.legend(loc='lower right', fontsize=8, frameon=False, labelcolor=INK)
    a2.set_xlim(0, 1.15)
    style(a2, 'x')
    Fs = F[F.feature.isin(SHAPE)]
    sig = F[F.p_absE < 0.05 / len(F)].feature.tolist()
    sig_txt = ('、'.join(ZH.get(f, f[7:]) for f in sig) + '達顯著') if sig else '沒有特徵達顯著'
    e = F.set_index('feature').loc['tbp_lv_eccentricity']
    fig.suptitle(f'4 個形狀特徵最難重建；掉出前 15 的惡性在這些特徵上的誤差是留下者的 {Fs.absE_ratio.min():.1f}–{Fs.absE_ratio.max():.1f} 倍{TAG}',
                 fontsize=11, color=INK, x=0.01, ha='left')
    fig.text(0.01, 0.01, f'橘色 = 形狀特徵。偏心率的平均帶號誤差：掉出 {e.signedE_dropped:+.2f} vs 留下 {e.signedE_stable_in:+.2f} SD（正 = 高估）。'
             f'\n{(L.category == "dropped").sum()} vs {(L.category == "stable_in").sum()} 個病灶、{len(F)} 個特徵，'
             f'多重比較校正（Bonferroni {0.05 / len(F):.3f}）後{sig_txt}。', fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(D / 'fig3_feature_error.png')


def main():
    global D
    if '--attr' in sys.argv:                      # 保留醫院欄位的版本
        D = ROOT / 'data/artifacts/phone_top15_attr'
    global TAG, NOTE
    if '--attr' in sys.argv:
        TAG, NOTE = '（保留醫院欄位）', '\n模型保留醫院欄位（attribution one-hot）。'
    L = pd.read_csv(D / 'lesion_top15.csv')
    F = pd.read_csv(D / 'feature_error_compare.csv')
    pt = pd.read_csv(D / 'patTop15_per_seed.csv').query('model == "ens"').groupby('features').PatTop15.mean()
    fig1(L, pt); fig2(L); fig3(F, L)
    print('wrote', *(p.name for p in sorted(D.glob('fig*.png'))))


if __name__ == '__main__':
    main()
