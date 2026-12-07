"""
彙整 tools/build_phone_m3.py 的 data/artifacts/phone_m3/cv_fold_metrics.csv，逐 fold 配對比較 M3（S_img）vs random。

    cd /mnt/nas/users/lyx/isic-2024
    /mnt/nas/users/lyx/miniconda3/envs/DL/bin/python tools/phone_m3_compare.py [--attr]   # --attr：讀寫 data/artifacts/phone_m3_attr/
同一 MODE 下 random 與 S 的 CV split 相同（StratifiedGroupKFold 的 seed 相同、df_train 列順序相同），所以可逐 (seed, fold) 配對 t 檢定，
與 RESULTS.md §3.12/§3.13 相同。輸出 data/artifacts/phone_m3/summary.csv。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'data/artifacts/phone_m3'
METRICS = ['pAUC', 'AUROC', 'Spec@80', 'Spec@90', 'NNT@80', 'NNT@90', 'PatTop15']
MODES = {'original': '完整特徵（original）', 'real_subset': '真實 25 欄（real_subset）',
         'pred_wb360': '25 項重建特徵（pred_wb360）', 'no_wb360': '無 WB360（no_wb360）'}


def main():
    global DIR
    if '--attr' in sys.argv:                      # 保留醫院欄位的版本（build_phone_m3.py --keep-attribution）
        DIR = ROOT / 'data/artifacts/phone_m3_attr'
    print('DIR =', DIR.relative_to(ROOT))
    A = pd.read_csv(DIR / 'cv_fold_metrics.csv')
    out = []
    for mk, mdesc in MODES.items():
        if not {f'{mk}|random', f'{mk}|S'} <= set(A.setting):
            print('跳過（還沒跑）：', mk); continue
        F = {s: A[A.setting == f'{mk}|{s}'] for s in ('random', 'S')}
        for model in ('ens', 'cb', 'lgb', 'xgb'):
            R, S = (F[s][F[s].model == model].set_index(['seed', 'fold']).sort_index() for s in ('random', 'S'))
            assert len(R) == len(S) == 45 and (R.index == S.index).all()
            for metric in METRICS:
                d = S[metric] - R[metric]
                out.append(dict(mode=mk, model=model, metric=metric, random=R[metric].mean(), S=S[metric].mean(),
                                diff=d.mean(), p=ttest_rel(S[metric], R[metric]).pvalue,
                                win_S=(d < 0 if metric.startswith('NNT') else d > 0).mean()))
    T = pd.DataFrame(out)
    T.to_csv(DIR / 'summary.csv', index=False)

    pd.set_option('display.width', 200)
    for model in ('ens', 'cb'):
        print(f'\n=== {model}（seed 1–9 × 5 fold 平均；p = 配對 t 檢定，win_S = S 較好的 fold 比例）===')
        for mk, mdesc in MODES.items():
            if mk not in set(T['mode']):
                continue
            print(f'\n-- {mdesc}')
            print(T[(T['mode'] == mk) & (T.model == model)].drop(columns=['mode', 'model'])
                  .to_string(index=False, float_format=lambda v: f'{v:.4f}'))


if __name__ == '__main__':
    main()
