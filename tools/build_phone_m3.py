"""
手機篩檢情境下 M3（S_img 機率抽樣）vs random 的本地 CV：WB360 MODE（pred_wb360 / no_wb360）× 抽樣（random / S）。

重現 notebooks/kaggle/wb360-reproduce-frozen.ipynb（DROP_ATTRIBUTION=True、USE_MILK=False）的 tabular 訓練：
特徵工程、columns_to_drop、CatBoost / LightGBM / XGBoost 的 seed 1–9 × 5 fold、影像分數加噪，沿用
tools/build_wb360_feature_importance.py（不做 test 推論、不收 feature importance）。
  random = 原本的 RandomOverSampler(0.003) + RandomUnderSampler(0.01)
  S      = Kaggle wb360-bds-S 的 SoftConfig('S_img', alpha=3.0, mix=0.5)：p ∝ (1−λ)/N + λ·rank(risk)^α，
           risk = predictions_eva 與 predictions_edg 平均（影像 OOF，與 WB360 特徵無關），seed = 迴圈 seed × 100 + fold
同一 MODE 下 random 與 S 的 split 相同，可逐 (seed, fold) 配對。

    cd /mnt/nas/users/lyx/isic-2024
    /mnt/nas/users/lyx/miniconda3/envs/DL/bin/python tools/build_phone_m3.py [--keep-attribution] --modes no_wb360 \
        [--modes pred_wb360 --wb-oof data/external/wb360-reg-models-v4/oof_pred_wb360.parquet]

輸出（data/artifacts/phone_m3/）：
  oof_<mode>_<sampler>.parquet   isic_id, patient_id, target, {cb,lgb,xgb}_s{1..9}
  cv_fold_metrics.csv            setting, mode, sampler, model(cb/lgb/xgb/ens), seed, fold, pAUC, AUROC, ..., NNT@90
指標定義同 tools/gbdt3_metrics.py；ens = CatBoost 的 fold 上三模型 OOF（同 seed 序號）的 fold 內 rank 平均（與 Kaggle 版 [CV-METRICS] 相同）。
"""
import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_wb360_feature_importance as fi  # noqa: E402
from gbdt3_metrics import fold_metrics  # noqa: E402

ROOT = fi.ROOT
OUT = ROOT / 'data/artifacts/phone_m3'
MODELS = ('cb', 'lgb', 'xgb')
SEED_RULE = {'cb': lambda s: s, 'lgb': lambda s: s * 10 + 17, 'xgb': lambda s: s * 10 + 88}



def set_drop_attribution(drop):
    """DROP_ATTRIBUTION = True（frozen 基底預設）：任何 MODE 都再拿掉 attribution（醫院）。False = 保留醫院 one-hot。"""
    base_forbidden = [c for c in fi.DEP_FORBIDDEN if c != 'attribution']
    base_any = [c for c in fi.DEP_ANY if c != 'attribution']
    fi.DEP_FORBIDDEN = base_forbidden + (['attribution'] if drop else [])
    fi.DEP_ANY = base_any + (['attribution'] if drop else [])


# ------------------------------------------------------------------ Kaggle wb360-bds-S 的 [BDS] cell（S 用到的部分）
@dataclass(frozen=True)
class SoftConfig:
    name: str
    alpha: float = 3.0
    mix: float = 0.5
    pos_ratio: float = 0.003
    neg_ratio: float = fi.sampling_ratio


S_IMG = SoftConfig('S_img', alpha=3.0, mix=0.5)


def imblearn_counts(n_pos, n_neg, pos_ratio, neg_ratio):
    n_pos_os = max(n_pos, int(n_neg * pos_ratio))
    n_budget = min(n_neg, int(n_pos_os / neg_ratio))
    return n_pos_os, n_budget


def resample_fold_soft(risk, y, cfg, seed):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos_os, n_budget = imblearn_counts(len(pos), len(neg), cfg.pos_ratio, cfg.neg_ratio)
    rng = np.random.default_rng(seed)
    extra_pos = rng.choice(pos, n_pos_os - len(pos), replace=True)
    w = pd.Series(risk[neg]).rank(pct=True).to_numpy() ** cfg.alpha
    p = np.minimum(n_budget * ((1 - cfg.mix) / len(neg) + cfg.mix * w / w.sum()), 1.0)
    take = rng.random(len(neg)) < p
    return np.concatenate([pos, extra_pos, neg[take]])


def imblearn(rs):
    return [('sampler_1', RandomOverSampler(sampling_strategy=0.003, random_state=rs)),
            ('sampler_2', RandomUnderSampler(sampling_strategy=fi.sampling_ratio, random_state=rs))]


def run(mode, sampler, df_train, feats, cat_cols, n_seeds):
    y_all = df_train['target'].to_numpy()
    risk_all = df_train[['predictions_eva', 'predictions_edg']].mean(axis=1).to_numpy()
    oof, splits = {}, {}
    t0 = time.time()
    for model in MODELS:
        rng = np.random.RandomState({'cb': 0, 'lgb': 1, 'xgb': 2}[model])   # 加噪用（notebook 沒固定 seed）
        for s in tqdm(range(1, n_seeds + 1), desc=f'{mode}/{sampler}/{model}'):
            rs = SEED_RULE[model](s)
            o = np.full(len(df_train), np.nan)
            tsp = StratifiedGroupKFold(5, shuffle=True, random_state=rs)
            for fold_n, (tr, va) in enumerate(tsp.split(df_train, y=y_all, groups=df_train[fi.group_col])):
                x = df_train.iloc[tr][feats].reset_index(drop=True)
                xv = df_train.iloc[va][feats].reset_index(drop=True)
                y = pd.Series(y_all[tr])
                if model == 'cb':
                    splits[(s, fold_n)] = va
                    # run_model_cb：先取樣、再加噪
                    if sampler == 'S':
                        idx = resample_fold_soft(risk_all[tr], y_all[tr], S_IMG, seed=rs * 100 + fold_n)
                        x, y = x.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
                    else:
                        x, y = Pipeline(imblearn(rs)).fit_resample(x, y)
                    for col in fi.NOISE_COLS:
                        x[col] = x[col] + rng.normal(0, 0.1, size=x.shape[0])
                    clf = cb.CatBoostClassifier(loss_function='Logloss', eval_metric='AUC', task_type='GPU', od_wait=100,
                                                random_state=rs, devices='0', **fi.CB_CFG)
                    clf.fit(cb.Pool(x, y.values, cat_features=cat_cols),
                            eval_set=cb.Pool(xv, y_all[va], cat_features=cat_cols), verbose=False)
                    p = clf.predict_proba(xv)[:, 1]
                else:
                    # run_model_old_lgb / xgb：先加噪、再取樣
                    for col in fi.NOISE_COLS:
                        x[col] = x[col] + rng.normal(0, 0.1, size=x.shape[0])
                    est = lgb.LGBMClassifier(**fi.LGB_PARAMS) if model == 'lgb' else xgb.XGBClassifier(**fi.XGB_PARAMS)
                    if sampler == 'S':
                        idx = resample_fold_soft(risk_all[tr], y_all[tr], S_IMG, seed=rs * 100 + fold_n)
                        est.fit(x.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True))
                        p = est.predict_proba(xv)[:, 1]
                    else:
                        pipe = Pipeline(imblearn(rs) + [('classifier', est)])
                        pipe.fit(x, y)
                        p = pipe.predict_proba(xv)[:, 1]
                o[va] = p
            assert not np.isnan(o).any()
            oof[f'{model}_s{s}'] = o.astype(np.float32)
        m = np.mean([fi.pauc(oof[f'{model}_s{s}'][va], y_all[va]) for (s, f), va in splits.items()])
        print(f'[{mode}/{sampler}] {model}: per-fold pAUC {m:.4f}  ({time.time() - t0:.0f}s)', flush=True)
    return oof, splits


def metrics(mode, sampler, df_train, oof, splits):
    y_all, pid = df_train['target'].to_numpy(), df_train['patient_id'].to_numpy()
    rows = []
    for (s, f), va in sorted(splits.items()):
        yv, pv = y_all[va], pid[va]
        probs = {m: oof[f'{m}_s{s}'][va].astype(float) for m in MODELS}
        base = dict(setting=f'{mode}|{sampler}', mode=mode, sampler=sampler, seed=s, fold=f)
        for m, p in probs.items():
            rows.append(dict(base, model=m, **fold_metrics(yv, p, pv, p)))
        ens = np.mean([pd.Series(p).rank(pct=True).to_numpy() for p in probs.values()], axis=0)
        rows.append(dict(base, model='ens', **fold_metrics(yv, ens, pv, np.mean(list(probs.values()), axis=0))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modes', nargs='+', default=['no_wb360', 'pred_wb360'])
    ap.add_argument('--samplers', nargs='+', default=['random', 'S'])
    ap.add_argument('--seeds', type=int, default=9)
    ap.add_argument('--wb-oof', default=None, help='wb360-reg-models-v4/oof_pred_wb360.parquet（pred_wb360 用）')
    ap.add_argument('--keep-attribution', action='store_true',
                    help='DROP_ATTRIBUTION = False：保留醫院欄位，輸出到 data/artifacts/phone_m3_attr/')
    a = ap.parse_args()
    global OUT
    set_drop_attribution(not a.keep_attribution)
    if a.keep_attribution:
        OUT = ROOT / 'data/artifacts/phone_m3_attr'
    OUT.mkdir(parents=True, exist_ok=True)
    print('DROP_ATTRIBUTION =', not a.keep_attribution, '| OUT =', OUT.relative_to(ROOT), flush=True)
    mpath = OUT / 'cv_fold_metrics.csv'

    for mode in a.modes:
        if mode == 'pred_wb360' and not a.wb_oof:
            print('[pred_wb360] 跳過：沒有 --wb-oof'); continue
        t0 = time.time()
        df_train, feature_cols, cat_cols, _ = fi.build_features(mode, a.wb_oof)
        feats = [c for c in feature_cols if c not in fi.COLUMNS_TO_DROP]
        if not a.keep_attribution:
            assert 'attribution' not in cat_cols and 'attribution' not in feature_cols
        else:
            assert 'attribution' in fi.CAT_COLS0 and len(cat_cols) > 0
        print(f'[{mode}] {len(df_train)} rows, {len(feats)} features ({time.time() - t0:.0f}s)', flush=True)
        for sampler in a.samplers:
            oof, splits = run(mode, sampler, df_train, feats, cat_cols, a.seeds)
            o = df_train[['isic_id', 'patient_id', 'target']].reset_index(drop=True).copy() \
                if 'isic_id' in df_train.columns else \
                pd.DataFrame({'isic_id': df_train.index.to_numpy(), 'patient_id': df_train['patient_id'].to_numpy(),
                              'target': df_train['target'].to_numpy()})
            for k, v in oof.items():
                o[k] = v
            o.to_parquet(OUT / f'oof_{mode}_{sampler}.parquet', index=False)
            M = metrics(mode, sampler, df_train, oof, splits)
            if mpath.exists():                         # 保留其他設定，覆蓋這次重跑的
                old = pd.read_csv(mpath)
                M = pd.concat([old[old.setting != f'{mode}|{sampler}'], M], ignore_index=True)
            M.to_csv(mpath, index=False)
            print(M[M.setting == f'{mode}|{sampler}'].groupby('model')[['pAUC', 'NNT@80', 'NNT@90']].mean().round(4), flush=True)


if __name__ == '__main__':
    main()
