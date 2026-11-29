"""
把 Benign Diversity-aware Sampling（BDS）移植到組員確認可提交的 wb360-aligned-submission-fastall.ipynb。

    cd /mnt/nas/users/lyx/isic-2024/notebooks/kaggle
    python make_wb360_bds_notebooks.py

輸出 wb360-bds-{A,B,C}.ipynb。改動只有：
  1. 新增一格 [BDS] 設定與 sampler（與 make_kaggle_notebooks.py / top-model.ipynb cell 29 同一份程式）
  2. CatBoost / LightGBM / XGBoost 的訓練函式：原本的 RandomOverSampler + RandomUnderSampler
     換成 resample_fold（正例過採樣比例相同，benign 依 SAMPLING 設定挑選，benign 預算相同）
其餘（WB360 MODE、影像推論、特徵、模型參數、集成方式）完全不動。
SAMPLING_EXPR = 'None' 時走原本的 imblearn 路徑，結果與原 notebook 相同。

額外 Input：自建 dataset isic2024-bds-clusters-author（build_author_clusters.py 產生，只有 train_img_clusters_author.parquet：
第一名作者的外部資料預訓練 EVA02（skin-models-base/ema_small_pretrained）latent → PCA(64) → KMeans 的 train 影像 cluster 標籤）。
"""
import copy
import json
import re
from pathlib import Path

import make_kaggle_notebooks as mk

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'wb360-aligned-submission-fastall.ipynb'

ABLATIONS = {k: mk.ABLATIONS[k] for k in ('A', 'B', 'C')}

# ---------------------------------------------------------------- 新增的 [BDS] cell
CELL_BDS = '''# [BDS] Benign Diversity-aware Sampling ------------------------------------------------------
# 影像 cluster：作者的外部資料預訓練 EVA02（ema_small_pretrained）latent 分群，與本 notebook 的影像模型同一來源
# 取代 RandomUnderSampler：benign 依 EVA 影像 cluster 配額 / 風險排序 / 病人上限挑選，預算與原本相同。
# SAMPLING_EXPR = 'None' -> 走原本的 RandomOverSampler + RandomUnderSampler（與原 notebook 相同）
SAMPLING_EXPR = """{cfg}"""   # {title}

from dataclasses import dataclass
from typing import Optional
import glob, os

_hits = [p for d in range(1, 5) for p in glob.glob('/kaggle/input/' + '*/' * d + 'train_img_clusters_author.parquet')]
assert _hits, '找不到 train_img_clusters_author.parquet：請把 isic2024-bds-clusters-author dataset 加進 Input'
BDS_DIR = os.path.dirname(sorted(_hits)[0])
print('BDS_DIR =', BDS_DIR)

''' + mk.CELL_SAMPLER.split('\n', 1)[1].replace(
    "# Benign ranking score: mean of the two OOF image-model predictions (OOF -> no target leakage).\n"
    "df_train['risk'] = df_train[['oof_eva_score', 'oof_edgenext_score']].mean(axis=1)\n",
    "") + '''

# sampler 需要的欄位（與 df_train 逐列對齊；df_train 之後不再改變列順序）
_ids = df_train['isic_id'] if 'isic_id' in df_train.columns else pd.Series(df_train.index, index=df_train.index)
_cl = pd.read_parquet(f'{BDS_DIR}/train_img_clusters_author.parquet').set_index('isic_id')
BDS_META = pd.DataFrame({
    'target': df_train['target'].to_numpy(),
    'patient_id': df_train['patient_id'].to_numpy(),
    # Benign ranking score：兩個影像模型 OOF 預測的平均（OOF -> 沒有 target leakage）
    'risk': df_train[['predictions_eva', 'predictions_edg']].mean(axis=1).to_numpy(),
    'cluster_img': _ids.map(_cl['cluster_img']).to_numpy(),
    'cl_img_k10': _ids.map(_cl['cl_img_k10']).to_numpy(),
})

CFG = eval(SAMPLING_EXPR)
if CFG is not None and CFG.cluster_col:
    assert BDS_META[CFG.cluster_col].notna().all(), 'train 有影像沒有 cluster 標籤'
print('[BDS]', CFG)
BDS_LOG = []


def bds_resample(train_index, x, y, seed):
    """x, y：該 fold 的 train slice（已 reset_index）。回傳 BDS 抽樣後的 x, y。"""
    tr = BDS_META.iloc[train_index].reset_index(drop=True)
    assert (tr['target'].to_numpy() == np.asarray(y)).all()
    idx, diag = resample_fold(tr, CFG, seed=seed)
    BDS_LOG.append(diag)
    return x.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
'''


# ---------------------------------------------------------------- Kaggle input 路徑
# Kaggle 新版把 input 掛在 /kaggle/input/{competitions,datasets,notebooks}/... ，原 notebook 寫死的
# '/kaggle/input/<slug>'、'../input/<slug>' 會找不到檔案。改成依各 input 裡的代表檔案找出實際目錄。
CELL_INPUTS = """# [PATH] 找出各 input 的實際目錄（Kaggle 可能掛在 /kaggle/input/<slug> 或 .../{competitions,datasets,notebooks}/.../<slug>）
import glob, os
_INPUT_MARKERS = {
    'isic-2024-challenge': 'train-metadata.csv',
    'skin-models-base': 'eva_model__0',
    'old-models-predictions': 'old_data_model_forecast.parquet',
}


def _find_input(marker, max_depth=4):      # 只往下找幾層，避免掃過 40 萬張 train 影像
    for d in range(1, max_depth + 1):
        hits = sorted(glob.glob('/kaggle/input/' + '*/' * d + marker))
        if hits:
            return os.path.dirname(hits[0])
    return None


INP = {}
for _slug, _marker in _INPUT_MARKERS.items():
    INP[_slug] = _find_input(_marker) or f'../input/{_slug}'
    print(f'{_slug:24s} -> {INP[_slug]}')
"""

_PATH_RE = re.compile(r"""(['"])(?:\.\./input|/kaggle/input)/([\w-]+)(/[^'"]*)?\1""")


def _fix_paths(s):
    def sub(m):
        q, slug, rest = m.group(1), m.group(2), m.group(3) or ''
        if slug not in ('isic-2024-challenge', 'skin-models-base', 'old-models-predictions'):
            return m.group(0)
        iq = '"' if q == "'" else "'"
        key = f'INP[{iq}{slug}{iq}]'
        return f'f{q}{{{key}}}{rest}{q}' if rest else key
    return _PATH_RE.sub(sub, s)

# ---------------------------------------------------------------- 訓練函式的替換
def _pipeline_old(clf_expr, rs):
    BLANK12 = " " * 12
    return (f"""            cb_model = Pipeline([
                ('sampler_1', RandomOverSampler(sampling_strategy= 0.003 , random_state={rs})),
                ('sampler_2', RandomUnderSampler(sampling_strategy=sampling_ratio , random_state={rs})),
                ('classifier', {clf_expr}),
            ])
{BLANK12}
            cb_model.fit(train_slice_x, train_slice_y)
""",
            f"""            if CFG is None:   # [BDS] 原本的 imblearn 路徑
                cb_model = Pipeline([
                    ('sampler_1', RandomOverSampler(sampling_strategy= 0.003 , random_state={rs})),
                    ('sampler_2', RandomUnderSampler(sampling_strategy=sampling_ratio , random_state={rs})),
                    ('classifier', {clf_expr}),
                ])
                cb_model.fit(train_slice_x, train_slice_y)
            else:             # [BDS] benign diversity-aware sampling
                _x, _y = bds_resample(train_index, train_slice_x, train_slice_y, seed=random_seed * 100 + fold_n)
                cb_model = {clf_expr}
                cb_model.fit(_x, _y)
""")


REPLACEMENTS = [
    _pipeline_old('cb.CatBoostClassifier(**cb_params)', 'seed'),
    _pipeline_old('lgb.LGBMClassifier(**lgb_params)', 'random_seed'),
    _pipeline_old('xgb.XGBClassifier(**xgb_params)', 'random_seed'),
    ("""                if model_config_cb.do_sample:
                    cb_model = Pipeline([
                        ('sampler_1', RandomOverSampler(sampling_strategy=0.003 , random_state=random_seed)),
                        ('sampler_2', RandomUnderSampler(sampling_strategy=sampling_ratio , random_state=random_seed)),
                    ])

                    train_slice_x, train_slice_y = cb_model.fit_resample(train_slice_x, train_slice_y)
""",
     """                if model_config_cb.do_sample and CFG is not None:   # [BDS] benign diversity-aware sampling
                    train_slice_x, train_slice_y = bds_resample(
                        train_index, train_slice_x, train_slice_y, seed=random_seed * 100 + fold_n)
                elif model_config_cb.do_sample:
                    cb_model = Pipeline([
                        ('sampler_1', RandomOverSampler(sampling_strategy=0.003 , random_state=random_seed)),
                        ('sampler_2', RandomUnderSampler(sampling_strategy=sampling_ratio , random_state=random_seed)),
                    ])

                    train_slice_x, train_slice_y = cb_model.fit_resample(train_slice_x, train_slice_y)
"""),
]

MD_BDS = """### [BDS] Benign Diversity-aware Sampling：{title}

{desc}

本 notebook = `wb360-aligned-submission-fastall.ipynb`（WB360 MODE 不變）＋ 標記 **[BDS]** 的改動：
CatBoost / LightGBM / XGBoost 每個 fold 的 benign 抽樣由 `RandomUnderSampler` 換成 BDS（預算相同，正例過採樣相同）。
額外 Input：dataset `isic2024-bds-clusters-author`（`train_img_clusters_author.parquet`：作者 EVA02 latent 的影像 cluster 標籤）。
"""


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.splitlines(keepends=True)}


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(keepends=True)}


def build(name, a):
    nb = copy.deepcopy(json.load(open(SRC)))
    cells = nb['cells']
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
            c['source'] = _fix_paths(''.join(c['source'])).splitlines(keepends=True)
    i_imp = next(i for i, c in enumerate(cells) if 'import albumentations' in ''.join(c['source']))
    cells.insert(i_imp + 1, code(CELL_INPUTS))

    # 訓練函式所在的 cell
    i_train = next(i for i, c in enumerate(cells) if 'def run_model_old_cb' in ''.join(c['source']))
    s = ''.join(cells[i_train]['source'])
    for old, new in REPLACEMENTS:
        assert s.count(old) == 1, old[:200]
        s = s.replace(old, new)
    cells[i_train]['source'] = s.splitlines(keepends=True)

    # [BDS] cell：放在 EVA / EdgeNeXt OOF 都 merge 進 df_train 之後（predictions_edg 加入 feature_cols 的那格）
    i_edg = next(i for i, c in enumerate(cells) if "feature_cols += ['predictions_edg', 'predictions_edg_m']" in ''.join(c['source']))
    cells.insert(i_edg + 1, code(CELL_BDS.replace('{cfg}', a['cfg']).replace('{title}', a['title'])))
    cells.insert(1, md(MD_BDS.format(**a)))

    # 結尾印出 BDS 抽樣摘要
    cells.append(code("if CFG is not None:\n    print(CFG.name, pd.DataFrame(BDS_LOG).mean(numeric_only=True).round(4).to_dict())\n"))

    out = HERE / f'wb360-bds-{name}.ipynb'
    json.dump(nb, open(out, 'w'), ensure_ascii=False, indent=1)
    print('wrote', out)


if __name__ == '__main__':
    for name, a in ABLATIONS.items():
        build(name, a)
