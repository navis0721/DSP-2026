"""
產生 Kaggle 提交用的 notebook（baseline / A / B / C 各一本），內容取自 top-model.ipynb 的特徵工程與 benign sampler。

    cd /mnt/nas/users/lyx/isic-2024/notebooks/kaggle
    python make_kaggle_notebooks.py

每本 notebook 只差最上面的 ABLATION / SAMPLING 設定格；其餘程式完全相同。
"""
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = json.load(open(HERE.parent / 'top-model.ipynb'))
src = lambda i: ''.join(TOP['cells'][i]['source'])

# ---------------------------------------------------------------- ablation 設定
ABLATIONS = {
    'baseline': dict(
        title='Baseline：隨機 benign 抽樣（random）',
        desc='與原本 RandomUnderSampler 相同預算，benign 完全隨機抽。用來和 A/B/C 比 test 分數。CV pAUC 0.1818。',
        cfg="SamplingConfig('random')"),
    'A': dict(
        title='Ablation A：只做 EVA 影像 cluster 配額，cluster 內隨機抽',
        desc='EVA latent（外部資料預訓練 EVA02）→ PCA(64) → KMeans(k=10)。配額 q_c ∝ n_c^0.5，不依風險、不設病人上限。'
             '良性預算與 baseline 相同。CV（seed 1–9 × 5 fold）pAUC 0.1815，random 0.1818。',
        cfg="SamplingConfig('A_img_k10', cluster_col='cl_img_k10', gamma=0.5, risk_frac=0.0)"),
    'B': dict(
        title='Ablation B：只依風險排序挑 benign，不分 cluster',
        desc='每個 fold 挑 risk（EVA 與 EdgeNeXt OOF 預測平均）最高的 benign，不分群、不設病人上限。CV pAUC 0.1727。',
        cfg="SamplingConfig('B_risk_only', risk_frac=1.0)"),
    'C': dict(
        title='Ablation C：EVA cluster 配額 + 風險排序 + 每個病人上限（完整方法）',
        desc='EVA latent → PCA(64) → MiniBatchKMeans(k=29)；γ=0、每群配額一半依風險一半隨機、病人上限 2×、良性預算 2 倍。'
             'CV pAUC 0.1813（C_img 原設定 0.1785，random 0.1818）。',
        cfg="SamplingConfig('C_img_best', cluster_col='cluster_img', gamma=0.0, risk_frac=0.5, patient_cap=2.0, neg_ratio=0.005)"),
}

# ---------------------------------------------------------------- cells
MD_HEAD = """# ISIC 2024 — Benign diversity-aware sampling：{title}

{desc}

**輸入（Add Input）**
- 競賽資料 `isic-2024-challenge`
- 自建 dataset（由 `build_kaggle_dataset.py` 產生）：EVA / EdgeNeXt 各 5 fold 權重、外部資料預訓練 EVA02、
  三個影像模型在 train 上的 OOF 預測、train 的 EVA 影像 cluster 標籤

**流程**
1. 用影像模型對 test 影像推論（EVA ×5 fold、EdgeNeXt ×5 fold、外部資料 EVA02）
2. 特徵工程（與 `top-model.ipynb` 相同）
3. 依本 notebook 的 `SAMPLING` 設定挑 benign，訓練 CatBoost（seed × 5 fold，以 val fold early stopping），各模型對 test 預測取平均
4. 輸出 `submission.csv`

設定：Accelerator 選 GPU，Internet 關閉。
"""

CELL_CONFIG = """# ===== 本 notebook 的設定（各本 notebook 只差這一格） =====
ABLATION = '{name}'
SAMPLING_EXPR = \"\"\"{cfg}\"\"\"
CV_SEEDS = {seeds}   # CV ablation 用 seed 1..9 × 5 fold；時間不夠可以改少

# 除錯開關：預設全部 False = 與原本行為完全相同
FAST_INFER = {fast}     # 影像推論：模型依計算量分到兩張 GPU，兩個 thread 同時跑
SAFE_DECODE = {safe}    # 單張影像讀取 / 解碼失敗時改用全黑影像繼續（最後印出失敗張數），不讓整本 notebook 中斷
FILL_NULL = {null}      # 讀 metadata 時數值欄位固定讀成 Float64，空白（null）也和 NaN 一樣用中位數補
USE_FALLBACK = {fallback}  # 任何步驟出錯仍輸出 submission：推論失敗 → 全部 0.5（pAUC≈0.02）；推論之後失敗 → 影像模型分數
"""

CELL_IMPORTS = """import os, gc, glob, json, time, warnings
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
import polars as pl
import cv2
import torch
import timm
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans
from catboost import CatBoostClassifier, Pool

warnings.filterwarnings('ignore')

ON_KAGGLE = os.path.exists('/kaggle/input')
if ON_KAGGLE:
    # 不寫死路徑：Kaggle 的 input 可能掛在 /kaggle/input/<slug> 或 /kaggle/input/{competitions,datasets}/...
    def _find(fname, max_depth=4):      # 只往下找幾層，避免掃過競賽資料裡 40 萬張 train 影像
        for d in range(1, max_depth + 1):
            hits = sorted(glob.glob('/kaggle/input/' + '*/' * d + fname))
            if hits:
                return hits
        return []

    _comp = _find('train-metadata.csv')
    assert _comp, f'找不到競賽資料：請在 Input 加入 isic-2024-challenge。/kaggle/input 目前有 {glob.glob("/kaggle/input/*/*")}'
    COMP_DIR = os.path.dirname(_comp[0])
    _hits = _find('oof_eva.parquet')
    assert _hits, '找不到 oof_eva.parquet：請把 build_kaggle_dataset.py 產生的 dataset 加進 Input'
    ART_DIR = os.path.dirname(_hits[0])
else:   # 本機測試用
    COMP_DIR = os.environ.get('ISIC_COMP_DIR', '../../data/original')
    ART_DIR = os.environ.get('ISIC_ART_DIR', '../../kaggle_dataset/isic2024-bds-artifacts')

TRAIN_META = f'{COMP_DIR}/train-metadata.csv'
TEST_META = os.environ.get('ISIC_TEST_META', f'{COMP_DIR}/test-metadata.csv')
TEST_HDF5 = os.environ.get('ISIC_TEST_HDF5', f'{COMP_DIR}/test-image.hdf5')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
N_GPU = torch.cuda.device_count()
FAILED_AT = None   # USE_FALLBACK：記錄在哪一步失敗
print('competition:', COMP_DIR, '| artifacts:', ART_DIR, '| device:', DEVICE, N_GPU, '| timm', timm.__version__)
"""

CELL_IMG = """# ===== 1. 影像模型推論（test） =====
# 前處理與訓練時的 valid transform 相同：A.Resize（cv2 INTER_LINEAR）+ A.Normalize
IMG_MEAN = np.array([0.4815, 0.4578, 0.4082], dtype=np.float32) * 255
IMG_STD = np.array([0.2686, 0.2613, 0.2758], dtype=np.float32) * 255

EVA_NAME = 'eva02_small_patch14_336.mim_in22k_ft_in1k'
EDGENEXT_NAME = 'edgenext_base.in21k_ft_in1k'


class ISICModel(nn.Module):              # 同 src/models.py
    def __init__(self, model_name, num_classes=1):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=False)
        self.model.head = nn.Linear(self.model.head.in_features, num_classes)
        self.sigmoid = nn.Sigmoid() if num_classes == 1 else nn.Softmax(dim=1)

    def forward(self, images):
        return self.sigmoid(self.model(images))


class ISICModelEdgnet(nn.Module):        # 同 src/models.py
    def __init__(self, model_name, num_classes=1):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=False, num_classes=num_classes, global_pool='avg')
        self.sigmoid = nn.Sigmoid()

    def forward(self, images):
        return self.sigmoid(self.model(images))


class ImageSet(Dataset):
    \"\"\"source = 'hdf5'（Kaggle test）或 JPG 資料夾路徑（本機檢查用）。回傳 336 與 256 兩種尺寸。\"\"\"
    def __init__(self, ids, source, sizes=(336, 256)):
        self.ids, self.source, self.sizes, self.h5 = list(ids), source, sizes, None

    def __len__(self):
        return len(self.ids)

    def _read(self, isic_id):
        if self.source == 'hdf5':
            if self.h5 is None:
                import h5py
                self.h5 = h5py.File(TEST_HDF5, 'r')
            img = cv2.imdecode(np.frombuffer(self.h5[isic_id][()], np.uint8), cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(os.path.join(self.source, f'{isic_id}.jpg'))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        bad = False
        try:
            img = self._read(self.ids[i])
        except Exception:
            if not SAFE_DECODE:
                raise
            img, bad = np.zeros((self.sizes[0], self.sizes[0], 3), np.uint8), True   # SAFE_DECODE：讀不到就用全黑影像
        out = []
        for s in self.sizes:
            x = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            out.append(torch.from_numpy(((x - IMG_MEAN) / IMG_STD).transpose(2, 0, 1).copy()))
        return (*out, bad)


def load_model(kind, path, device):
    if kind == 'eva':
        m = ISICModel(EVA_NAME, 1)
    elif kind == 'old':
        m = ISICModel(EVA_NAME, 3)
    else:
        m = ISICModelEdgnet(EDGENEXT_NAME, 1)
    m.load_state_dict(torch.load(path, map_location='cpu'))
    return m.eval().to(device)


def _device_plan(folds):
    \"\"\"{model key: (kind, 權重路徑, 輸入尺寸 index, device)}。\"\"\"
    plan = {f'eva_{f}': ('eva', f'{ART_DIR}/eva/model__{f}', 0) for f in folds}
    plan |= {f'edgenext_{f}': ('edgenext', f'{ART_DIR}/edgenext/model__{f}', 1) for f in folds}
    plan['old'] = ('old', f'{ART_DIR}/old/model', 0)
    if FAST_INFER and N_GPU > 1:
        # 336px EVA02-S 計算量約為 256px EdgeNeXt-B 的 3～4 倍：GPU0 放 3 個 EVA + old，GPU1 放其餘 EVA + 全部 EdgeNeXt
        on0 = {f'eva_{f}' for f in list(folds)[:3]} | {'old'}
        return {k: (*v, 'cuda:0' if k in on0 else 'cuda:1') for k, v in plan.items()}
    dev2 = 'cuda:1' if N_GPU > 1 else DEVICE         # 原本的分法：EdgeNeXt 放第二張，其餘第一張
    return {k: (*v, dev2 if v[0] == 'edgenext' else DEVICE) for k, v in plan.items()}


def predict_images(ids, source, folds=range(5), batch_size=64, num_workers=4):
    \"\"\"回傳 dict：eva_{f}, edgenext_{f}（f = fold）與 old（3 類機率），每張影像一列。\"\"\"
    models = {k: (load_model(kind, path, dev), size_i, dev) for k, (kind, path, size_i, dev) in _device_plan(folds).items()}
    fast = FAST_INFER and N_GPU > 1   # batch size 維持 64：fp16 下改 batch size 會讓 EdgeNeXt 分數有 ~1e-3 的差異
    loader = DataLoader(ImageSet(ids, source), batch_size=batch_size, num_workers=num_workers, shuffle=False,
                        pin_memory=fast)
    preds = {k: [] for k in models}
    use_amp = DEVICE.startswith('cuda')
    n_bad = 0

    def run_device(dev, batch):
        # 同一張 GPU 上的模型依序跑；結果留在 GPU 上，最後才一次搬回 CPU，避免每個模型都同步等待
        out = {}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            xs = {}
            for k, (m, size_i, d) in models.items():
                if d != dev:
                    continue
                if size_i not in xs:
                    xs[size_i] = batch[size_i].to(dev, non_blocking=True)
                out[k] = m(xs[size_i]).float()
        return {k: v.cpu().numpy() for k, v in out.items()}

    if fast:
        from concurrent.futures import ThreadPoolExecutor
        devices = sorted({d for _, _, d in models.values()})
        with ThreadPoolExecutor(len(devices)) as ex:
            for batch in tqdm(loader, desc='image models (2 GPU)'):
                n_bad += int(batch[-1].sum())
                for fut in [ex.submit(run_device, d, batch) for d in devices]:
                    for k, v in fut.result().items():
                        preds[k].append(v)
    else:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            for batch in tqdm(loader, desc='image models'):
                n_bad += int(batch[-1].sum())
                xs = {}
                for k, (m, size_i, dev) in models.items():
                    key = (size_i, dev)
                    if key not in xs:
                        xs[key] = batch[size_i].to(dev, non_blocking=True)
                    preds[k].append(m(xs[key]).float().cpu().numpy())
    if SAFE_DECODE:
        print(f'SAFE_DECODE：{n_bad} 張影像讀取失敗，以全黑影像代替')
    del models; gc.collect(); torch.cuda.empty_cache()
    return {k: np.concatenate(v) for k, v in preds.items()}


df_test_meta = pd.read_csv(TEST_META, usecols=['isic_id'])
_t0 = time.time()
_p = predict_images(df_test_meta['isic_id'].astype(str).tolist(), 'hdf5')
test_img_preds = pd.DataFrame({
    'isic_id': df_test_meta['isic_id'].astype(str),
    'oof_eva_score': np.mean([_p[f'eva_{f}'].reshape(-1) for f in range(5)], axis=0),
    'oof_edgenext_score': np.mean([_p[f'edgenext_{f}'].reshape(-1) for f in range(5)], axis=0),
    'old_set_0': _p['old'][:, 0], 'old_set_1': _p['old'][:, 1], 'old_set_2': _p['old'][:, 2],
})
print(f'image inference: {len(test_img_preds)} images, {time.time() - _t0:.0f}s')
test_img_preds.describe()
"""

# --- 特徵工程：cell 3（欄位定義）、cell 7（read_data）、cell 8/10/11 取自 top-model.ipynb ---
c3 = src(3)
c3 = c3[c3.index('err = 1e-5'):]
c7 = src(7)
_age_old = "pl.col('age_approx').cast(pl.String).replace('NA', np.nan).cast(pl.Float64),"
assert _age_old in c7
c7 = c7.replace(_age_old,
    "# 'NA' -> NaN（與原本 replace('NA', np.nan) 相同，改寫成不受 polars 版本影響的形式）\n"
    "            pl.when(pl.col('age_approx').cast(pl.String) == 'NA').then(float('nan'))\n"
    "              .otherwise(pl.col('age_approx').cast(pl.String).cast(pl.Float64, strict=False)).alias('age_approx'),")
c7 = c7.replace("def read_data(path):\n    return (\n        pl.read_csv(path)",
                "def read_data(path):\n    return (\n        pl.read_csv(path, **_csv_kwargs())")
assert '_csv_kwargs' in c7
_fill_nan = "pl.col(pl.Float64).fill_nan(pl.col(pl.Float64).median()), # You may want to impute test data with train\n        )\n"
assert _fill_nan in c7
c7 = c7.replace(_fill_nan, _fill_nan + "        .pipe(_fill_null)\n")

FE_HELPERS = """

def _csv_kwargs():
    kw = dict(infer_schema_length=10000)
    if FILL_NULL:   # 數值欄位固定 Float64，不受前 10000 列推斷的型別影響；age_approx 先讀成字串再處理 'NA'
        kw['schema_overrides'] = {c: pl.Float64 for c in num_cols if c != 'age_approx'} | {'age_approx': pl.String}
    return kw


def _fill_null(df):
    if not FILL_NULL:
        return df
    return df.with_columns(pl.col(pl.Float64).fill_null(pl.col(pl.Float64).median()))
"""

CELL_FE_DEFS = ("# ===== 2. 特徵工程（與 top-model.ipynb 相同） =====\nid_col, target_col, group_col = 'isic_id', 'target', 'patient_id'\n"
                + c3 + FE_HELPERS + "\n\n" + c7 + "\n\n" + src(10) + "\n\n" + src(11))

CELL_FE_RUN = """# 依 top-model.ipynb cell 12–19 的順序建立特徵；train 與 test 各自在自己的資料內算 patient / group 統計
df_train = read_data(TRAIN_META)
df_test = read_data(TEST_META)

encoder = OneHotEncoder(sparse_output=False, dtype=np.int32, handle_unknown='ignore')
encoder.fit(df_train[cat_cols])
new_cat_cols = [f'onehot_{i}' for i in range(len(encoder.get_feature_names_out()))]
for _df in (df_train, df_test):
    _df[new_cat_cols] = encoder.transform(_df[cat_cols])
    _df[new_cat_cols] = _df[new_cat_cols].astype('category')
for col in cat_cols:
    feature_cols.remove(col)
feature_cols.extend(new_cat_cols)
cat_cols = new_cat_cols

def lof_feature(df):
    if df.groupby('patient_id').size().max() < 3:      # 例如公開的 3 列 test：沒有病人有 ≥3 張，原函式會出錯
        return df.assign(of=-1.0)
    return get_lof_score(df, top_lof_features, output_col_name='of', lof_column='patient_id')


df_train, df_test = lof_feature(df_train).reset_index(), lof_feature(df_test).reset_index()
feature_cols += ['of']

# 影像模型分數：train 用 OOF，test 用上面的推論結果
_oof = (pd.read_parquet(f'{ART_DIR}/oof_eva.parquet')
        .merge(pd.read_parquet(f'{ART_DIR}/oof_edgenext.parquet'), on='isic_id')
        .merge(pd.read_parquet(f'{ART_DIR}/old_data.parquet'), on='isic_id'))
df_train = df_train.merge(_oof, how='left', on='isic_id')
df_test = df_test.merge(test_img_preds, how='left', on='isic_id')
assert df_train['oof_eva_score'].notna().all() and df_test['oof_eva_score'].notna().all()


def add_model_features(df):
    for c in ['old_set_0', 'old_set_1', 'old_set_2', 'oof_eva_score', 'oof_edgenext_score']:
        df[f'{c}_m'] = df[c] / df.groupby('patient_id')[c].transform('mean')
    _g = df.groupby(['attribution', 'tbp_lv_location', 'age_approx'], observed=False)
    for c in ['oof_edgenext_score', 'oof_eva_score']:
        df[f'{c}_mean_tmp'] = (df[c] - _g[c].transform('mean')) / _g[c].transform('std')
    return df


df_train, df_test = add_model_features(df_train), add_model_features(df_test)
feature_cols += ['old_set_0', 'old_set_1', 'old_set_2', 'old_set_0_m', 'old_set_1_m', 'old_set_2_m']
feature_cols += ['oof_eva_score', 'oof_eva_score_m', 'oof_edgenext_score', 'oof_edgenext_score_m']
feature_cols += ['oof_edgenext_score_mean_tmp', 'oof_eva_score_mean_tmp']

# tabular KMeans(29)（cell 18）：在 train 上 fit，test 用同一個 scaler / kmeans 指派 cluster
_scaler = StandardScaler().fit(df_train[top_lof_features])
np.random.seed(42)
_kmeans = KMeans(n_clusters=29, random_state=42).fit(_scaler.transform(df_train[top_lof_features]))
df_train['cluster_labels'] = _kmeans.labels_
df_test['cluster_labels'] = _kmeans.predict(_scaler.transform(df_test[top_lof_features]))

""" + src(19)[:src(19).index("df_train['cluster_labels'] = cluster_labels")] + """
def add_cluster_features(df):
    _g = df.groupby('cluster_labels')
    for col in columns_for_cluster_culculations:
        df[f'{col}__cluster'] = (df[col] - _g[col].transform('mean')) / _g[col].transform('std')
    return df


df_train, df_test = add_cluster_features(df_train), add_cluster_features(df_test)
feature_cols += [f'{col}__cluster' for col in columns_for_cluster_culculations]

""" + src(24)[src(24).index('columns_to_drop'):] + """
FEATURES = [c for c in feature_cols if c not in columns_to_drop]
_ref = json.load(open(f'{ART_DIR}/ref_features.json'))
assert FEATURES == _ref, f'特徵與 CV ablation 不一致：{set(FEATURES) ^ set(_ref)}'
print(f'train {df_train.shape}, test {df_test.shape}, {len(FEATURES)} features（與 CV ablation 相同）')
"""

c29 = src(29)
CELL_SAMPLER = ("# ===== 3. Benign sampler（與 top-model.ipynb cell 29 相同） =====\nsampling_ratio = 0.01\n"
                + c29[c29.index('# Benign ranking score'):c29.index('def missing_cluster_col')].rstrip() + "\n\n\n"
                + c29[c29.index('def resample_fold'):].rstrip() + "\n")

CELL_CLUSTERS = """# EVA 影像 cluster 標籤（build_kaggle_dataset.py 預先算好：cluster_img = MiniBatchKMeans(29)，cl_img_k10 = KMeans(10)）
df_train = df_train.merge(pd.read_parquet(f'{ART_DIR}/train_img_clusters.parquet'), how='left', on='isic_id')
df_train['risk'] = df_train[['oof_eva_score', 'oof_edgenext_score']].mean(axis=1)

CFG = eval(SAMPLING_EXPR)
if CFG.cluster_col:
    assert df_train[CFG.cluster_col].notna().all()
print(CFG)
"""

CELL_TRAIN = """# ===== 4. CatBoost：seed × 5 fold，以 val fold early stopping，test 預測取平均 =====
MODEL_PARAMS = dict(        # top-model.ipynb cell 24 / 30（ablation_model_config）
    learning_rate=0.02606161517843435, l2_leaf_reg=18.04422276698195, depth=6,
    bagging_temperature=0.8735940473548339, border_count=256, grow_policy='Lossguide',
    min_data_in_leaf=38, iterations=2000, loss_function='Logloss',
)


def custom_metric_raw(y_hat, y_true):
    min_tpr = 0.80
    max_fpr = abs(1 - min_tpr)
    v_gt = abs(y_true - 1)
    v_pred = 1.0 - np.asarray(y_hat)
    partial_auc_scaled = roc_auc_score(v_gt, v_pred, max_fpr=max_fpr)
    return 0.5 * max_fpr**2 + (max_fpr - 0.5 * max_fpr**2) / (1.0 - 0.5) * (partial_auc_scaled - 0.5)


def make_catboost(random_seed):
    gpu = dict(task_type='GPU', devices='0') if DEVICE.startswith('cuda') else dict(task_type='CPU', thread_count=-1)
    return CatBoostClassifier(eval_metric='AUC', od_wait=100, random_state=random_seed, **MODEL_PARAMS, **gpu)


X_test = df_test[FEATURES]
test_pred = np.zeros(len(df_test))
cv_rows = []
n_models = 0
for random_seed in CV_SEEDS:
    tsp = StratifiedGroupKFold(5, shuffle=True, random_state=random_seed)
    for fold_n, (train_index, val_index) in enumerate(tsp.split(df_train, y=df_train.target, groups=df_train[group_col])):
        t0 = time.time()
        tr = df_train.iloc[train_index].reset_index(drop=True)
        va = df_train.iloc[val_index].reset_index(drop=True)
        idx, diag = resample_fold(tr, CFG, seed=random_seed * 100 + fold_n)
        x, y = tr[FEATURES].iloc[idx].reset_index(drop=True), tr['target'].iloc[idx].to_numpy()

        clf = make_catboost(random_seed)
        clf.fit(Pool(x, y, cat_features=cat_cols),
                eval_set=Pool(va[FEATURES], va['target'].values, cat_features=cat_cols), verbose=False)
        pauc = custom_metric_raw(clf.predict_proba(va[FEATURES])[:, 1], va['target'].values)
        test_pred += clf.predict_proba(X_test)[:, 1]
        n_models += 1
        cv_rows.append({'random_seed': random_seed, 'fold': fold_n, 'pauc': pauc, **diag})
        print(f'seed {random_seed} fold {fold_n}: pAUC={pauc:.4f}  benign={diag[\"n_benign_selected\"]}  ({time.time() - t0:.0f}s)')
        del clf; gc.collect()

test_pred /= n_models
cv = pd.DataFrame(cv_rows)
print(f'[{CFG.name}] CV pAUC = {cv.pauc.mean():.4f} ± {cv.pauc.std():.4f}  ({len(cv)} folds)')
"""

CELL_SUBMIT = """# ===== 5. 輸出 =====
if FAILED_AT is None:
    submission = pd.DataFrame({'isic_id': df_test['isic_id'], 'target': test_pred})
elif FAILED_AT != 'inference':   # USE_FALLBACK：推論成功、之後失敗 → 影像模型分數（EVA 與 EdgeNeXt 平均）
    submission = pd.DataFrame({'isic_id': test_img_preds['isic_id'],
                               'target': test_img_preds[['oof_eva_score', 'oof_edgenext_score']].mean(axis=1)})
else:                            # USE_FALLBACK：推論就失敗 → 常數 0.5
    submission = pd.read_csv(TEST_META, usecols=['isic_id']).assign(target=0.5)
print('FAILED_AT =', FAILED_AT)
submission.to_csv('submission.csv', index=False)
submission.head()
"""


def guard(stage, s):
    """USE_FALLBACK 版：整格包在 try 裡，出錯就記下 FAILED_AT 並跳過之後的步驟。"""
    body = textwrap.indent(s.rstrip('\n'), '        ')
    return (f"if FAILED_AT is None:   # USE_FALLBACK：出錯時記錄步驟並跳過後面\n    try:\n{body}\n"
            f"    except Exception:\n        import traceback; traceback.print_exc()\n"
            f"        FAILED_AT = '{stage}'\n        print('FALLBACK：失敗於', FAILED_AT)\n")


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(keepends=True)}


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.splitlines(keepends=True)}


FLAGS = ('fast', 'safe', 'null', 'fallback')

# 除錯用：都以 baseline 為基礎、CV_SEEDS=[1]，每本只開一個開關，分別提交看哪一本能成功
DEBUG = {
    'fast': '加快影像推論（兩張 GPU 平行）',
    'safe': '單張影像讀取失敗時以全黑影像代替',
    'null': 'metadata 數值欄位固定 Float64，null 也補中位數',
    'fallback': '出錯仍輸出 submission（推論失敗 → 全 0.5；之後失敗 → 影像模型分數）',
}

MD_DEBUG = """

**除錯版（{tag}）**：只開 `{flag}`＝True —— {what}。
以 baseline 設定、`CV_SEEDS=[1]` 執行；四本除錯版只差這一個開關。
"""

STAGES = ['inference', 'fe_defs', 'fe_run', 'sampler', 'clusters', 'train']


def build(name, a, out_name=None, seeds='list(range(1, 10))', flags=(), head_extra=''):
    on = {f: f in flags for f in FLAGS}
    cfg = CELL_CONFIG.format(name=name, cfg=a['cfg'], seeds=seeds, **on)
    body = [CELL_IMG, CELL_FE_DEFS, CELL_FE_RUN, CELL_SAMPLER, CELL_CLUSTERS, CELL_TRAIN]
    if on['fallback']:
        body = [guard(st, s) for st, s in zip(STAGES, body)]
    cells = ([md(MD_HEAD.format(**a) + head_extra), code(cfg), code(CELL_IMPORTS)]
             + [code(s) for s in body] + [code(CELL_SUBMIT)])
    name = out_name or name
    nb = {'cells': cells, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
        'kaggle': {'accelerator': 'gpu', 'isInternetEnabled': False, 'isGpuEnabled': True}},
        'nbformat': 4, 'nbformat_minor': 4}
    out = HERE / f'isic-bds-{name}.ipynb'
    json.dump(nb, open(out, 'w'), ensure_ascii=False, indent=1)
    print('wrote', out)


if __name__ == '__main__':
    for name, a in ABLATIONS.items():
        build(name, a)
    for flag, what in DEBUG.items():
        build('baseline', ABLATIONS['baseline'], out_name=f'debug-{flag}', seeds='[1]', flags=(flag,),
              head_extra=MD_DEBUG.format(tag=flag, flag={'fast': 'FAST_INFER', 'safe': 'SAFE_DECODE', 'null': 'FILL_NULL',
                                                         'fallback': 'USE_FALLBACK'}[flag], what=what))
