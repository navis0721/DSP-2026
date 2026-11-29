"""
把 Kaggle 提交 notebook 需要的檔案整理成一個 Kaggle dataset 資料夾。
請用 DL 環境執行（cluster 標籤要和 top-model.ipynb 用同一版 sklearn 才會一模一樣）：

    cd /mnt/nas/users/lyx/isic-2024/notebooks/kaggle
    /mnt/nas/users/lyx/miniconda3/envs/DL/bin/python build_kaggle_dataset.py

輸出 ../../kaggle_dataset/isic2024-bds-artifacts/：
  eva/model__0..4          EVA02 5 fold 權重（../../models/oof_eva_base）
  edgenext/model__0..4     EdgeNeXt 5 fold 權重（../../models/oof_edgenext_base）
  old/model                外部資料預訓練 EVA02（old_set_* 特徵與影像 cluster 的 latent 來源）
  oof_eva.parquet, oof_edgenext.parquet, old_data.parquet   train 上的 OOF / 預測分數
  train_img_clusters.parquet   cluster_img（MiniBatchKMeans 29，同 top-model cell 31）、cl_img_k10（KMeans 10，同 cell 47）
  ref_features.json        CV ablation 用的特徵清單，notebook 會檢查一致
  dataset-metadata.json    給 `kaggle datasets create` 用

上傳：kaggle datasets create -p ../../kaggle_dataset/isic2024-bds-artifacts --dir-mode zip
"""
import argparse, json, os, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'kaggle_dataset' / 'isic2024-bds-artifacts'
ART = ROOT / 'data' / 'artifacts'
MODELS = ROOT / 'models'
def _kaggle_user():
    if 'KAGGLE_USERNAME' in os.environ:
        return os.environ['KAGGLE_USERNAME']
    for p in [Path.home() / '.config' / 'kaggle' / 'kaggle.json', Path.home() / '.kaggle' / 'kaggle.json']:
        if p.exists():
            return json.load(open(p))['username']
    return 'YOUR_KAGGLE_USERNAME'


KAGGLE_USER = _kaggle_user()


def oof_scores(name, col):
    df = pd.read_parquet(ART / f'oof_forecasts_{name}_base.parquet')
    pred = 'tmp_predictions_all__pr' if 'tmp_predictions_all__pr' in df.columns else 'tmp_predictions_all'
    return df[['isic_id', pred]].rename(columns={pred: col})


def copy_weights(src_dir, dst_dir, oof_name, temp=False):
    src_dir, dst_dir = MODELS / src_dir, OUT / dst_dir
    have = [f for f in range(5) if (src_dir / f'model__{f}').exists()]
    missing = [f for f in range(5) if f not in have]
    if missing and not (temp and have):
        sys.exit(f'{src_dir} 缺 fold {missing}：{oof_name} 還沒訓練完，等 train_competition.py 跑完再執行。')
    if missing:
        print(f'TEMP: {src_dir.name} 缺 fold {missing}，暫用 fold {have[-1]} 的權重代替（只供測試流程）')
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in range(5):
        shutil.copy2(src_dir / f'model__{f if f in have else have[-1]}', dst_dir / f'model__{f}')
    if missing:
        return
    oof_path = ART / f'oof_forecasts_{oof_name}_base.parquet'
    newest = max((src_dir / f'model__{f}').stat().st_mtime for f in range(5))
    if oof_path.stat().st_mtime < newest:
        print(f'WARNING: {oof_path.name} 比 {src_dir.name} 的權重舊。如果權重是重新訓練的，'
              f'OOF 也要是同一次訓練的輸出，否則 train（OOF）與 test（新權重）的分數不一致。')


def image_clusters(train_ids):
    """與 top-model.ipynb cell 31（cluster_img）和 cell 47（cl_img_k10）完全相同的做法。"""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import MiniBatchKMeans, KMeans

    lat = np.load(MODELS / 'pretraining' / 'latents_old_data.npy', mmap_mode='r')
    ids = np.load(MODELS / 'pretraining' / 'latent_isic_ids_old_data.npy', allow_pickle=True).astype(str)
    z = PCA(64, random_state=42).fit_transform(StandardScaler().fit_transform(lat))
    labels29 = MiniBatchKMeans(29, random_state=42, n_init=3, batch_size=4096).fit_predict(z)
    img_z = pd.DataFrame(z, index=ids).reindex(train_ids).to_numpy(np.float32)
    out = pd.DataFrame({'isic_id': train_ids,
                        'cluster_img': pd.Series(labels29, index=ids).reindex(train_ids).to_numpy()})
    out['cl_img_k10'] = KMeans(10, n_init=4, random_state=42).fit_predict(img_z)
    assert out.notna().all().all()
    return out.astype({'cluster_img': int, 'cl_img_k10': int})


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--temp', action='store_true',
                    help='暫時版：缺的 fold 用已有的權重補，輸出到 isic2024-bds-artifacts-temp（只供測試 Kaggle 流程）')
    args = ap.parse_args()
    name = 'isic2024-bds-artifacts' + ('-temp' if args.temp else '')
    OUT = OUT.parent / name
    OUT.mkdir(parents=True, exist_ok=True)
    copy_weights('oof_eva_base', 'eva', 'eva', args.temp)
    copy_weights('oof_edgenext_base', 'edgenext', 'edgenext', args.temp)
    (OUT / 'old').mkdir(exist_ok=True)
    shutil.copy2(MODELS / 'pretraining' / 'ema_small_pretrained_medium', OUT / 'old' / 'model')
    print('weights copied')

    oof_scores('eva', 'oof_eva_score').to_parquet(OUT / 'oof_eva.parquet', index=False)
    oof_scores('edgenext', 'oof_edgenext_score').to_parquet(OUT / 'oof_edgenext.parquet', index=False)
    pd.read_parquet(ART / 'old_data_model_forecast_large.parquet').to_parquet(OUT / 'old_data.parquet', index=False)

    train_ids = pd.read_csv(ROOT / 'data' / 'original' / 'train-metadata.csv', usecols=['isic_id'])['isic_id'].astype(str).to_numpy()
    cl = image_clusters(train_ids)
    cl.to_parquet(OUT / 'train_img_clusters.parquet', index=False)
    print('clusters:', {c: cl[c].nunique() for c in ['cluster_img', 'cl_img_k10']})

    # CV ablation 時實際使用的特徵清單（從 ablation 結果檔的 config 取出）
    res = pd.read_csv(ART / 'ablation_benign_sampling.csv', usecols=['name', 'config'])
    feats = json.loads(res[res['name'] == 'random'].config.iloc[-1])['features']
    json.dump(feats, open(OUT / 'ref_features.json', 'w'))

    json.dump({'title': name, 'id': f'{KAGGLE_USER}/{name}',
               'licenses': [{'name': 'CC0-1.0'}]}, open(OUT / 'dataset-metadata.json', 'w'), indent=1)
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e6
    print(f'done -> {OUT}  ({size:.0f} MB)')


if __name__ == '__main__':
    main()
