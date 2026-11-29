"""
用第一名作者 EVA02（ema_small_pretrained）的 train latent 算影像 cluster，打包成小型 Kaggle dataset 給 wb360-bds-* 用。
先執行 ../extract_latents_author.py 產生 latent，再用 DL 環境執行（sklearn 版本與 top-model.ipynb 相同）：

    cd /mnt/nas/users/lyx/isic-2024/notebooks/kaggle
    /mnt/nas/users/lyx/miniconda3/envs/DL/bin/python build_author_clusters.py

分群做法與 build_kaggle_dataset.image_clusters 完全相同（只換 latent）：
  cluster_img = StandardScaler → PCA(64) → MiniBatchKMeans(29)；cl_img_k10 = 同一個 PCA 空間上 KMeans(10)
輸出 ../../kaggle_dataset/isic2024-bds-clusters-author/train_img_clusters_author.parquet + dataset-metadata.json
上傳：kaggle datasets create -p ../../kaggle_dataset/isic2024-bds-clusters-author
"""
import json

import numpy as np
import pandas as pd

import build_kaggle_dataset as b

NAME = 'isic2024-bds-clusters-author'
OUT = b.ROOT / 'kaggle_dataset' / NAME
LAT = b.MODELS / 'author' / 'latents_author.npy'
IDS = b.MODELS / 'author' / 'latent_isic_ids_author.npy'


def main():
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import MiniBatchKMeans, KMeans

    train_ids = pd.read_csv(b.ROOT / 'data' / 'original' / 'train-metadata.csv', usecols=['isic_id'])['isic_id'].astype(str).to_numpy()
    lat = np.load(LAT, mmap_mode='r')
    ids = np.load(IDS, allow_pickle=True).astype(str)
    z = PCA(64, random_state=42).fit_transform(StandardScaler().fit_transform(lat))
    labels29 = MiniBatchKMeans(29, random_state=42, n_init=3, batch_size=4096).fit_predict(z)
    img_z = pd.DataFrame(z, index=ids).reindex(train_ids).to_numpy(np.float32)
    out = pd.DataFrame({'isic_id': train_ids,
                        'cluster_img': pd.Series(labels29, index=ids).reindex(train_ids).to_numpy()})
    out['cl_img_k10'] = KMeans(10, n_init=4, random_state=42).fit_predict(img_z)
    assert out.notna().all().all()
    out = out.astype({'cluster_img': int, 'cl_img_k10': int})

    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / 'train_img_clusters_author.parquet', index=False)
    json.dump({'title': NAME, 'id': f'{b.KAGGLE_USER}/{NAME}', 'licenses': [{'name': 'CC0-1.0'}]},
              open(OUT / 'dataset-metadata.json', 'w'), indent=1)
    for c in ['cluster_img', 'cl_img_k10']:
        print(c, 'sizes:', np.sort(out[c].value_counts().to_numpy())[::-1].tolist())
    print('done ->', OUT)


if __name__ == '__main__':
    main()
