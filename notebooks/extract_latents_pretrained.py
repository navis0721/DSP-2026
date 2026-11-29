"""
用外部皮膚鏡資料預訓練的 EVA02（pretrain_old_data.py 的產出）對 ISIC 2024 train 全部影像抽 latent embedding。
這個模型沒看過任何 2024 標籤，用來和「競賽模型最後一個 fold」的 latent 比較分群抽樣的效果。

需在 pretrain_old_data.py 訓練完成後執行（一定要在 notebooks/ 目錄下執行）：

    cd /mnt/nas/users/lyx/isic-2024/notebooks
    python -u extract_latents_pretrained.py 2>&1 | tee extract_latents_pretrained.log

輸出（格式與 train_competition.py 的 latent 相同，列順序 = train-metadata.csv 的順序）：
  ../models/pretraining/latents_old_data.npy           float32, shape (401059, 384)
  ../models/pretraining/latent_isic_ids_old_data.npy   對應的 isic_id
"""
import os, sys, time, warnings

import numpy as np
import pandas as pd
import torch

sys.path.append('../src')
from models import setup_model, ISICModel
from augmentations import get_augmentations
from train_competition import extract_latents

warnings.filterwarnings("ignore", category=FutureWarning)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
original_root = "../data/original"
model_dir = "../models/pretraining"
weights_path = os.path.join(model_dir, "ema_small_pretrained_medium")
model_name = "eva02_small_patch14_336.mim_in22k_ft_in1k"

# 與 pretrain_old_data.py 相同的設定（推論只用到 img_size 與 valid_batch_size）
CONFIG = {"img_size": 336, "valid_batch_size": 64, "device": device}


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def main():
    # pretrain 訓練途中每次進步都會覆寫權重檔，所以不能只看權重在不在；
    # 改看 pretrain 最後一步才寫出的預測檔，確認訓練已完整結束
    finished_marker = "../data/artifacts/old_data_model_forecast_large.parquet"
    if not os.path.exists(finished_marker) or os.path.getmtime(finished_marker) < os.path.getmtime(weights_path):
        sys.exit(f"pretrain_old_data.py 還沒跑完（找不到比權重新的 {finished_marker}），請等它結束再執行。")

    df_train = pd.read_csv(os.path.join(original_root, "train-metadata.csv"), low_memory=False)
    df_train["path"] = original_root + '/train-image/image/' + df_train['isic_id'] + ".jpg"
    log(f"train: {len(df_train)} 筆")

    model = setup_model(model_name, num_classes=3, device=device, model_maker=ISICModel)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    log(f"已載入權重 {weights_path}")

    data_transforms = get_augmentations(CONFIG)
    latents = extract_latents(model, df_train, CONFIG, data_transforms)

    latent_path = os.path.join(model_dir, "latents_old_data.npy")
    ids_path = os.path.join(model_dir, "latent_isic_ids_old_data.npy")
    np.save(latent_path, latents)
    np.save(ids_path, df_train["isic_id"].astype(str).to_numpy())
    log(f"latent {latents.shape} 已存到 {latent_path}，ID 存到 {ids_path}")


if __name__ == "__main__":
    main()
