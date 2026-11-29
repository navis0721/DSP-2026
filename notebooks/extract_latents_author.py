"""
用第一名作者公開的外部資料預訓練 EVA02（Kaggle dataset ilya9711nov/skin-models-base 的 ema_small_pretrained）
對 ISIC 2024 train 全部影像抽 latent embedding，給 wb360-bds-* notebook 的影像分群使用。
做法與 extract_latents_pretrained.py 相同，只換權重。

    cd /mnt/nas/users/lyx/isic-2024/notebooks
    python -u extract_latents_author.py 2>&1 | tee extract_latents_author.log

權重下載：kaggle datasets download ilya9711nov/skin-models-base -f ema_small_pretrained -p ../models/author（下載後是 zip，要解壓）
輸出（列順序 = train-metadata.csv）：
  ../models/author/latents_author.npy           float32, shape (401059, 384)
  ../models/author/latent_isic_ids_author.npy   對應的 isic_id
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
model_dir = "../models/author"
weights_path = os.path.join(model_dir, "ema_small_pretrained")
model_name = "eva02_small_patch14_336.mim_in22k_ft_in1k"
CONFIG = {"img_size": 336, "valid_batch_size": 64, "device": device}


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def main():
    df_train = pd.read_csv(os.path.join(original_root, "train-metadata.csv"), low_memory=False)
    df_train["path"] = original_root + '/train-image/image/' + df_train['isic_id'] + ".jpg"
    log(f"train: {len(df_train)} 筆")

    model = setup_model(model_name, num_classes=3, device=device, model_maker=ISICModel)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    log(f"已載入權重 {weights_path}")

    latents = extract_latents(model, df_train, CONFIG, get_augmentations(CONFIG))
    np.save(os.path.join(model_dir, "latents_author.npy"), latents)
    np.save(os.path.join(model_dir, "latent_isic_ids_author.npy"), df_train["isic_id"].astype(str).to_numpy())
    log(f"latent {latents.shape} 已存到 {model_dir}")


if __name__ == "__main__":
    main()
