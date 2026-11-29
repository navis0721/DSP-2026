"""
用 ISIC Archive 外部皮膚鏡資料預訓練 EVA02（3 類：nevus / bkl / melanoma），
再對 ISIC 2024 train 全部影像輸出 3 類機率，存成 parquet 給後續 GBDT 當特徵。

由 NN-base-experiments-old-data.ipynb 整理而來，適合放在 tmux 背景執行：

    tmux new -s pretrain
    conda activate DL
    cd /mnt/nas/users/lyx/isic-2024/notebooks      # 程式用相對路徑，一定要在這個目錄執行
    python -u pretrain_old_data.py 2>&1 | tee pretrain.log

中斷後重跑會沿用快取：
  - hash 結果：../data/artifacts/external_derm_hash.parquet
  - 去重複後的資料表：../data/artifacts/external_derm_dedup.parquet
  - 縮圖：已存在且能正常讀取的 png 會跳過
（訓練本身不會接續，會從頭訓練。）
"""
import sys, os, time, copy, gc
import hashlib
import multiprocessing as mp
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torcheval.metrics.functional import multiclass_auroc
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from PIL import Image

sys.path.append('../src')
from utils import set_seed
from models import setup_model
from training import fetch_scheduler, train_one_epoch, valid_one_epoch
from datasets import ISICDatasetSimple, ISICDatasetSamplerMulticlass
from augmentations import get_augmentations


# ----------------------------------------------------------------------------
# 設定
# ----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_dir = "../models/pretraining"
str_model_name = "ema_small_pretrained_medium"

CONFIG = {
    "seed": 42,
    "epochs": 500,
    "img_size": 336,
    "train_batch_size": 32,
    "valid_batch_size": 64,
    "learning_rate": 1e-4,
    "scheduler": 'CosineAnnealingLR',
    "min_lr": 1e-6,
    "T_max": 2000,
    "weight_decay": 1e-6,
    "fold": 0,
    "n_fold": 5,
    "n_accumulate": 1,
    "group_col": 'patient_id',
    "device": device,
}
model_name = "eva02_small_patch14_336.mim_in22k_ft_in1k"

original_root = "../data/original"
data_artifacts = "../data/artifacts"
resized_path = "../external_images_resized"

hash_cache = os.path.join(data_artifacts, "external_derm_hash.parquet")
dedup_cache = os.path.join(data_artifacts, "external_derm_dedup.parquet")
forecast_out = os.path.join(data_artifacts, "old_data_model_forecast_large.parquet")

N_JOBS = mp.cpu_count()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# 1. 讀外部資料、篩選、分類
# ----------------------------------------------------------------------------
def load_external_metadata():
    metadata_df = pd.read_csv("images/metadata.csv", low_memory=False)    # 553019

    # 排除 ISIC 2024 的資料（剩 151960）
    tr_ids = pd.read_csv(os.path.join(original_root, "train-metadata.csv"), usecols=["isic_id"]).isic_id
    metadata_df = metadata_df[~metadata_df.isic_id.isin(tr_ids)]

    # 照論文 "external dermoscopy datasets"，只保留皮膚鏡影像（剩 124961）
    metadata_df = metadata_df[metadata_df.image_type == "dermoscopic"].reset_index(drop=True)

    # 新版 metadata 沒有 diagnosis / benign_malignant，改從 diagnosis_1~5 取最細的診斷
    diagnosis_cols = [f"diagnosis_{i}" for i in range(1, 6)]
    diagnoses = metadata_df[diagnosis_cols].replace(r"^\s*$", pd.NA, regex=True)
    metadata_df["diagnosis"] = diagnoses.iloc[:, ::-1].bfill(axis=1).iloc[:, 0]
    diagnosis = metadata_df["diagnosis"].astype("string").str.strip().str.casefold()

    # pr = preliminary diagnosis，照作者原本的 3 類（保留 BCC -> bkl）
    metadata_df["diagnosis_pr"] = pd.Series(pd.NA, index=metadata_df.index, dtype="string")
    metadata_df.loc[diagnosis.str.contains(
        r"basal cell carcinoma|seborrheic keratosis|solar lentigo|lentigo nos", na=False), "diagnosis_pr"] = "bkl"
    metadata_df.loc[diagnosis.str.contains(r"\bnevus\b", na=False), "diagnosis_pr"] = "nevus"
    metadata_df.loc[diagnosis.str.contains(r"melanoma", na=False), "diagnosis_pr"] = "melanoma"

    # 原本的 benign_malignant == 'benign' 對應到新版的 diagnosis_1 == 'Benign'
    benign_mask = metadata_df["diagnosis_1"].astype("string").str.strip().str.casefold().eq("benign")
    metadata_df.loc[benign_mask & ~metadata_df["diagnosis_pr"].eq("bkl").fillna(False), "diagnosis_pr"] = "nevus"

    metadata_df["path"] = "images/" + metadata_df["isic_id"] + ".jpg"
    return metadata_df


# ----------------------------------------------------------------------------
# 2. 依影像內容 hash 去重複（有快取）
# ----------------------------------------------------------------------------
def get_hash(file_name):
    image_tmp = Image.open(file_name)
    return hashlib.md5(image_tmp.tobytes()).hexdigest()


def get_hash_df(df):
    return pd.DataFrame({
        "path": df.path.values,
        "image_hash": [get_hash(p) for p in df.path],
    })


def deduplicate(metadata_df):
    if os.path.exists(hash_cache):
        hash_df = pd.read_parquet(hash_cache)
        log(f"讀取 hash 快取：{len(hash_df)} 筆")
    else:
        hash_df = pd.DataFrame(columns=["path", "image_hash"])

    todo = metadata_df[~metadata_df.path.isin(hash_df.path)]
    if len(todo):
        log(f"計算 {len(todo)} 張影像的 hash ...")
        new = Parallel(n_jobs=N_JOBS)(
            delayed(get_hash_df)(df) for df in np.array_split(todo, N_JOBS * 2))
        hash_df = pd.concat([hash_df, *new]).reset_index(drop=True)
        hash_df.to_parquet(hash_cache)
        log("hash 完成並存檔")

    metadata_df = metadata_df.merge(hash_df, how="left", on=["path"])
    metadata_df = metadata_df.groupby('image_hash').first().reset_index(drop=True)

    metadata_df["target"] = metadata_df.diagnosis_pr.map({"nevus": 0, "bkl": 1, "melanoma": 2})
    metadata_df = metadata_df[~metadata_df.diagnosis_pr.isna()].reset_index(drop=True)
    metadata_df["target"] = metadata_df["target"].astype(int)
    return metadata_df


# ----------------------------------------------------------------------------
# 3. 縮圖（短邊 > 512 才縮），已存在且可讀的 png 會跳過
# ----------------------------------------------------------------------------
def resize_image(image, resize=512):
    w, h = image.size
    if h < w:
        h_new = resize
        w_new = int(h_new / h * w // 8 * 8)
    else:
        w_new = resize
        h_new = int(w_new / w * h // 8 * 8)
    return image.resize((w_new, h_new))


def is_valid_png(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def resize_images(df, path, size_thr=512):
    for _, row in df.iterrows():
        out = os.path.join(path, row.isic_id + ".png")
        if os.path.exists(out) and is_valid_png(out):
            continue
        img = Image.open(row.path)
        w, h = img.size
        if min(w, h) > size_thr:
            img = resize_image(img, resize=size_thr)
        # 先寫暫存檔再改名，避免中斷時留下寫到一半的 png
        tmp = out + ".tmp"
        img.save(tmp, format="PNG")
        os.replace(tmp, out)


# ----------------------------------------------------------------------------
# 4. 訓練
# ----------------------------------------------------------------------------
def criterion_mc(outputs, targets):
    return nn.CrossEntropyLoss()(outputs, targets)


def get_nth_test_step(epoch):
    return 1


def run_training_pretrain(
        train_loader, valid_loader, model, optimizer, scheduler, device, num_epochs,
        model_folder=None, model_name="", seed=42, tolerance_max=15, criterion=criterion_mc):
    set_seed(seed)
    start = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_epoch_score = -np.inf
    history = defaultdict(list)
    tolerance = 0
    for epoch in range(1, num_epochs + 1):
        test_every_nth_step = get_nth_test_step(epoch)
        if tolerance > tolerance_max:
            log(f"Early stopping at epoch {epoch}")
            break
        gc.collect()
        train_epoch_loss, train_epoch_auroc = train_one_epoch(
            model, optimizer, scheduler,
            dataloader=train_loader, device=device, CONFIG=CONFIG, epoch=epoch,
            criterion=criterion, metric_function=multiclass_auroc, num_classes=3)

        if epoch % test_every_nth_step == 0:
            val_epoch_loss, val_epoch_auroc, val_epoch_custom_metric = valid_one_epoch(
                model, valid_loader, device=device, epoch=epoch, optimizer=optimizer,
                criterion=criterion, use_custom_score=False,
                metric_function=multiclass_auroc, num_classes=3)

            history['Train Loss'].append(train_epoch_loss)
            history['Valid Loss'].append(val_epoch_loss)
            history['Train AUROC'].append(train_epoch_auroc)
            history['Valid AUROC'].append(val_epoch_auroc)
            history['Valid Kaggle metric'].append(val_epoch_custom_metric)
            history['lr'].append(scheduler.get_last_lr()[0])

            if best_epoch_score <= val_epoch_auroc:
                tolerance = 0
                log(f"Epoch {epoch}: Validation AUROC Improved ({best_epoch_score} ---> {val_epoch_auroc})")
                best_epoch_score = val_epoch_auroc
                best_model_wts = copy.deepcopy(model.state_dict())
                if model_folder is not None:
                    torch.save(model.state_dict(), os.path.join(model_folder, model_name))
            else:
                tolerance += 1
                log(f"Epoch {epoch}: Valid AUROC {val_epoch_auroc:.4f}（未改善，tolerance {tolerance}/{tolerance_max}）")

    time_elapsed = time.time() - start
    log('Training complete in {:.0f}h {:.0f}m {:.0f}s'.format(
        time_elapsed // 3600, (time_elapsed % 3600) // 60, (time_elapsed % 3600) % 60))
    log("Best AUROC: {:.4f}".format(best_epoch_score))
    model.load_state_dict(best_model_wts)
    return model, history


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_artifacts, exist_ok=True)
    os.makedirs(resized_path, exist_ok=True)

    # --- 資料準備（有快取就直接讀） ---
    if os.path.exists(dedup_cache):
        metadata_df = pd.read_parquet(dedup_cache)
        log(f"讀取去重複快取：{metadata_df.shape}")
    else:
        metadata_df = load_external_metadata()
        log(f"篩選後：{metadata_df.shape}")
        log(f"\n{metadata_df.diagnosis_pr.value_counts(dropna=False)}")
        metadata_df = deduplicate(metadata_df)
        metadata_df.to_parquet(dedup_cache)
        log(f"去重複並丟掉未分類後：{metadata_df.shape}")
    log(f"\n{metadata_df.diagnosis_pr.value_counts()}")

    log("縮圖中（已存在的會跳過）...")
    Parallel(n_jobs=N_JOBS)(delayed(resize_images)(df, resized_path)
                            for df in np.array_split(metadata_df, N_JOBS * 2))

    metadata_df['path'] = resized_path + '/' + metadata_df['isic_id'] + '.png'
    metadata_df = metadata_df[metadata_df['path'].apply(os.path.exists)].reset_index(drop=True)
    log(f"最終訓練資料：{metadata_df.shape}")

    # --- Dataset / DataLoader ---
    data_transforms = get_augmentations(CONFIG)
    train_pretrain_df, val_pretrain_df = train_test_split(
        metadata_df, test_size=0.2, shuffle=True, stratify=metadata_df.target, random_state=CONFIG['seed'])

    train_dataset = ISICDatasetSamplerMulticlass(
        train_pretrain_df, transforms=data_transforms["train"], process_target=True, n_classes=3)
    valid_dataset = ISICDatasetSimple(
        val_pretrain_df, transforms=data_transforms["valid"], process_target=True, n_classes=3)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['train_batch_size'],
                              num_workers=10, shuffle=True, pin_memory=True, drop_last=True)
    valid_loader = DataLoader(valid_dataset, batch_size=CONFIG['valid_batch_size'],
                              num_workers=10, shuffle=False, pin_memory=True)

    # --- 模型與訓練 ---
    model = setup_model(model_name, num_classes=3, device=device)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'],
                           weight_decay=CONFIG['weight_decay'])
    scheduler = fetch_scheduler(optimizer, CONFIG)

    # model_folder 有設定：每次 val AUROC 進步就存一次 checkpoint，中途被砍也還有最佳權重
    model, history = run_training_pretrain(
        train_loader, valid_loader, model, optimizer, scheduler,
        device=device, num_epochs=CONFIG['epochs'], criterion=criterion_mc,
        model_folder=model_dir, model_name=str_model_name, seed=CONFIG['seed'])

    torch.save(model.state_dict(), os.path.join(model_dir, str_model_name))
    pd.DataFrame(history).to_csv(os.path.join(model_dir, str_model_name + "_history.csv"), index=False)
    log("模型已存檔")

    # --- 對 ISIC 2024 train 全部影像輸出 3 類機率 ---
    df_train = pd.read_csv(os.path.join(original_root, "train-metadata.csv"), low_memory=False)
    df_train["path"] = original_root + '/train-image/image/' + df_train['isic_id'] + ".jpg"

    df_train_dataset = ISICDatasetSimple(df_train, transforms=data_transforms["valid"], process_target=True, n_classes=3)
    df_train_loader = DataLoader(df_train_dataset, batch_size=CONFIG['valid_batch_size'],
                                 num_workers=5, shuffle=False, pin_memory=True)

    def criterion_bce(outputs, targets):
        return nn.BCELoss()(outputs, targets)

    _, _, _, tmp_predictions_all, _ = valid_one_epoch(
        model, df_train_loader, device=device, epoch=1, optimizer=optimizer,
        criterion=criterion_bce, use_custom_score=False,
        metric_function=multiclass_auroc, num_classes=3, return_preds=True)

    df_train['old_set_0'] = tmp_predictions_all[:, 0]
    df_train['old_set_1'] = tmp_predictions_all[:, 1]
    df_train['old_set_2'] = tmp_predictions_all[:, 2]
    df_train[['isic_id', 'old_set_0', 'old_set_1', 'old_set_2']].to_parquet(forecast_out)
    log(f"預測結果已存到 {forecast_out}")


if __name__ == "__main__":
    main()
