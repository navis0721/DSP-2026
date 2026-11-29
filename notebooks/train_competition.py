"""
ISIC 2024 競賽資料 5-fold 訓練（EVA02 / EdgeNeXt），輸出 OOF 預測分數與影像 latent embedding。
由 NN-competition-train.ipynb 整理而來，適合放在 tmux 背景執行。

用法（一定要在 notebooks/ 目錄下執行，程式用相對路徑）：

    cd /mnt/nas/users/lyx/isic-2024/notebooks
    python -u train_competition.py --models EVA EDGENEXT 2>&1 | tee train_competition.log   # 依序跑兩個（預設）
    python -u train_competition.py --models EVA      2>&1 | tee train_eva.log               # 只跑一個

GPU 用量（RTX 3090 24GB 實測峰值）：EVA ≈ 8.4GB、EdgeNeXt ≈ 5.6GB。
兩個可以同時開兩個 process 跑（各自一個 tmux 視窗、各自 --models），
但如果 pretrain_old_data.py 也在訓練（≈ 8.4GB），三個加起來會太接近 24GB，建議依序跑。

輸出：
  ../models/oof_{eva|edgenext}_base/model__{fold}        各 fold 模型權重
  ../models/oof_{eva|edgenext}_base/latents_*.npy         latent embedding 與對應 isic_id
  ../data/artifacts/oof_forecasts_{eva|edgenext}_base.parquet   OOF 預測

中斷後重跑：已經存好 model__{fold} 的 fold 會直接載入權重，不重新訓練。
"""
import sys, os, time, argparse, warnings

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torcheval.metrics.functional import binary_auroc
from sklearn.model_selection import StratifiedGroupKFold

sys.path.append('../src')
from utils import set_seed, print_trainable_parameters
from training import fetch_scheduler, valid_one_epoch, run_training
from models import ISICModel, ISICModelEdgnet, setup_model
from datasets import ISICDatasetSimple, prepare_loaders
from augmentations import get_augmentations

warnings.filterwarnings("ignore", category=FutureWarning)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
original_root = "../data/original"
data_artifacts = "../data/artifacts"

MODEL_SPECS = {
    "EVA": dict(model_name="eva02_small_patch14_336.mim_in22k_ft_in1k", img_size=336, seed=42, model_maker=ISICModel),
    "EDGENEXT": dict(model_name="edgenext_base.in21k_ft_in1k", img_size=256, seed=1997, model_maker=ISICModelEdgnet),
}


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def make_config(spec):
    return {
        "seed": spec["seed"],
        "epochs": 500,
        "img_size": spec["img_size"],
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


def criterion(outputs, targets):
    return nn.BCELoss()(outputs, targets)


def extract_latents(model, df, CONFIG, data_transforms):
    """回傳 df 每張影像的 pre-logits embedding（float32, shape = [len(df), dim]）。"""
    dataset = ISICDatasetSimple(df, transforms=data_transforms["valid"])
    loader = DataLoader(dataset, batch_size=CONFIG["valid_batch_size"], shuffle=False,
                        num_workers=10, pin_memory=True)
    out = None
    offset = 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(CONFIG["device"], dtype=torch.float)
            features = model.model.forward_features(images)
            latent = model.model.forward_head(features, pre_logits=True).float().cpu().numpy()
            if out is None:
                out = np.empty((len(dataset), latent.shape[1]), dtype=np.float32)
            out[offset:offset + len(latent)] = latent
            offset += len(latent)
    if out is None or offset != len(dataset):
        raise RuntimeError("Latent extraction did not process every image.")
    return out


def train_one_model(MODEL_NAME, df_train, latent_mode, drop_path_rate=0, drop_rate=0):
    spec = MODEL_SPECS[MODEL_NAME]
    CONFIG = make_config(spec)
    model_name = spec["model_name"]
    model_maker = spec["model_maker"]
    data_transforms = get_augmentations(CONFIG)

    models_folder = f"../models/oof_{MODEL_NAME.lower()}_base"
    os.makedirs(models_folder, exist_ok=True)
    log(f"===== {MODEL_NAME}: {model_name}, img_size={CONFIG['img_size']}, seed={CONFIG['seed']} → {models_folder}")

    tsp = StratifiedGroupKFold(5, shuffle=True, random_state=CONFIG['seed'])
    results_list = []
    fold_df_valid_list = []
    oof_latents = None  # latent_mode == "oof" 時使用

    for fold_n, (train_index, val_index) in enumerate(
            tsp.split(df_train, y=df_train.target, groups=df_train[CONFIG["group_col"]])):
        fold_df_train = df_train.iloc[train_index].reset_index(drop=True)
        fold_df_valid = df_train.iloc[val_index].reset_index(drop=True)
        set_seed(CONFIG['seed'])
        model = setup_model(model_name, drop_path_rate=drop_path_rate, drop_rate=drop_rate, model_maker=model_maker)
        print_trainable_parameters(model)

        train_loader, valid_loader = prepare_loaders(fold_df_train, fold_df_valid, CONFIG, data_transforms)
        optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
        scheduler = fetch_scheduler(optimizer, CONFIG)

        model_path = os.path.join(models_folder, f"model__{fold_n}")
        if os.path.exists(model_path):
            log(f"[{MODEL_NAME}] fold {fold_n}: 找到已訓練的權重，直接載入（跳過訓練）")
            model.load_state_dict(torch.load(model_path, map_location=device))
        else:
            log(f"[{MODEL_NAME}] fold {fold_n}: 開始訓練（train {len(fold_df_train)}, valid {len(fold_df_valid)}）")
            model, history = run_training(
                train_loader, valid_loader, model, optimizer, scheduler,
                device=CONFIG['device'], num_epochs=CONFIG['epochs'], CONFIG=CONFIG,
                tolerance_max=20, test_every_nth_step=lambda x: 5, seed=CONFIG['seed'])
            torch.save(model.state_dict(), model_path)
            pd.DataFrame(history).to_csv(os.path.join(models_folder, f"history__{fold_n}.csv"), index=False)
            results_list.append(np.max(history['Valid Kaggle metric']))
            log(f"[{MODEL_NAME}] fold {fold_n}: best Kaggle metric {results_list[-1]:.4f}，權重已存檔")

        _, _, val_custom_metric, tmp_predictions_all, tmp_targets_all = valid_one_epoch(
            model, valid_loader, device=CONFIG['device'], epoch=1, optimizer=optimizer,
            criterion=criterion, use_custom_score=True, metric_function=binary_auroc,
            num_classes=1, return_preds=True)
        log(f"[{MODEL_NAME}] fold {fold_n}: OOF Kaggle metric {val_custom_metric:.4f}")

        fold_df_valid['tmp_targets_all'] = tmp_targets_all
        fold_df_valid['tmp_predictions_all'] = tmp_predictions_all
        fold_df_valid['fold_n'] = fold_n
        fold_df_valid_list.append(fold_df_valid)

        if latent_mode == "oof":
            # 每張圖只用「沒看過它」的 fold 模型抽 latent
            lat = extract_latents(model, fold_df_valid, CONFIG, data_transforms)
            if oof_latents is None:
                oof_latents = np.zeros((len(df_train), lat.shape[1]), dtype=np.float32)
            oof_latents[val_index] = lat
            log(f"[{MODEL_NAME}] fold {fold_n}: OOF latent 完成 {lat.shape}")

        del optimizer, scheduler, train_loader, valid_loader
        if fold_n < 4:
            del model
        torch.cuda.empty_cache()

    # ---- latent 存檔 ----
    ids = df_train["isic_id"].astype(str).to_numpy()
    if latent_mode == "last_fold":
        # 與原 notebook 相同：用最後一個 fold 的模型抽所有影像，讓所有 embedding 在同一空間
        latents = extract_latents(model, df_train, CONFIG, data_transforms)
        latent_path = os.path.join(models_folder, f"latents_fold_{fold_n}.npy")
        ids_path = os.path.join(models_folder, f"latent_isic_ids_fold_{fold_n}.npy")
    else:
        latents = oof_latents
        latent_path = os.path.join(models_folder, "latents_oof.npy")
        ids_path = os.path.join(models_folder, "latent_isic_ids_oof.npy")
    np.save(latent_path, latents)
    np.save(ids_path, ids)
    log(f"[{MODEL_NAME}] latent {latents.shape} 已存到 {latent_path}，ID 存到 {ids_path}")

    oof_forecasts = pd.concat(fold_df_valid_list).reset_index(drop=True)
    out = os.path.join(data_artifacts, f"oof_forecasts_{MODEL_NAME.lower()}_base.parquet")
    oof_forecasts.to_parquet(out)
    log(f"[{MODEL_NAME}] OOF 預測已存到 {out}；各 fold best metric: {results_list}")

    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["EVA", "EDGENEXT"], choices=list(MODEL_SPECS),
                        help="要訓練的模型，多個會依序執行")
    parser.add_argument("--latent-mode", default="last_fold", choices=["last_fold", "oof"],
                        help="last_fold：與原 notebook 相同，用最後一個 fold 模型抽全部影像；"
                             "oof：每張影像用沒訓練過它的 fold 模型抽")
    args = parser.parse_args()

    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    os.makedirs(data_artifacts, exist_ok=True)

    df_train = pd.read_csv(os.path.join(original_root, "train-metadata.csv"), low_memory=False)
    df_train["path"] = original_root + '/train-image/image/' + df_train['isic_id'] + ".jpg"
    pos = df_train['target'].sum()
    log(f"train: {len(df_train)} 筆，positive {pos}，negative {len(df_train) - pos}")

    for MODEL_NAME in args.models:
        train_one_model(MODEL_NAME, df_train, args.latent_mode)

    log("全部完成")


if __name__ == "__main__":
    main()
