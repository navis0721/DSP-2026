"""
用 MILK10k（ISIC 2025 challenge 訓練集，5,240 病灶 × 臨床近拍＋皮膚鏡）訓練 EVA02-small 11 類分類器，
再對 ISIC 2024 train 全部影像輸出 11 類機率，給 GBDT 當外部特徵。

模型完全沒看過 ISIC 2024，所以輸出的特徵不需要 OOF；ISIC 2024 的預測是 5 個 fold 模型的平均。

資料（已下載解壓）：
  ../data/external/milk10k/MILK10k_Training_Metadata.csv      lesion_id, image_type, isic_id, ..., MONET_*
  ../data/external/milk10k/MILK10k_Training_GroundTruth.csv   lesion_id + 11 類 one-hot
  ../data/external/milk10k/MILK10k_Training_Input/{lesion_id}/{isic_id}.jpg
  下載來源：https://isic-archive.s3.amazonaws.com/challenges/milk10k/

用法（一定要在 notebooks/ 目錄下執行，程式用相對路徑）：

    cd /mnt/nas/users/lyx/isic-2024/notebooks
    conda activate DL
    python -u train_milk10k.py --smoke 2>&1 | tee train_milk10k_smoke.log             # 冒煙測試（幾分鐘）
    python -u train_milk10k.py 2>&1 | tee train_milk10k.log                           # 正式：5-fold + ISIC 2024 推論
    python -u train_milk10k.py --modality clinical --tag clin 2>&1 | tee train_milk10k_clin.log   # 只用臨床近拍

輸出（{tag} 預設 "both"）：
  ../models/milk10k_eva_{tag}/model__{fold}                     各 fold 權重（已存在就載入、跳過訓練）
  ../models/milk10k_eva_{tag}/history__{fold}.csv               每個 epoch 的指標
  ../data/artifacts/milk10k_eva_{tag}_oof.parquet               MILK10k 影像的 OOF 機率（用來檢查模型）
  ../data/artifacts/milk10k_eva_{tag}_cv_summary.csv            每 fold 指標
  ../data/artifacts/milk10k_eva_{tag}_isic2024.parquet          ISIC 2024 401,059 張影像的特徵（列順序 = train-metadata.csv）
      milk_{cls}        11 類機率（5 fold 平均）
      milk_g_{group}    合併組：mel / bcc / scc（SCCKA+AKIEC）/ mal_other / benign
      milk_malig        MEL+BCC+SCCKA+MAL_OTH
      milk_malig_ak     milk_malig + AKIEC
  病人內 z-score / rank 留給 GBDT 的特徵工程做，和 edgenext_score 相同。

設計重點：
  - 影像以「病灶」為單位分 fold（同一病灶的兩張圖一定在同一 fold），依診斷分層。
  - TBP 模擬增強：隨機裁切 → 縮到 96–160px 再放大 → JPEG 壓縮、模糊、色偏，
    讓 600×450 的 MILK10k 影像接近 ISIC 2024 約 110–160px 的 3D TBP 裁切圖。
  - 驗證時同時算「乾淨」和「TBP 退化（縮到 128px）」兩種版本；選 epoch 依退化版的 macro AUC，
    因為它比較接近 ISIC 2024 推論時的情況。
  - 類別不平衡（BCC 佔 48%、MAL_OTH 只有 9 例）：CE 加 1/sqrt(freq) 權重 + label smoothing。
"""
import os, sys, time, math, argparse, random, warnings

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
cv2.setNumThreads(0)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MILK_ROOT = "../data/external/milk10k"
ISIC_ROOT = "../data/original"
ARTIFACTS = "../data/artifacts"
MODEL_NAME = "eva02_small_patch14_336.mim_in22k_ft_in1k"
CLASSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]
MALIGNANT = ["BCC", "MAL_OTH", "MEL", "SCCKA"]
GROUPS = {
    "mel": ["MEL"],
    "bcc": ["BCC"],
    "scc": ["SCCKA", "AKIEC"],
    "mal_other": ["MAL_OTH"],
    "benign": ["BEN_OTH", "BKL", "DF", "INF", "NV", "VASC"],
}
MEAN, STD = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)  # 與既有 EVA 訓練相同（CLIP 統計量）


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- 資料
def load_milk(modality):
    meta = pd.read_csv(os.path.join(MILK_ROOT, "MILK10k_Training_Metadata.csv"))
    gt = pd.read_csv(os.path.join(MILK_ROOT, "MILK10k_Training_GroundTruth.csv"))
    assert list(gt.columns[1:]) == CLASSES, gt.columns
    assert (gt[CLASSES].sum(1) == 1).all(), "ground truth 應為 one-hot"
    gt["label"] = gt[CLASSES].to_numpy().argmax(1)
    df = meta.merge(gt[["lesion_id", "label"]], on="lesion_id", how="inner", validate="many_to_one")
    df["path"] = MILK_ROOT + "/MILK10k_Training_Input/" + df["lesion_id"] + "/" + df["isic_id"] + ".jpg"
    df["modality"] = df["image_type"].map({"clinical: close-up": "clinical", "dermoscopic": "dermoscopic"})
    assert df["modality"].notna().all(), df["image_type"].unique()
    if modality != "both":
        df = df[df["modality"] == modality]
    missing = [p for p in df["path"] if not os.path.exists(p)]
    assert not missing, f"找不到 {len(missing)} 張影像，例如 {missing[:3]}"
    return df.reset_index(drop=True)


def _tbp_degrade(img, lo, hi, **kwargs):
    """縮到邊長 lo–hi px 再放大回原尺寸，模擬 3D TBP 裁切圖的低解析度。"""
    h, w = img.shape[:2]
    s = random.randint(lo, hi)
    scale = s / max(h, w)
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def get_transforms(img_size):
    norm = [A.Normalize(mean=MEAN, std=STD, max_pixel_value=255.0), ToTensorV2()]
    train = A.Compose([
        # 原圖 600×450，先裁出接近正方形、以病灶為主的區域（TBP 裁切是 15mm 正方形視野）
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.35, 1.0), ratio=(0.8, 1.25)),
        A.Lambda(image=lambda im, **kw: _tbp_degrade(im, 96, 160), p=0.8),
        A.ImageCompression(quality_range=(50, 95), p=0.5),
        A.Transpose(p=0.5), A.VerticalFlip(p=0.5), A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=30, border_mode=cv2.BORDER_REFLECT_101, p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.75),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=25, val_shift_limit=15, p=0.6),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5), A.GaussNoise(var_limit=(5.0, 30.0))], p=0.5),
        A.CoarseDropout(max_holes=1, max_height=int(img_size * 0.3), max_width=int(img_size * 0.3), p=0.3),
        *norm,
    ])
    # MILK10k 驗證：與 ISIC 2024 推論同樣的縮放路徑，只差有沒有先退化
    valid_clean = A.Compose([A.Resize(img_size, img_size), *norm])
    valid_tbp = A.Compose([A.Lambda(image=lambda im, **kw: _tbp_degrade(im, 128, 128)),
                           A.Resize(img_size, img_size), *norm])
    return train, valid_clean, valid_tbp


class ImageDataset(Dataset):
    def __init__(self, paths, labels=None, transform=None):
        self.paths, self.labels, self.transform = list(paths), labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.imread(self.paths[i])
        if img is None:
            raise FileNotFoundError(self.paths[i])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(image=img)["image"]
        y = -1 if self.labels is None else int(self.labels[i])
        return img, y


def loader(paths, labels, transform, bs, shuffle, workers, drop_last=False):
    return DataLoader(ImageDataset(paths, labels, transform), batch_size=bs, shuffle=shuffle,
                      num_workers=workers, pin_memory=True, drop_last=drop_last,
                      persistent_workers=False)


# ---------------------------------------------------------------- 模型與訓練
def make_model(img_size, pretrained=True, drop_path=0.1):
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=len(CLASSES),
                             img_size=img_size, drop_path_rate=drop_path).to(DEVICE)


@torch.inference_mode()
def predict(model, dl, tta=False):
    model.eval()
    out = []
    for x, _ in dl:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            logits = model(x)
            if tta:
                logits = (logits + model(torch.flip(x, dims=[3]))) / 2
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out)


def metrics(prob, y, prefix):
    mal_idx = [CLASSES.index(c) for c in MALIGNANT]
    y_mal = np.isin(y, mal_idx).astype(int)
    present = [k for k in range(len(CLASSES)) if 0 < (y == k).sum() < len(y)]
    return {
        f"{prefix}macro_auc": float(np.mean([roc_auc_score(y == k, prob[:, k]) for k in present])),
        f"{prefix}bal_acc": float(balanced_accuracy_score(y, prob.argmax(1))),
        f"{prefix}malig_auc": float(roc_auc_score(y_mal, prob[:, mal_idx].sum(1))),
        f"{prefix}mel_auc": float(roc_auc_score(y == CLASSES.index("MEL"), prob[:, CLASSES.index("MEL")])),
    }


def evaluate(model, va, tfs, args):
    _, t_clean, t_tbp = tfs
    res, probs = {}, {}
    for name, t in [("clean", t_clean), ("tbp", t_tbp)]:
        p = predict(model, loader(va.path, va.label, t, args.valid_bs, False, args.workers))
        probs[name] = p
        res.update(metrics(p, va.label.to_numpy(), f"{name}_"))
        clin = (va.modality == "clinical").to_numpy()
        if 0 < clin.sum() < len(va):  # 兩種影像都有時，另外報臨床近拍（最接近 TBP 的 domain）
            res.update(metrics(p[clin], va.label.to_numpy()[clin], f"{name}_clin_"))
    return res, probs


def train_fold(fold, tr, va, args, tfs, class_w, out_dir):
    path = os.path.join(out_dir, f"model__{fold}")
    model = make_model(args.img_size)
    if os.path.exists(path):
        log(f"fold {fold}: 找到已訓練的權重，直接載入（跳過訓練）")
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        return model

    set_seed(args.seed + fold)
    dl = loader(tr.path, tr.label, tfs[0], args.batch_size, True, args.workers, drop_last=True)
    steps_per_epoch = len(dl) if not args.smoke else min(len(dl), 10)
    total = steps_per_epoch * args.epochs
    warm = steps_per_epoch  # 1 epoch warmup
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=args.label_smoothing)

    best, best_state, history, patience = -1.0, None, [], 0
    for ep in range(args.epochs):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for step, (x, y) in enumerate(dl):
            if step >= steps_per_epoch:
                break
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run_loss += loss.item() * len(y); n += len(y)
        res, _ = evaluate(model, va, tfs, args)
        res.update(epoch=ep, train_loss=run_loss / max(n, 1), sec=time.time() - t0)
        history.append(res)
        score = res["tbp_macro_auc"]
        log(f"fold {fold} ep {ep:2d} loss {res['train_loss']:.4f} | "
            f"clean macroAUC {res['clean_macro_auc']:.4f} malig {res['clean_malig_auc']:.4f} | "
            f"tbp macroAUC {score:.4f} malig {res['tbp_malig_auc']:.4f} balacc {res['tbp_bal_acc']:.3f} "
            f"| {res['sec']:.0f}s")
        if score > best:
            best, patience = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                log(f"fold {fold}: early stop（{args.patience} 個 epoch 沒進步）")
                break

    model.load_state_dict(best_state)
    if not args.smoke:
        torch.save(best_state, path)
    pd.DataFrame(history).to_csv(os.path.join(out_dir, f"history__{fold}.csv"), index=False)
    best_ep = max(history, key=lambda r: r["tbp_macro_auc"])["epoch"]
    log(f"fold {fold}: best tbp macroAUC {best:.4f}（epoch {best_ep}）")
    return model


def to_features(prob):
    f = pd.DataFrame(prob, columns=[f"milk_{c.lower()}" for c in CLASSES])
    for g, cs in GROUPS.items():
        f[f"milk_g_{g}"] = prob[:, [CLASSES.index(c) for c in cs]].sum(1)
    f["milk_malig"] = prob[:, [CLASSES.index(c) for c in MALIGNANT]].sum(1)
    f["milk_malig_ak"] = f["milk_malig"] + prob[:, CLASSES.index("AKIEC")]
    return f.astype(np.float32)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", default="both", choices=["both", "clinical", "dermoscopic"],
                    help="訓練用哪種影像；both = 兩張都當獨立樣本")
    ap.add_argument("--tag", default=None, help="輸出檔名標籤，預設 = modality")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--valid-bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--n-fold", type=int, default=5)
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="只跑這些 fold（預設全部）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tta", action="store_true", help="ISIC 2024 推論加水平翻轉 TTA")
    ap.add_argument("--skip-isic", action="store_true", help="只做 MILK10k CV，不推論 ISIC 2024")
    ap.add_argument("--smoke", action="store_true", help="冒煙測試：1 fold、2 epoch、每 epoch 10 步、ISIC 只推 2,000 張，不存權重")
    args = ap.parse_args()
    tag = args.tag or args.modality
    if args.smoke:
        args.epochs, args.folds, tag = 2, [0], tag + "_smoke"

    out_dir = f"../models/milk10k_eva_{tag}"
    os.makedirs(out_dir, exist_ok=True); os.makedirs(ARTIFACTS, exist_ok=True)
    log(f"device {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else "")
        + f" | {MODEL_NAME} @ {args.img_size}px | tag={tag}")

    df = load_milk(args.modality)
    counts = np.bincount(df.label, minlength=len(CLASSES))
    log(f"MILK10k: {len(df)} 張影像 / {df.lesion_id.nunique()} 病灶 | "
        + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts)))
    class_w = torch.tensor(1 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
    class_w = (class_w / (class_w * torch.tensor(counts / counts.sum(), dtype=torch.float32)).sum()).to(DEVICE)

    tfs = get_transforms(args.img_size)
    skf = StratifiedGroupKFold(args.n_fold, shuffle=True, random_state=args.seed)
    folds = args.folds if args.folds is not None else list(range(args.n_fold))

    isic = None
    if not args.skip_isic:
        isic = pd.read_csv(os.path.join(ISIC_ROOT, "train-metadata.csv"), usecols=["isic_id"], low_memory=False)
        if args.smoke:
            isic = isic.iloc[:2000]
        isic["path"] = ISIC_ROOT + "/train-image/image/" + isic["isic_id"] + ".jpg"
        isic_tf = A.Compose([A.Resize(args.img_size, args.img_size), A.Normalize(mean=MEAN, std=STD), ToTensorV2()])
        isic_prob = np.zeros((len(isic), len(CLASSES)), dtype=np.float64)

    oof = np.full((len(df), len(CLASSES)), np.nan, dtype=np.float32)
    oof_tbp = oof.copy()
    summary = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, df.label, groups=df.lesion_id)):
        if fold not in folds:
            continue
        tr, va = df.iloc[tr_idx].reset_index(drop=True), df.iloc[va_idx].reset_index(drop=True)
        assert not set(tr.lesion_id) & set(va.lesion_id)
        log(f"===== fold {fold}: train {len(tr)}（{tr.lesion_id.nunique()} 病灶）, valid {len(va)}")
        model = train_fold(fold, tr, va, args, tfs, class_w, out_dir)

        res, probs = evaluate(model, va, tfs, args)
        res["fold"] = fold
        summary.append(res)
        oof[va_idx], oof_tbp[va_idx] = probs["clean"], probs["tbp"]

        if isic is not None:
            t0 = time.time()
            p = predict(model, loader(isic.path, None, isic_tf, args.valid_bs * 2, False, args.workers), tta=args.tta)
            isic_prob += p / len(folds)
            log(f"fold {fold}: ISIC 2024 推論 {len(isic)} 張完成（{time.time() - t0:.0f}s），"
                f"平均 malig 機率 {p[:, [CLASSES.index(c) for c in MALIGNANT]].sum(1).mean():.4f}")
        del model
        torch.cuda.empty_cache()

    # ---- MILK10k OOF 與 CV 摘要
    summ = pd.DataFrame(summary)
    log("CV 摘要（平均）：\n" + summ.drop(columns="fold").mean().round(4).to_string())
    if not args.smoke:
        summ.to_csv(os.path.join(ARTIFACTS, f"milk10k_eva_{tag}_cv_summary.csv"), index=False)
        o = df[["lesion_id", "isic_id", "modality", "label"]].copy()
        o["label_name"] = [CLASSES[i] for i in o.label]
        o = pd.concat([o, pd.DataFrame(oof, columns=[f"p_{c}" for c in CLASSES]),
                       pd.DataFrame(oof_tbp, columns=[f"ptbp_{c}" for c in CLASSES])], axis=1)
        o.to_parquet(os.path.join(ARTIFACTS, f"milk10k_eva_{tag}_oof.parquet"), index=False)

    # ---- ISIC 2024 特徵
    if isic is not None:
        feats = pd.concat([isic[["isic_id"]].reset_index(drop=True), to_features(isic_prob)], axis=1)
        out = os.path.join(ARTIFACTS, f"milk10k_eva_{tag}_isic2024.parquet")
        if args.smoke:
            log("ISIC 2024 特徵（smoke，不存檔）：\n" + feats.describe().T[["mean", "std", "min", "max"]].round(4).to_string())
        else:
            if len(folds) != args.n_fold:
                log(f"注意：只用了 fold {folds} 的模型平均")
            feats.to_parquet(out, index=False)
            log(f"ISIC 2024 特徵 {feats.shape} 已存到 {out}")
    log("全部完成")


if __name__ == "__main__":
    main()
