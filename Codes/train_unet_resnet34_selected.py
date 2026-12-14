from pathlib import Path
import json
import random

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


DATA_ROOT = Path(r"data/Selected")
MANIFEST = DATA_ROOT / "metadata" / "dataset_manifest.csv"

RESULTS_DIR = Path(r"Results/ResNet34_Selected276")
MODEL_DIR = Path(r"Models/ResNet34_Selected276")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_FILE = RESULTS_DIR / "dataset_split.csv"
BEST_MODEL = MODEL_DIR / "best_unet_resnet34_selected276.pth"

SEED = 42
IMAGE_SIZE = 512
NUM_CLASSES = 3
CLASS_NAMES = ["Coral", "BrownAlgae", "Sand"]
IGNORE_INDEX = 255

BATCH_SIZE = 4
EPOCHS = 80
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
EARLY_STOPPING = 15
AMP = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = AMP and DEVICE.type == "cuda"


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_split(df):
    rng = np.random.default_rng(SEED)
    parts = []

    for zone, group in df.groupby("zone"):
        idx = np.arange(len(group))
        rng.shuffle(idx)

        n = len(group)
        n_val = round(n * 0.10)
        n_test = round(n * 0.10)

        split = np.array(["train"] * n, dtype=object)
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_val]] = "val"

        g = group.copy()
        g["split"] = split
        parts.append(g)

    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["split", "zone", "sample_id"]).reset_index(drop=True)
    out.to_csv(SPLIT_FILE, index=False)
    return out


def load_split():
    df = pd.read_csv(MANIFEST)

    if len(df) != 276:
        raise RuntimeError(f"Expected 276 samples, found {len(df)}")

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Original fixed split is required: {SPLIT_FILE}")
    fixed = pd.read_csv(SPLIT_FILE)
    if len(fixed) != 276 or fixed["sample_id"].nunique() != 276 or set(fixed["sample_id"]) != set(df["sample_id"]):
        raise RuntimeError("Original split does not match the dataset manifest")
    df = fixed

    print("\nDataset split")
    print(df["split"].value_counts().reindex(["train", "val", "test"]))
    print("\nZone distribution")
    print(pd.crosstab(df["zone"], df["split"]))

    return df


class CoralDataset(Dataset):
    def __init__(self, df, training=False):
        self.df = df.reset_index(drop=True)
        self.training = training
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def augment(self, image, mask):
        if random.random() < 0.5:
            image = np.fliplr(image)
            mask = np.fliplr(mask)

        if random.random() < 0.5:
            image = np.flipud(image)
            mask = np.flipud(mask)

        k = random.randint(0, 3)
        if k:
            image = np.rot90(image, k)
            mask = np.rot90(mask, k)

        return image.copy(), mask.copy()

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = cv2.imread(row["image"], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read {row['image']}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(row["semantic_mask"], cv2.IMREAD_UNCHANGED)

        if mask is None:
            raise RuntimeError(f"Could not read {row['semantic_mask']}")

        if image.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            image = cv2.resize(
                image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
            )

        if mask.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            mask = cv2.resize(
                mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST
            )

        if self.training:
            image, mask = self.augment(image, mask)

        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()
        mask = torch.from_numpy(mask.astype(np.int64))

        return image, mask, row["sample_id"]


class DiceLoss(nn.Module):
    def __init__(self, ignore_index=255, eps=1e-6):
        super().__init__()
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, logits, target):
        probs = torch.softmax(logits, dim=1)
        valid = target != self.ignore_index

        safe_target = target.clone()
        safe_target[~valid] = 0

        one_hot = torch.nn.functional.one_hot(
            safe_target, NUM_CLASSES
        ).permute(0, 3, 1, 2).float()

        valid = valid.unsqueeze(1)
        probs = probs * valid
        one_hot = one_hot * valid

        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        denominator = probs.sum(dims) + one_hot.sum(dims)

        dice = (2 * intersection + self.eps) / (denominator + self.eps)
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        self.dice = DiceLoss(IGNORE_INDEX)

    def forward(self, logits, target):
        return 0.5 * self.ce(logits, target) + 0.5 * self.dice(logits, target)


def update_confusion(confusion, pred, target):
    valid = target != IGNORE_INDEX
    pred = pred[valid].reshape(-1)
    target = target[valid].reshape(-1)

    values = NUM_CLASSES * target + pred
    bins = torch.bincount(values, minlength=NUM_CLASSES ** 2)
    confusion += bins.reshape(NUM_CLASSES, NUM_CLASSES).cpu().numpy()


def metrics_from_confusion(cm):
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    iou = tp / np.maximum(tp + fp + fn, 1)
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    accuracy = tp.sum() / max(cm.sum(), 1)

    return {
        "accuracy": float(accuracy),
        "mIoU": float(iou.mean()),
        "mDice": float(dice.mean()),
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
    }


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    bar = tqdm(loader, leave=False)

    for images, masks, _ in bar:
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=AMP,
            ):
                logits = model(images)
                loss = criterion(logits, masks)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * images.size(0)
        pred = logits.argmax(dim=1)
        update_confusion(confusion, pred, masks)

        bar.set_postfix(loss=f"{loss.item():.4f}")

    metrics = metrics_from_confusion(confusion)
    metrics["loss"] = total_loss / len(loader.dataset)

    return metrics, confusion


@torch.no_grad()
def evaluate_test(model, loader):
    model.eval()
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for images, masks, _ in tqdm(loader, desc="Testing"):
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=AMP,
        ):
            logits = model(images)

        update_confusion(confusion, logits.argmax(1), masks)

    return metrics_from_confusion(confusion), confusion


def save_test_results(metrics, cm):
    overall = pd.DataFrame([{
        "model": "U-Net--ResNet34",
        "pixel_accuracy": metrics["accuracy"],
        "mIoU": metrics["mIoU"],
        "mDice": metrics["mDice"],
    }])
    overall.to_csv(RESULTS_DIR / "test_overall_metrics.csv", index=False)

    rows = []
    for i, name in enumerate(CLASS_NAMES):
        rows.append({
            "class": name,
            "IoU": metrics["iou"][i],
            "Dice": metrics["dice"][i],
            "Precision": metrics["precision"][i],
            "Recall": metrics["recall"][i],
            "pixels": int(cm[i].sum()),
        })
    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "test_class_metrics.csv", index=False
    )

    pd.DataFrame(
        cm,
        index=[f"True_{x}" for x in CLASS_NAMES],
        columns=[f"Pred_{x}" for x in CLASS_NAMES],
    ).to_csv(RESULTS_DIR / "test_confusion_matrix.csv")


def main():
    seed_everything(SEED)

    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"GPU memory: {props.total_memory / 1024 ** 3:.1f} GB")

    df = load_split()

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    train_loader = DataLoader(
        CoralDataset(train_df, training=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    val_loader = DataLoader(
        CoralDataset(val_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    test_loader = DataLoader(
        CoralDataset(test_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=NUM_CLASSES,
    ).to(DEVICE)

    criterion = CombinedLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)

    history = []
    best_miou = -1.0
    patience = 0

    print("\nTraining U-Net--ResNet34")

    for epoch in range(1, EPOCHS + 1):
        train_m, _ = run_epoch(
            model, train_loader, criterion, optimizer, scaler
        )
        val_m, _ = run_epoch(model, val_loader, criterion)
        scheduler.step(val_m["mIoU"])

        lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_m["loss"],
            "train_accuracy": train_m["accuracy"],
            "train_mIoU": train_m["mIoU"],
            "train_mDice": train_m["mDice"],
            "val_loss": val_m["loss"],
            "val_accuracy": val_m["accuracy"],
            "val_mIoU": val_m["mIoU"],
            "val_mDice": val_m["mDice"],
            "lr": lr,
        })
        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "training_history.csv", index=False
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss {train_m['loss']:.4f} mIoU {train_m['mIoU']:.4f} | "
            f"Val loss {val_m['loss']:.4f} mIoU {val_m['mIoU']:.4f} "
            f"mDice {val_m['mDice']:.4f} | LR {lr:.2e}"
        )

        if val_m["mIoU"] > best_miou:
            best_miou = val_m["mIoU"]
            patience = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_mIoU": best_miou,
                "architecture": "U-Net",
                "encoder": "resnet34",
                "encoder_weights": "imagenet",
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
                "ignore_index": IGNORE_INDEX,
                "image_size": IMAGE_SIZE,
                "seed": SEED,
                "train_samples": len(train_df),
                "val_samples": len(val_df),
                "test_samples": len(test_df),
            }, BEST_MODEL)

            print(f"  Saved best model: mIoU={best_miou:.4f}")
        else:
            patience += 1

        if patience >= EARLY_STOPPING:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    checkpoint = torch.load(BEST_MODEL, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(
        f"\nBest checkpoint: epoch {checkpoint['epoch']}, "
        f"val mIoU={checkpoint['val_mIoU']:.4f}"
    )

    test_metrics, test_cm = evaluate_test(model, test_loader)
    save_test_results(test_metrics, test_cm)

    summary = {
        "dataset": str(DATA_ROOT),
        "samples": len(df),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "seed": SEED,
        "classes": CLASS_NAMES,
        "ignore_index": IGNORE_INDEX,
        "best_epoch": checkpoint["epoch"],
        "best_val_mIoU": checkpoint["val_mIoU"],
        "test_pixel_accuracy": test_metrics["accuracy"],
        "test_mIoU": test_metrics["mIoU"],
        "test_mDice": test_metrics["mDice"],
        "checkpoint": str(BEST_MODEL),
    }
    (RESULTS_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nFinal test results")
    print(f"Pixel accuracy : {test_metrics['accuracy']:.4f}")
    print(f"mIoU           : {test_metrics['mIoU']:.4f}")
    print(f"mDice          : {test_metrics['mDice']:.4f}")

    print("\nClass metrics")
    for i, name in enumerate(CLASS_NAMES):
        print(
            f"{name:<12} "
            f"IoU={test_metrics['iou'][i]:.4f} "
            f"Dice={test_metrics['dice'][i]:.4f} "
            f"P={test_metrics['precision'][i]:.4f} "
            f"R={test_metrics['recall'][i]:.4f}"
        )

    print(f"\nBest model: {BEST_MODEL}")
    print(f"Results   : {RESULTS_DIR}")


if __name__ == "__main__":
    main()